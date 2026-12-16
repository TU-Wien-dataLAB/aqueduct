import asyncio
from typing import Any

import openai.types
from django.conf import settings
from django.core.handlers.asgi import ASGIRequest
from django.db.models import QuerySet
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods, require_POST
from openai import AsyncOpenAI
from openai.types.batch_create_params import BatchCreateParams
from pydantic import TypeAdapter

from gateway.config import get_files_api_client
from gateway.decorators import (
    catch_router_exceptions,
    log_request,
    parse_body,
    token_authenticated,
    tos_accepted,
)
from gateway.response_error import error_response
from gateway.response_type import RawJsonResponse
from management.models import Batch, BatchStatus, FileObject, Token

from .files import sync_batch_file_if_needed

UNFINISHED_STATUSES = (*Batch.RUNNING, BatchStatus.CANCELLING)
"""Statuses of a batch whose state can still change upstream."""

LIMITED_STATUSES = (BatchStatus.VALIDATING, BatchStatus.IN_PROGRESS)
"""Statuses of a batch that count toward MAX_USER_BATCHES / MAX_TEAM_BATCHES.

Not 'cancelling': an upstream that loses a running batch (e.g. OGX after a hard restart)
leaves it 'cancelling' forever. Those batches have a separate limit of the same size, so
stuck batches don't take the slots of running ones but still can't pile up unnoticed (#271).
"""


async def limit_reached(batch_qs: QuerySet[Batch], limit: int, token: Token) -> bool:
    """
    Whether `batch_qs` holds `limit` or more batches.

    Local statuses only change on reload, so at the limit the batches are reloaded from
    upstream and counted again: batches that finished upstream don't count.
    """
    if await batch_qs.acount() < limit:
        return False
    try:
        client = get_files_api_client()
    except ValueError:
        return True
    batch_list = [b async for b in batch_qs.select_related("input_file")]
    await asyncio.gather(*(refresh_batch(b, token, client) for b in batch_list))
    return await batch_qs.acount() >= limit


async def refresh_batch(
    batch_obj: Batch, token: Token, client: AsyncOpenAI, *, raise_on_error: bool = False
) -> openai.types.Batch | None:
    """
    Reload a batch from upstream, link its output/error files, and return the upstream batch
    with Aqueduct's file IDs, or None when upstream can't return it.

    When output_file_id or error_file_id exist in the upstream response but don't have
    local FileObject records, create them lazily (owned by `token`).
    """
    remote_batch = await batch_obj.areload_from_upstream(client, raise_on_error=raise_on_error)
    if remote_batch is None:
        return None

    output_file_obj = await sync_batch_file_if_needed(
        remote_batch.output_file_id, token, client, batch_obj, "output_file"
    )
    error_file_obj = await sync_batch_file_if_needed(
        remote_batch.error_file_id, token, client, batch_obj, "error_file"
    )

    remote_batch.input_file_id = batch_obj.input_file_id
    if output_file_obj:
        remote_batch.output_file_id = output_file_obj.id
    if error_file_obj:
        remote_batch.error_file_id = error_file_obj.id
    return remote_batch


@csrf_exempt
@require_http_methods(["GET", "POST"])
@token_authenticated(token_auth_only=True)
@tos_accepted
@parse_body(TypeAdapter(BatchCreateParams))
@log_request
@catch_router_exceptions
async def batches(
    request: ASGIRequest,
    token: Token,
    pydantic_model: BatchCreateParams | None = None,
    *args: Any,
    **kwargs: Any,
) -> RawJsonResponse:
    """
    GET /batches - list user's batches from local DB, reloading unfinished ones from upstream
    POST /batches - create a new batch on upstream
    """
    if request.method == "GET":
        if token.service_account:
            batch_qs = Batch.objects.filter(token__service_account__team=token.service_account.team)
        else:
            batch_qs = Batch.objects.filter(token__user=token.user)

        batch_list = [
            b
            async for b in batch_qs.order_by("-created_at").select_related(
                "input_file", "output_file", "error_file"
            )
        ]
        unfinished = [b for b in batch_list if b.status in UNFINISHED_STATUSES]
        if unfinished:
            try:
                client = get_files_api_client()
            except ValueError:
                pass
            else:
                await asyncio.gather(*(refresh_batch(b, token, client) for b in unfinished))

        batch_objects = [b.model.model_dump() for b in batch_list]

        return RawJsonResponse(
            {"object": "list", "data": batch_objects, "has_more": False}, status=200
        )

    # POST /batches

    if pydantic_model is None:
        return error_response("Invalid request body", status=400)

    # Check batch limits before creating batch (for upstream quota management)
    if token.service_account:
        batch_qs = Batch.objects.filter(token__service_account__team=token.service_account.team)
        limit = settings.MAX_TEAM_BATCHES
    else:
        batch_qs = Batch.objects.filter(token__user=token.user)
        limit = settings.MAX_USER_BATCHES

    if await limit_reached(batch_qs.filter(status__in=LIMITED_STATUSES), limit, token):
        return error_response(f"Batch limit reached ({limit})", status=403)
    if await limit_reached(batch_qs.filter(status=BatchStatus.CANCELLING), limit, token):
        return error_response(f"Cancelling batch limit reached ({limit})", status=403)

    try:
        client = get_files_api_client()
    except ValueError:
        return error_response("Files API not configured", status=503)

    # Get the input file's remote ID
    try:
        if token.service_account:
            file_obj = await FileObject.objects.aget(
                id=pydantic_model["input_file_id"],
                token__service_account__team=token.service_account.team,
            )
        else:
            file_obj = await FileObject.objects.aget(
                id=pydantic_model["input_file_id"], token__user=token.user
            )
    except FileObject.DoesNotExist:
        return error_response("Input file not found.", param="input_file_id", status=404)

    # Create batch on upstream using file ID
    remote_batch = await client.batches.create(
        input_file_id=file_obj.id,
        endpoint=pydantic_model["endpoint"],
        completion_window=pydantic_model["completion_window"],
        metadata=pydantic_model.get("metadata"),
    )

    # Create local tracking record with upstream ID
    now = timezone.now()
    batch_obj = Batch(
        id=remote_batch.id,
        completion_window=pydantic_model["completion_window"],
        created_at=int(now.timestamp()),
        endpoint=pydantic_model["endpoint"],
        input_file=file_obj,
        token=token,
        status=remote_batch.status,
        metadata=pydantic_model.get("metadata"),
        expires_at=remote_batch.expires_at,
        request_counts=remote_batch.request_counts.model_dump()
        if remote_batch.request_counts
        else {},
    )
    await batch_obj.asave()

    remote_batch.input_file_id = file_obj.id
    return RawJsonResponse(remote_batch, status=200)


@csrf_exempt
@require_http_methods(["GET"])
@token_authenticated(token_auth_only=True)
@tos_accepted
@log_request
@catch_router_exceptions
async def batch(
    request: ASGIRequest, token: Token, batch_id: str, *args: Any, **kwargs: Any
) -> RawJsonResponse:
    """
    GET /batches/{batch_id} - retrieve a batch from upstream

    Returns 404 if batch not found or not owned by user - NEVER falls back to upstream.

    When output_file_id or error_file_id exist in the upstream
    response but don't have local FileObject records, create them lazily.
    """
    try:
        if token.service_account:
            batch_obj = await Batch.objects.select_related("input_file").aget(
                id=batch_id, token__service_account__team=token.service_account.team
            )
        else:
            batch_obj = await Batch.objects.select_related("input_file").aget(
                id=batch_id, token__user=token.user
            )
    except Batch.DoesNotExist:
        return error_response("Batch not found.", param="batch_id", status=404)

    try:
        client = get_files_api_client()
    except ValueError:
        return error_response("Files API not configured", status=503)

    remote_batch = await refresh_batch(batch_obj, token, client, raise_on_error=True)

    if remote_batch is None:
        return error_response("Batch not found.", param="batch_id", status=404)

    return RawJsonResponse(remote_batch, status=200)


@csrf_exempt
@require_POST
@token_authenticated(token_auth_only=False)
@tos_accepted
@log_request
@catch_router_exceptions
async def batch_cancel(
    request: ASGIRequest, token: Token, batch_id: str, *args: Any, **kwargs: Any
) -> RawJsonResponse:
    """
    POST /batches/{batch_id}/cancel - cancel a batch on upstream

    Requires local Batch record with matching ownership.
    Returns 404 if batch not found or not owned by user - NEVER falls back to upstream.
    """
    try:
        if token.service_account:
            batch_obj = await Batch.objects.select_related("input_file").aget(
                id=batch_id, token__service_account__team=token.service_account.team
            )
        else:
            batch_obj = await Batch.objects.select_related("input_file").aget(
                id=batch_id, token__user=token.user
            )
    except Batch.DoesNotExist:
        return error_response("Batch not found.", param="batch_id", status=404)

    try:
        client = get_files_api_client()
    except ValueError:
        return error_response("Files API not configured", status=503)

    remote_batch = await batch_obj.acancel_upstream(client)

    # Ensure file ID in the response data matches our local records
    remote_batch.input_file_id = batch_obj.input_file_id

    return RawJsonResponse(remote_batch, status=200)
