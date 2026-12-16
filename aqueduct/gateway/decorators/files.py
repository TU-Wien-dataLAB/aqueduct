import json
import logging
import sys
from functools import wraps
from typing import Any

import litellm
from asgiref.sync import sync_to_async
from django.core.handlers.asgi import ASGIRequest

from gateway.config import get_files_api_client, get_model_resource_id, get_router, resolve_model
from gateway.decorators.types import AsyncView, ViewResult
from gateway.response_error import error_response
from management.models import FileObject, ResourceKind, Token, VectorStore
from management.resource_access import allowed_config_ids

log = logging.getLogger("aqueduct")


def require_files_api_client(view_func: AsyncView) -> AsyncView:
    """Decorator that injects a files API client into the view kwargs, or returns 503.

    Uses late-bound import of get_files_api_client so that tests can
    patch it on the calling module (e.g. gateway.views.vector_stores).
    """

    @wraps(view_func)
    async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
        # Look up get_files_api_client from the module where view_func is defined,
        # so tests patching that module's reference will be respected.
        view_module = sys.modules.get(view_func.__module__)
        _get_client = getattr(view_module, "get_files_api_client", get_files_api_client)

        try:
            client = _get_client()
        except ValueError:
            return error_response("Vector Store API not configured", status=503)
        kwargs["client"] = client
        return await view_func(request, *args, **kwargs)

    return wrapper


def _lookup_relay_model_name(requested_model: str) -> str | None:
    """Return upstream relay model for a configured deployment, else None."""
    router = get_router()
    if not router:
        return requested_model

    requested_model = resolve_model(requested_model).routing_name
    deployment: litellm.Deployment | None = router.get_deployment(model_id=requested_model)
    if not deployment:
        return None

    litellm_params = getattr(deployment, "litellm_params", None)
    deployment_model = getattr(litellm_params, "model", None)
    if not deployment_model:
        return None

    relay_model: str
    relay_model, _, _, _ = litellm.get_llm_provider(deployment_model)
    return relay_model


UNSUPPORTED_BATCH_FIELDS = ("previous_response_id", "conversation")
"""Request fields referencing upstream objects whose ownership Aqueduct cannot check."""


def _collect_ids(value: Any, ids: dict[str, set[str]]) -> None:
    """Add the string values of the keys in `ids`, found at any depth in `value`, to `ids`."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ids:
                items = item if isinstance(item, list) else [item]
                ids[key].update(i for i in items if isinstance(i, str))
            _collect_ids(item, ids)
    elif isinstance(value, list):
        for item in value:
            _collect_ids(item, ids)


def _not_owned(
    model: type[FileObject] | type[VectorStore], ids: set[str], token: Token
) -> list[str]:
    """Return the IDs not owned by the token's user (or service account team), sorted."""
    if not ids:
        return []
    if token.service_account:
        qs = model.objects.filter(
            id__in=ids, token__service_account__team=token.service_account.team
        )
    else:
        qs = model.objects.filter(id__in=ids, token__user=token.user)
    return sorted(ids - set(qs.values_list("id", flat=True)))


def _validate_batch_references(body: dict[str, Any], token: Token) -> str | None:
    """Check that a batch request only references files and vector stores the token owns.

    Returns an error message, or None if the request is valid.
    """
    for field in UNSUPPORTED_BATCH_FIELDS:
        if body.get(field) is not None:
            return f"Field '{field}' is not supported in batch requests"
    # "file_id": file content parts (chat completions), input_file/input_image (responses)
    # "file_ids": code interpreter containers; "vector_store_ids": file_search tools
    ids: dict[str, set[str]] = {"file_id": set(), "file_ids": set(), "vector_store_ids": set()}
    _collect_ids(body, ids)
    if missing := _not_owned(FileObject, ids["file_id"] | ids["file_ids"], token):
        return f"File '{missing[0]}' not found"
    if missing := _not_owned(VectorStore, ids["vector_store_ids"], token):
        return f"Vector store '{missing[0]}' not found"
    return None


def rewrite_batch_file_models(content: bytes, allowed_model_ids: set[str], token: Token) -> bytes:
    """
    Rewrite model names in a batch input JSONL file.

    Each line is a JSON object with structure:
    {"custom_id": "...", "method": "POST", "url": "/v1/chat/completions",
     "body": {"model": "relay-model-name", ...}}

    This function:
    1. Ensures custom_id is a string type (required by OpenAI Batch API)
    2. Replaces the model name in each request body with the actual upstream model name
    3. Rejects unknown models, models outside ``allowed_model_ids``, and references to
       files or vector stores the token does not own, with a ValueError that includes
       custom_id

    Runs DB queries, so call it from a sync context.
    """
    lines = content.decode("utf-8").splitlines()
    rewritten_lines = []

    for line in lines:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            body = request.get("body", {})
            custom_id = request.get("custom_id", "<missing custom_id>")
            if error := _validate_batch_references(body, token):
                raise ValueError(f"{error} for custom_id '{custom_id}'")
            if "model" in body:
                original_model = body["model"]
                relay_model = _lookup_relay_model_name(original_model)
                if (
                    relay_model is None
                    or get_model_resource_id(original_model) not in allowed_model_ids
                ):
                    raise ValueError(
                        f"Unknown model '{original_model}' for custom_id '{custom_id}'"
                    )
                body["model"] = relay_model
                request["body"] = body
            if "custom_id" in request:
                request["custom_id"] = str(request["custom_id"])
            rewritten_lines.append(json.dumps(request, separators=(",", ":")))
        except json.JSONDecodeError:
            # Keep invalid lines as-is (will fail validation anyway)
            rewritten_lines.append(line)

    return ("\n".join(rewritten_lines) + "\n").encode("utf-8")


PREVIEW_MAX_LINES = 100
PREVIEW_MAX_LINE_CHARS = 1024
PREVIEW_MAX_CHARS = 16 * 1024
PREVIEW_TRUNCATED_MARKER = "… [truncated]"


def _truncate(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters, marking the cut."""
    if len(text) <= limit:
        return text
    return text[: limit - len(PREVIEW_TRUNCATED_MARKER)] + PREVIEW_TRUNCATED_MARKER


def extract_preview(content: bytes, num_lines: int = 10) -> str:
    """Extract first ``num_lines`` lines from file content for preview, size-capped.

    Each line is capped at ``PREVIEW_MAX_LINE_CHARS`` and the whole preview at
    ``PREVIEW_MAX_CHARS`` so a single large batch line cannot bloat the stored row.
    ``num_lines`` is clamped to ``PREVIEW_MAX_LINES``.
    """
    try:
        lines = content.decode("utf-8").splitlines()[: min(num_lines, PREVIEW_MAX_LINES)]
    except UnicodeDecodeError:
        return "[Binary content - no preview available]"
    capped = [_truncate(line, PREVIEW_MAX_LINE_CHARS) for line in lines]
    return _truncate("\n".join(capped), PREVIEW_MAX_CHARS)


def process_batch_file(view_func: AsyncView) -> AsyncView:
    """
    Decorator for batch file upload that processes file content before proxying.

    This decorator (applied after @parse_body):
    1. Reads the file content ONCE from the uploaded file
    2. Extracts a preview (first 10 lines) of the original content
    3. For batch files: validates each line for the uploading token (see
       rewrite_batch_file_models) and rewrites model names using router config
    4. Passes processed data to the view via kwargs:
       - file_content: bytes - the raw file content (or rewritten for batch)
       - file_preview: str | None - first 10 lines for batch files

    This follows the existing decorator pattern (like @parse_body) of reading
    data once and passing it via kwargs to avoid multiple reads.
    """

    @wraps(view_func)
    async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
        if request.method != "POST":
            return await view_func(request, *args, **kwargs)

        pydantic_model = kwargs.get("pydantic_model")
        if not pydantic_model:
            return await view_func(request, *args, **kwargs)

        uploaded = pydantic_model.get("file")
        purpose = pydantic_model.get("purpose")

        if not uploaded:
            return await view_func(request, *args, **kwargs)

        # Read file content ONCE
        content = uploaded.read()

        if purpose == "batch":
            kwargs["file_preview"] = extract_preview(content)
            allowed_model_ids = await sync_to_async(allowed_config_ids)(
                kwargs["token"], ResourceKind.MODEL
            )
            try:
                kwargs["file_content"] = await sync_to_async(rewrite_batch_file_models)(
                    content, allowed_model_ids, kwargs["token"]
                )
            except ValueError as e:
                return error_response(f"Batch file validation failed: {e!s}", status=400)
        else:
            kwargs["file_content"] = content
            kwargs["file_preview"] = ""

        return await view_func(request, *args, **kwargs)

    return wrapper
