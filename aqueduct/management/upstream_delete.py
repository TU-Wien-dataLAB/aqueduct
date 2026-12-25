"""Shared single-loop upstream deletion helpers for Files and Vector Stores."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from asgiref.sync import async_to_sync

from gateway.config import get_files_api_client

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openai import AsyncOpenAI

    from management.models import FileObject, VectorStore, VectorStoreFile

UPSTREAM_DELETE_CONCURRENCY = 10


def format_failed_upstream_ids(ids: Sequence[str], max_display: int = 5) -> str:
    """Format a bounded list of failed upstream IDs for warnings and logs."""
    shown = ", ".join(ids[:max_display])
    if len(ids) > max_display:
        return f"{shown} and {len(ids) - max_display} more"
    return shown


@dataclass(frozen=True, slots=True)
class UpstreamDeleteResult:
    """Outcome of deleting flat upstream resources (FileObject or VectorStoreFile)."""

    deletable_ids: list[str]
    failed_ids: list[str]
    upstream_deleted: int
    files_api_configured: bool


@dataclass(frozen=True, slots=True)
class VectorStoreDeleteResult:
    """Outcome of deleting VectorStore records and their child VectorStoreFiles upstream."""

    deletable_store_ids: list[str]
    succeeded_file_ids_on_kept_stores: list[str]
    failed_file_ids: list[str]
    failed_store_ids: list[str]
    files_api_configured: bool


async def _adelete_one_upstream(
    obj: FileObject | VectorStore | VectorStoreFile, client: AsyncOpenAI, limit: asyncio.Semaphore
) -> bool:
    async with limit:
        return await obj.adelete_upstream(client, raise_on_error=False)


def delete_objects_upstream(
    objs: Sequence[FileObject | VectorStoreFile], *, concurrency: int = UPSTREAM_DELETE_CONCURRENCY
) -> UpstreamDeleteResult:
    """Delete FileObject or VectorStoreFile instances upstream in one event loop."""
    if not objs:
        return UpstreamDeleteResult(
            deletable_ids=[], failed_ids=[], upstream_deleted=0, files_api_configured=True
        )
    try:
        client = get_files_api_client()
    except ValueError:
        return UpstreamDeleteResult(
            deletable_ids=[obj.id for obj in objs],
            failed_ids=[],
            upstream_deleted=0,
            files_api_configured=False,
        )

    async def _run() -> UpstreamDeleteResult:
        limit = asyncio.Semaphore(concurrency)
        async with client:
            results = await asyncio.gather(
                *(_adelete_one_upstream(obj, client, limit) for obj in objs)
            )
            deletable_ids = [obj.id for obj, ok in zip(objs, results, strict=True) if ok]
            failed_ids = [obj.id for obj, ok in zip(objs, results, strict=True) if not ok]
            return UpstreamDeleteResult(
                deletable_ids=deletable_ids,
                failed_ids=failed_ids,
                upstream_deleted=len(deletable_ids),
                files_api_configured=True,
            )

    return async_to_sync(_run)()


def delete_vector_stores_upstream(
    stores_with_files: Sequence[tuple[VectorStore, Sequence[VectorStoreFile]]],
    *,
    concurrency: int = UPSTREAM_DELETE_CONCURRENCY,
) -> VectorStoreDeleteResult:
    """Delete vector stores and their child files upstream in one event loop.

    Each store's files are deleted before the store itself. If any child file fails
    upstream, the parent store is not deleted upstream or locally so the admin can retry
    without cascading away the failed child rows; any child files of that store that did
    succeed upstream are returned in ``succeeded_file_ids_on_kept_stores`` for local pruning.
    """
    if not stores_with_files:
        return VectorStoreDeleteResult(
            deletable_store_ids=[],
            succeeded_file_ids_on_kept_stores=[],
            failed_file_ids=[],
            failed_store_ids=[],
            files_api_configured=True,
        )
    try:
        client = get_files_api_client()
    except ValueError:
        return VectorStoreDeleteResult(
            deletable_store_ids=[store.id for store, _ in stores_with_files],
            succeeded_file_ids_on_kept_stores=[],
            failed_file_ids=[],
            failed_store_ids=[],
            files_api_configured=False,
        )

    async def _run() -> VectorStoreDeleteResult:
        limit = asyncio.Semaphore(concurrency)
        async with client:

            async def _delete_store(
                store: VectorStore, files: Sequence[VectorStoreFile]
            ) -> tuple[str | None, list[str], list[str], str | None]:
                file_results = await asyncio.gather(
                    *(_adelete_one_upstream(vs_file, client, limit) for vs_file in files)
                )
                succeeded_files = [
                    vs_file.id for vs_file, ok in zip(files, file_results, strict=True) if ok
                ]
                failed_files = [
                    vs_file.id for vs_file, ok in zip(files, file_results, strict=True) if not ok
                ]
                if failed_files:
                    return None, succeeded_files, failed_files, None

                store_ok = await _adelete_one_upstream(store, client, limit)
                if store_ok:
                    return store.id, [], [], None
                return None, succeeded_files, [], store.id

            outcomes = await asyncio.gather(
                *(_delete_store(store, files) for store, files in stores_with_files)
            )
            deletable_store_ids: list[str] = []
            succeeded_file_ids_on_kept_stores: list[str] = []
            failed_file_ids: list[str] = []
            failed_store_ids: list[str] = []
            for deletable_store_id, kept_ok_files, store_failed_files, failed_store_id in outcomes:
                if deletable_store_id is not None:
                    deletable_store_ids.append(deletable_store_id)
                succeeded_file_ids_on_kept_stores.extend(kept_ok_files)
                failed_file_ids.extend(store_failed_files)
                if failed_store_id is not None:
                    failed_store_ids.append(failed_store_id)

            return VectorStoreDeleteResult(
                deletable_store_ids=deletable_store_ids,
                succeeded_file_ids_on_kept_stores=succeeded_file_ids_on_kept_stores,
                failed_file_ids=failed_file_ids,
                failed_store_ids=failed_store_ids,
                files_api_configured=True,
            )

    return async_to_sync(_run)()
