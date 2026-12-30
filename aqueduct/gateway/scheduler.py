"""The `Scheduler`: concurrency slots for (access token, model), shared by every pod in Redis.

Views get their slots through the `check_concurrency_limits` decorator, which asks the
`Scheduler` for a `Reservation` and holds it for the view and, for a streaming response, until
the stream ends. `Scheduler.acquire` takes the slots at once or refuses.

A request takes a slot in up to three lease sets: its model's, its access token's, and its
owner's on that model. The owner is a user or a service account. The owner's slot has no limit;
it is counted for fair dispatch.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

import redis.asyncio as aioredis
from asgiref.sync import sync_to_async
from django.conf import settings
from django.http.response import StreamingHttpResponse

from gateway.config import get_model_max_parallel_requests, resolve_model

if TYPE_CHECKING:
    from management.models import Token


log = logging.getLogger("aqueduct")


# Every key of the scheduler. The hash tag keeps them together on one node of a Valkey cluster,
# which scripts with several keys need.
KEY_PREFIX = "aq:{q}"

# The limit of a lease set that is only counted.
NO_LIMIT = -1


# Each lease set is a sorted set of lease IDs scored by expiry. A request has one lease ID,
# which the scripts add to, renew in or remove from all of its lease sets (`KEYS`) together.
# A lease expires after the TTL in case its pod never releases it (e.g. when the worker
# crashes). Expiry uses Redis time, so healthy requests do not keep orphaned slots alive.

# Lua: remove expired leases, then take a slot in every lease set if none is at its limit.
# Returns 0, or the index in `KEYS` of the first full set.
# ARGV[1] = lease ID, ARGV[2] = TTL, ARGV[2 + i] = limit of KEYS[i] (negative: none).
ACQUIRE_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
for _, key in ipairs(KEYS) do
    redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
end
for i, key in ipairs(KEYS) do
    local limit = tonumber(ARGV[2 + i])
    if limit >= 0 and redis.call('ZCARD', key) >= limit then
        return i
    end
end
for _, key in ipairs(KEYS) do
    redis.call('ZADD', key, now + tonumber(ARGV[2]), ARGV[1])
    redis.call('EXPIRE', key, ARGV[2])
end
return 0
"""


# Lua: release the lease in every lease set, making sure other leases are not removed.
# Returns the number of slots freed. ARGV[1] = lease ID.
RELEASE_LUA = """
local released = 0
for _, key in ipairs(KEYS) do
    released = released + redis.call('ZREM', key, ARGV[1])
end
return released
"""


# Lua: extend the lease in every lease set, only if it has not expired in any of them.
# ARGV[1] = lease ID, ARGV[2] = TTL.
REFRESH_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
for _, key in ipairs(KEYS) do
    local expiry = redis.call('ZSCORE', key, ARGV[1])
    if not expiry or tonumber(expiry) <= now then
        return 0
    end
end
for _, key in ipairs(KEYS) do
    redis.call('ZADD', key, 'XX', now + tonumber(ARGV[2]), ARGV[1])
    redis.call('EXPIRE', key, ARGV[2])
end
return 1
"""


@lru_cache(maxsize=1)
def get_redis_client() -> aioredis.Redis:
    return aioredis.Redis.from_url(settings.REDIS_QUEUE_URL, decode_responses=True)


@lru_cache(maxsize=1)
def get_limiter() -> "RedisConcurrencyLimiter":
    return RedisConcurrencyLimiter(get_redis_client())


def get_scheduler() -> "Scheduler":
    return Scheduler(get_limiter())


def token_concurrency_key(token: "Token") -> str:
    return f"{KEY_PREFIX}:running:token:{token.id}"


def token_concurrency_limit(token: "Token") -> int:
    """Returns concurrent requests limit for the token."""
    if token.concurrent_requests_limit:
        # Short-circuit if the limit is set on the token to avoid db queries.
        # A limit of 0 means the server default, which `get_limits` resolves.
        return token.concurrent_requests_limit
    return token.get_limits().concurrent_requests_limit


def model_concurrency_name(model_name: str) -> str:
    """The name a model's concurrency is tracked under: its accounting or else routing name."""
    resolved = resolve_model(model_name)
    if resolved.accounting_name is not None:
        return resolved.accounting_name
    return resolved.routing_name


def model_concurrency_key(model_name: str) -> str:
    return f"{KEY_PREFIX}:running:model:{model_concurrency_name(model_name)}"


def owner_concurrency_key(token: "Token", model_name: str) -> str:
    """The key of the token's owner on a model: its service account, else its user."""
    if token.service_account_id is not None:
        owner = f"service-account:{token.service_account_id}"
    else:
        # A `UserProfile` belongs to one user, whose ID is on the token.
        owner = f"user:{token.user_id}"
    return f"{KEY_PREFIX}:running:owner:{model_concurrency_name(model_name)}:{owner}"


def model_concurrency_limit(model: str) -> int:
    """Returns the concurrent requests limit for a specific model.

    Uses the configured model or router limit, falling back to the settings default.
    """
    configured = get_model_max_parallel_requests(model)
    if configured is not None:
        return configured
    return settings.AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT


class RedisConcurrencyLimiter:
    def __init__(self, redis_client: aioredis.Redis):
        self.redis = redis_client
        self.acquire_script = redis_client.register_script(ACQUIRE_LUA)
        self.release_script = redis_client.register_script(RELEASE_LUA)
        self.refresh_script = redis_client.register_script(REFRESH_LUA)
        self.ttl = settings.AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS

    async def acquire(self, lease: str, limits: dict[str, int]) -> str | None:
        """Take a slot under every key of `limits`, or none and return the first full key."""
        full: int = await self.acquire_script(
            keys=list(limits), args=[lease, self.ttl, *limits.values()]
        )
        return list(limits)[full - 1] if full else None

    async def refresh(self, lease: str, keys: list[str]) -> bool:
        """Renew only the owned, unexpired lease after stream progress."""
        ok = await self.refresh_script(keys=keys, args=[lease, self.ttl])
        return bool(ok)

    async def release(self, lease: str, keys: list[str]) -> bool:
        """Release the slots of the given lease ID; False if it held none."""
        released = await self.release_script(keys=keys, args=[lease])
        return bool(released)

    async def count_unexpired(self, keys: list[str]) -> list[int]:
        """Count each key's unexpired leases; expired ones stay until the next acquire."""
        seconds, microseconds = await self.redis.time()
        now = seconds + microseconds / 1_000_000
        async with self.redis.pipeline(transaction=False) as pipe:
            for key in keys:
                # Exclusive: a lease expiring right now is expired, as for acquire and refresh.
                pipe.zcount(key, f"({now}", "+inf")
            counts: list[int] = await pipe.execute()
        return counts


@dataclass(frozen=True)
class Rejection:
    """Which limit was full. `reason` is also the API error code."""

    reason: Literal["key_concurrency_limit_exceeded", "model_concurrency_limit_exceeded"]
    limit: int


class Reservation:
    """The slots one request holds, until completion or until stream progress stops.

    As an async context manager it releases them on an error, a cancellation or a
    non-streaming response; `hold_for_stream` keeps them for a streaming response instead,
    renewing them on each chunk and releasing them when the stream ends or is closed.
    """

    def __init__(self, limiter: RedisConcurrencyLimiter, lease: str, keys: list[str]):
        self._limiter = limiter
        self._lease = lease
        self._keys = keys
        self._loop = asyncio.get_running_loop()
        self._release_task: asyncio.Task[None] | None = None
        self._streaming = False

    async def __aenter__(self) -> "Reservation":
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        # Release on errors/cancellation and after non-streaming responses.
        if exc_type is not None or not self._streaming:
            await self.release()

    async def _release_lease(self) -> None:
        try:
            await self._limiter.release(self._lease, self._keys)
        except Exception:
            log.exception("Error releasing concurrency lease")

    def _start_release(self) -> asyncio.Task[None]:
        if self._release_task is None:
            self._release_task = asyncio.create_task(self._release_lease())
        return self._release_task

    async def release(self) -> None:
        """Release once without masking an upstream error or skipping cancellation."""
        if not self._keys:
            return
        task = self._start_release()
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                cancelled = True
        if task.cancelled() or cancelled:
            raise asyncio.CancelledError

    async def _renew(self) -> bool:
        """Renew the lease after stream progress; False once it has expired.

        A Redis error is logged and ignored: the lease expires by itself if it cannot be
        renewed.
        """
        try:
            return await self._limiter.refresh(self._lease, self._keys)
        except Exception:
            log.warning("Error refreshing concurrency lease", exc_info=True)
            return True

    def _close(self) -> None:
        # Django may close a response without ever starting its async iterator.
        # close() can run in a worker thread, so start release on the owning loop.
        self._loop.call_soon_threadsafe(self._start_release)

    async def _wrap_stream(self, stream: AsyncIterator[bytes]) -> AsyncGenerator[bytes]:
        """Renew before forwarding non-empty chunks; stop if the lease has expired."""
        try:
            async for chunk in stream:
                if chunk and not await self._renew():
                    return
                yield chunk
        finally:
            await self.release()

    def hold_for_stream(self, response: StreamingHttpResponse) -> None:
        """Keep the slots until the stream completes, fails or is closed."""
        if not self._keys:
            return
        streaming_content = cast("AsyncIterator[bytes]", response.streaming_content)
        response.streaming_content = self._wrap_stream(streaming_content)
        response._resource_closers.append(self._close)  # type: ignore[attr-defined]
        self._streaming = True


class Scheduler:
    """Gives requests their concurrency slots for (access token, model).

    A request takes a slot of its access token, its model and its owner on the model, all or
    none. Either limit can be switched off in the settings, and its slots are then not
    counted; the owner's slot goes with the model's.
    """

    def __init__(self, limiter: RedisConcurrencyLimiter):
        self._limiter = limiter

    async def acquire(self, token: "Token", model: str | None) -> Reservation | Rejection:
        """Take the slots a request needs, or return a `Rejection` naming the full limit.

        Without a model, only the token's limit applies.
        """
        # In the order they are checked: a request over both limits is refused for its token's.
        limits: dict[str, int] = {}
        token_key = token_concurrency_key(token)
        if settings.AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED:
            limits[token_key] = await sync_to_async(token_concurrency_limit)(token)
        if model and settings.AQUEDUCT_MODEL_CONCURRENT_REQUESTS_LIMIT_ENABLED:
            limits[model_concurrency_key(model)] = model_concurrency_limit(model)
            limits[owner_concurrency_key(token, model)] = NO_LIMIT

        lease = uuid4().hex
        reservation = Reservation(self._limiter, lease, list(limits))
        if not limits:
            return reservation
        try:
            full = await self._limiter.acquire(lease, limits)
        except BaseException:
            # Redis may have taken the slots without the answer arriving.
            await reservation.release()
            raise
        if full is None:
            return reservation
        if full == token_key:
            return Rejection("key_concurrency_limit_exceeded", limits[full])
        return Rejection("model_concurrency_limit_exceeded", limits[full])
