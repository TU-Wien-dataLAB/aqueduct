"""The `Scheduler`: concurrency slots for (access token, model), shared by every pod in Redis.

Views get their slots through the `check_concurrency_limits` decorator, which asks the
`Scheduler` for a `Reservation` and holds it for the view and, for a streaming response, until
the stream ends. `Scheduler.acquire` takes the slots at once or refuses.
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


# Lua: remove expired leases for the `KEYS[1]` key, then acquire a slot if below limit.
# ARGV[1] = limit, ARGV[2] = TTL, ARGV[3] = lease ID. Each lease expires after TTL time
# in case the backend failed to call the release script for whatever reason (i.e. worker failure).
# Lease expiry uses Redis time, so healthy requests do not keep orphaned slots alive.
ACQUIRE_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then
    return 0
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[3])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""


# Lua: release the lease for the `KEYS[1]` key, making sure other leases are not removed.
# ARGV[1] = lease ID.
RELEASE_LUA = """
return redis.call('ZREM', KEYS[1], ARGV[1])
"""


# Lua: extend the TTL of the lease for the `KEYS[1]` key, only if it has not expired.
# ARGV[1] = lease ID, ARGV[2] = TTL.
REFRESH_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not expiry or tonumber(expiry) <= now then
    return 0
end
redis.call('ZADD', KEYS[1], 'XX', now + tonumber(ARGV[2]), ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""


@lru_cache(maxsize=1)
def get_redis_client() -> aioredis.Redis:
    return aioredis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


@lru_cache(maxsize=1)
def get_limiter() -> "RedisConcurrencyLimiter":
    return RedisConcurrencyLimiter(get_redis_client())


def get_scheduler() -> "Scheduler":
    return Scheduler(get_limiter())


# Separate from legacy string counters to avoid Redis WRONGTYPE errors. Drain
# counter-based workers before deployment: mixed versions use separate pools.
def token_concurrency_key(token: "Token") -> str:
    return f"token:concurrency:{token.id}:leases"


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
    return f"model:concurrency:{model_concurrency_name(model_name)}:leases"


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
        self.ttl = settings.AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_TTL_SECONDS

    async def acquire(self, key: str, limit: int) -> str | None:
        """Acquire a concurrent requests slot, returning its lease ID or None if over limit."""
        lease = uuid4().hex
        ok = await self.acquire_script(keys=[key], args=[limit, self.ttl, lease])
        return lease if ok else None

    async def refresh(self, key: str, lease: str) -> bool:
        """Renew only the owned, unexpired lease after stream progress."""
        ok = await self.refresh_script(keys=[key], args=[lease, self.ttl])
        return bool(ok)

    async def release(self, key: str, lease: str) -> bool:
        """Release the concurrent requests slot for the given lease ID."""
        ok = await self.release_script(keys=[key], args=[lease])
        return bool(ok)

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


@dataclass(frozen=True)
class _Lease:
    key: str
    id: str


class Reservation:
    """The slots one request holds, until completion or until stream progress stops.

    As an async context manager it releases them on an error, a cancellation or a
    non-streaming response; `hold_for_stream` keeps them for a streaming response instead,
    renewing them on each chunk and releasing them when the stream ends or is closed.
    """

    def __init__(self, limiter: RedisConcurrencyLimiter):
        self._limiter = limiter
        self._leases: list[_Lease] = []
        self._loop = asyncio.get_running_loop()
        self._release_task: asyncio.Task[None] | None = None
        self._streaming = False

    def add(self, lease: _Lease) -> None:
        """Hold one more lease, taken for this request."""
        self._leases.append(lease)

    async def __aenter__(self) -> "Reservation":
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        # Release on errors/cancellation and after non-streaming responses.
        if exc_type is not None or not self._streaming:
            await self.release()

    async def _release_leases(self) -> None:
        results = await asyncio.gather(
            *(self._limiter.release(lease.key, lease.id) for lease in self._leases),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, Exception):
                log.error("Error releasing concurrency lease", exc_info=result)

    def _start_release(self) -> asyncio.Task[None]:
        if self._release_task is None:
            self._release_task = asyncio.create_task(self._release_leases())
        return self._release_task

    async def release(self) -> None:
        """Release once without masking an upstream error or skipping cancellation."""
        if not self._leases:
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
        """Renew every lease after stream progress; False once any of them has expired.

        A Redis error is logged and ignored: the lease expires by itself if it cannot be
        renewed.
        """
        for lease in self._leases:
            try:
                renewed = await self._limiter.refresh(lease.key, lease.id)
            except Exception:
                log.warning("Error refreshing concurrency lease", exc_info=True)
            else:
                if not renewed:
                    return False
        return True

    def _close(self) -> None:
        # Django may close a response without ever starting its async iterator.
        # close() can run in a worker thread, so start release on the owning loop.
        self._loop.call_soon_threadsafe(self._start_release)

    async def _wrap_stream(self, stream: AsyncIterator[bytes]) -> AsyncGenerator[bytes]:
        """Renew before forwarding non-empty chunks; stop if a lease has expired."""
        try:
            async for chunk in stream:
                if chunk and not await self._renew():
                    return
                yield chunk
        finally:
            await self.release()

    def hold_for_stream(self, response: StreamingHttpResponse) -> None:
        """Keep the slots until the stream completes, fails or is closed."""
        if not self._leases:
            return
        streaming_content = cast("AsyncIterator[bytes]", response.streaming_content)
        response.streaming_content = self._wrap_stream(streaming_content)
        response._resource_closers.append(self._close)  # type: ignore[attr-defined]
        self._streaming = True


class Scheduler:
    """Gives requests their concurrency slots for (access token, model).

    A request takes a slot of its access token, then one of its model; it gets both or
    neither. Either limit can be switched off in the settings.
    """

    def __init__(self, limiter: RedisConcurrencyLimiter):
        self._limiter = limiter

    async def acquire(self, token: "Token", model: str | None) -> Reservation | Rejection:
        """Take the slots a request needs, or return a `Rejection` naming the full limit.

        Without a model, only the token's limit applies.
        """
        reservation = Reservation(self._limiter)
        try:
            if settings.AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED:
                limit = await sync_to_async(token_concurrency_limit)(token)
                if not await self._take(reservation, token_concurrency_key(token), limit):
                    return Rejection("key_concurrency_limit_exceeded", limit)
            if model and settings.AQUEDUCT_MODEL_CONCURRENT_REQUESTS_LIMIT_ENABLED:
                limit = model_concurrency_limit(model)
                if not await self._take(reservation, model_concurrency_key(model), limit):
                    # Both slots or neither: give back the token slot.
                    await reservation.release()
                    return Rejection("model_concurrency_limit_exceeded", limit)
        except BaseException:
            await reservation.release()
            raise
        return reservation

    async def _take(self, reservation: Reservation, key: str, limit: int) -> bool:
        """Add a lease under `key` to `reservation`; False if `key` is full."""
        lease = await self._limiter.acquire(key, limit)
        if lease is None:
            return False
        reservation.add(_Lease(key, lease))
        return True
