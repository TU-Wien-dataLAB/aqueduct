import logging
import math
from functools import wraps
from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.core.handlers.asgi import ASGIRequest
from django.http.response import StreamingHttpResponse
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from gateway.config import get_model_rpm, get_router_config, resolve_model
from gateway.decorators.types import AsyncView, ViewResult
from gateway.model_rate_limiting import check_model_limit
from gateway.rate_limiting import check_and_reserve, format_limit
from gateway.response_error import error_response
from gateway.scheduler import Rejection, get_scheduler
from management.resource_access import model_blocked

if TYPE_CHECKING:
    from management.models import Token


log = logging.getLogger("aqueduct")

# Retry-After (seconds) for a request rejected by a concurrency limit.
CONCURRENCY_RETRY_AFTER = 10
# What the Redis client raises when Redis is unreachable.
_REDIS_UNREACHABLE = (RedisConnectionError, RedisTimeoutError)
_MINUTE = 60
_HOUR = 3600


def format_retry_after(seconds: int) -> str:
    """Format a wait for a 429 message: "12s" under 2 minutes, else "3m 20s" or "12h 51m".

    Hours are shown with minutes rounded up, so the wait is never understated.
    """
    if seconds < 2 * _MINUTE:
        return f"{seconds}s"
    if seconds < _HOUR:
        minutes, secs = divmod(seconds, _MINUTE)
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    hours, minutes = divmod(math.ceil(seconds / _MINUTE), 60)
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


def _limits_unavailable_response(token: "Token", error: Exception) -> ViewResult:
    """The 503 for a request whose limits cannot be checked."""
    log.error("Redis unreachable while checking limits for Token %r", token.name, exc_info=error)
    return error_response(
        "Usage limits cannot be checked right now. Retry later.",
        code="limits_unavailable",
        status=503,
    )


def _rejection_response(rejection: Rejection, token: "Token", model: str | None) -> ViewResult:
    """The 429 for a request the `Scheduler` refused a slot."""
    limit = format_limit(rejection.limit, "requests")
    if rejection.reason == "key_concurrency_limit_exceeded":
        message = (
            f"API key '{token.name}' already has {limit} in progress, its limit. "
            "Retry after one finishes."
        )
    else:
        message = (
            f"Model '{model}' has reached its shared limit of {limit} in progress across "
            f"all users. Retry after {format_retry_after(CONCURRENCY_RETRY_AFTER)}."
        )
    return error_response(
        message,
        code=rejection.reason,
        status=429,
        headers={"Retry-After": str(CONCURRENCY_RETRY_AFTER)},
    )


def check_concurrency_limits(view_func: AsyncView) -> AsyncView:
    """Run the view while holding concurrency slots for its access token and model.

    If either limit is full, the request gets a 429; if Redis is unreachable, a 503. The slots
    are released as soon as a non-streaming response is produced, or kept for the full
    duration of a streaming response. On an exception they are always released before the
    error propagates.
    """

    @wraps(view_func)
    async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
        token: Token | None = kwargs.get("token")
        if not token:
            log.error("check_concurrency_limits used without token_authenticated decorator")
            return error_response("Internal server error", status=500)

        model = (kwargs.get("pydantic_model") or {}).get("model") or None
        try:
            result = await get_scheduler().acquire(token, model)
        except _REDIS_UNREACHABLE as e:
            return _limits_unavailable_response(token, e)
        if isinstance(result, Rejection):
            return _rejection_response(result, token, model)

        async with result as reservation:
            response: ViewResult = await view_func(request, *args, **kwargs)
            if isinstance(response, StreamingHttpResponse):
                reservation.hold_for_stream(response)
            return response

    return wrapper


def check_model_rate_limits(view_func: AsyncView) -> AsyncView:
    """Reserve one request from the shared public-model minute budget."""

    @wraps(view_func)
    async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
        token: Token | None = kwargs.get("token")
        if not token:
            log.error("check_model_rate_limits used without token_authenticated decorator")
            return error_response("Internal server error", status=500)

        model = (kwargs.get("pydantic_model") or {}).get("model")
        if not model:
            return await view_func(request, *args, **kwargs)

        try:
            model = resolve_model(model).accounting_name
            if model is None and any(
                entry.get("model_info", {}).get("rpm") is not None
                for entry in get_router_config().get("model_list", [])
            ):
                return error_response(
                    "Unknown public model. Use a configured model name, its Aqueduct alias, "
                    "or a configured deployment ID.",
                    param="model",
                    status=400,
                )
            rpm = get_model_rpm(model) if model is not None else None
            if model is not None and rpm is not None:
                # Blocked tokens must not consume capacity shared by all users.
                if await sync_to_async(model_blocked)(token, model):
                    return error_response("Model not found!", status=404)
                allowed, retry_after = await sync_to_async(check_model_limit)(model, rpm)
                if not allowed:
                    return error_response(
                        f"Model '{model}' has reached its shared limit of "
                        f"{format_limit(rpm, 'requests')} per minute across all users. "
                        f"Retry after {format_retry_after(retry_after)}.",
                        code="model_rate_limit_exceeded",
                        status=429,
                        headers={"Retry-After": str(retry_after)},
                    )
        except _REDIS_UNREACHABLE as e:
            return _limits_unavailable_response(token, e)
        except Exception:
            log.exception("Error checking model rate limits for Token %r", token.name)
            return error_response("Internal gateway error checking rate limits", status=500)

        return await view_func(request, *args, **kwargs)

    return wrapper


def check_token_rate_limits(view_func: AsyncView) -> AsyncView:
    """Check token's rate limits, if enabled."""

    @wraps(view_func)
    async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
        token: Token | None = kwargs.get("token")
        if not token:
            log.error(
                "check_token_rate_limits decorator used without token_authenticated decorator"
            )
            return error_response("Internal server error", status=500)

        limits = await sync_to_async(token.get_limits)()
        log.debug("Rate limits for Token %r (ID: %s): %s", token.name, token.id, limits)

        if settings.AQUEDUCT_RATE_LIMIT_ENABLED and limits.has_any_rate_limit():
            model = (kwargs.get("pydantic_model") or {}).get("model")
            try:
                allowed, exceeded = await sync_to_async(check_and_reserve)(limits, token.id, model)
            except _REDIS_UNREACHABLE as e:
                return _limits_unavailable_response(token, e)
            except Exception as e:
                log.exception("Error checking rate limits for Token %r: %s", token.name, e)
                return error_response("Internal gateway error checking rate limits", status=500)

            if not allowed:
                # Wait until every exceeded bucket has ended
                retry_after = max(seconds_left for _message, seconds_left in exceeded)
                limits_word = "limit" if len(exceeded) == 1 else "limits"
                error_message = (
                    f"API key '{token.name}' has reached its own {limits_word}: "
                    + ", ".join(message for message, _seconds_left in exceeded)
                    + f". Retry after {format_retry_after(retry_after)}."
                )
                log.warning(
                    "Rate limit exceeded for Token %r (ID: %s). Details: %s",
                    token.name,
                    token.id,
                    error_message,
                )
                return error_response(
                    error_message,
                    code="key_rate_limit_exceeded",
                    status=429,
                    headers={"Retry-After": str(retry_after)},
                )

        return await view_func(request, *args, **kwargs)

    return wrapper
