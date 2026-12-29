from __future__ import annotations

import inspect
import logging
import time
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar

from django.core.exceptions import ValidationError

from management.models import Snippet, SnippetType, Token

if TYPE_CHECKING:
    from datetime import datetime

    from django.http import HttpRequest

    from gateway.response_type import RawJsonResponse, RawStreamingResponse

log = logging.getLogger("aqueduct")


class PluginSnippet:
    #: Normalized endpoint paths this plugin applies to (e.g. ``"chat/completions"``).
    #: Empty means the plugin applies to every endpoint.
    #: Different API URLs have different request types, so pick the matching hook:
    #: JSON-only endpoints (e.g. ``embeddings``, ``vector_stores/...``) are non-streaming;
    #: streaming-capable endpoints (e.g. ``chat/completions``, ``responses``) can be streaming.
    endpoints: ClassVar[list[str]] = []

    #: Internal bookkeeping for per-hook timing (not part of the plugin API).
    processing_time_ms: int = 0

    def before_request(
        self, request: HttpRequest, token: Token, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Run before the request is forwarded upstream.

        ``body`` is the validated request body (e.g. ``CompletionCreateParams`` for
        ``chat/completions``); ``token`` is the caller's ``Token``. Return the body to
        pass downstream, changed or not. Returning ``None`` is an error.
        Default: returns ``body``.
        """
        return body

    def after_response(self, response: RawJsonResponse) -> RawJsonResponse:
        """Run for non-streaming responses only (``RawJsonResponse``).

        Requires a non-streaming request type — i.e. a JSON-only API URL.
        Return ``response``, or a new ``RawJsonResponse`` to replace it. Returning
        ``None`` is an error. Default: returns ``response``.
        """
        return response

    def after_streaming_response(self, response: RawStreamingResponse) -> RawStreamingResponse:
        """Run for streaming responses only (``RawStreamingResponse``), before the
        first chunk is sent.

        Requires a streaming request type — i.e. a streaming-capable API URL
        (e.g. ``chat/completions``). Return the same ``response`` object: a new one
        would skip the usage logging, so returning anything else (or ``None``) is an
        error. Headers and status can be set on ``response``; to change the stream
        content, append a function that takes and returns a chunk to
        ``response.transforms``. Default: returns ``response``.
        """
        return response


def _record_call(plugin: PluginSnippet, start: float) -> None:
    duration_ms = int((time.monotonic() - start) * 1000)
    plugin.processing_time_ms = duration_ms
    log.debug("Plugin %s hook took %d ms", type(plugin).__name__, duration_ms)


def _endpoint(request: Any) -> str:
    """Return the normalized endpoint path for ``request`` (no leading/v1 prefix)."""
    return str(request.path.strip("/").removeprefix("v1/"))


def _plugin_applies(plugin: PluginSnippet, request: Any) -> bool:
    """Whether ``plugin`` should run for this request's endpoint.

    A plugin with an empty ``endpoints`` list applies to every endpoint;
    otherwise the normalized request path must be listed in ``endpoints``.
    """
    endpoints = plugin.endpoints
    if not endpoints:
        return True
    return _endpoint(request) in endpoints


def _hook_error(plugin: PluginSnippet, hook: str, expected: str, result: Any) -> TypeError:
    return TypeError(
        f"Plugin {type(plugin).__name__}.{hook} must return {expected}, got {type(result).__name__}"
    )


def call_before_request(plugin: PluginSnippet, request: Any, token: Any, body: Any) -> Any:
    """Call ``before_request`` and check that it returned a body."""
    result = plugin.before_request(request, token, body)
    # Requests without a body (e.g. GET /vector_stores) pass ``None`` in, so it may come back.
    if result is None and body is not None:
        raise _hook_error(plugin, "before_request", "the request body", result)
    return result


def call_after_response(plugin: PluginSnippet, response: Any) -> Any:
    """Call ``after_response`` and check that it returned a response."""
    from gateway.response_type import RawJsonResponse  # avoids a circular import

    result = plugin.after_response(response)
    # Some views return a plain ``HttpResponse`` (e.g. text transcriptions), which the
    # plugin may hand back untouched.
    if result is not response and not isinstance(result, RawJsonResponse):
        raise _hook_error(plugin, "after_response", "a RawJsonResponse", result)
    return result


def call_after_streaming_response(plugin: PluginSnippet, response: Any) -> Any:
    """Call ``after_streaming_response`` and check that it returned the same object."""
    result = plugin.after_streaming_response(response)
    if result is not response:
        raise _hook_error(
            plugin,
            "after_streaming_response",
            "the same RawStreamingResponse object it was given",
            result,
        )
    return result


def before_hook(plugins: list[PluginSnippet], request: Any, token: Any, body: Any) -> Any:
    """Run ``before_request`` hooks in order, each getting the previous one's body."""
    for plugin in plugins:
        if not _plugin_applies(plugin, request):
            continue
        start = time.monotonic()
        body = call_before_request(plugin, request, token, body)
        _record_call(plugin, start)
    return body


def after_hook(plugins: list[PluginSnippet], request: Any, response: Any) -> Any:
    """Run non-streaming ``after_response`` hooks in order.

    The response each plugin returns becomes the input to the next plugin; the
    final response is returned.
    """
    for plugin in plugins:
        if not _plugin_applies(plugin, request):
            continue
        start = time.monotonic()
        response = call_after_response(plugin, response)
        _record_call(plugin, start)
    return response


def after_streaming_hook(plugins: list[PluginSnippet], request: Any, response: Any) -> Any:
    """Run streaming ``after_streaming_response`` hooks in order on the same response."""
    for plugin in plugins:
        if not _plugin_applies(plugin, request):
            continue
        start = time.monotonic()
        response = call_after_streaming_response(plugin, response)
        _record_call(plugin, start)
    return response


def compile_plugin_class(code: str) -> type[PluginSnippet]:
    try:
        source = compile(code, "<plugin>", "exec")
    except SyntaxError as e:
        raise ValidationError(f"Syntax error: {e}") from e

    namespace: dict[str, Any] = {"PluginSnippet": PluginSnippet}
    try:
        exec(source, namespace)  # noqa: S102
    except Exception as e:
        raise ValidationError(f"Error executing plugin code: {e}") from e

    subclasses = [
        value
        for value in namespace.values()
        if inspect.isclass(value)
        and issubclass(value, PluginSnippet)
        and value is not PluginSnippet
    ]
    if not subclasses:
        raise ValidationError(
            "Snippet must define exactly one class that subclasses 'PluginSnippet'."
        )
    if len(subclasses) > 1:
        raise ValidationError(
            "Snippet must define exactly one class that subclasses 'PluginSnippet' "
            f"(found {len(subclasses)})."
        )
    return subclasses[0]


@lru_cache(maxsize=128)
def _plugin_class(pk: int, updated_at: datetime) -> type[PluginSnippet]:
    """Return the compiled class for a plugin snippet, keyed on ``(pk, updated_at)``.

    ``updated_at`` is part of the cache key so that editing a snippet in the admin
    (which bumps ``updated_at``) produces a fresh key and forces recompilation in
    *every* worker, not just the process that handled the save. This avoids the
    multi-process staleness that a ``pk``-only ``lru_cache`` would otherwise cause.
    """
    snippet = Snippet.objects.get(pk=pk)
    return compile_plugin_class(snippet.code)


def resolve_active_plugins() -> list[PluginSnippet]:
    rows = list(
        Snippet.objects.filter(type=SnippetType.PLUGIN, active=True)
        .order_by("order", "id")
        .values_list("pk", "updated_at")
    )
    return [_plugin_class(pk, updated_at)() for pk, updated_at in rows]
