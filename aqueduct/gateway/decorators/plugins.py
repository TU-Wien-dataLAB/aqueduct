import types
import typing
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal, cast

from django.core.handlers.asgi import ASGIRequest
from django.template.loader import render_to_string

from gateway.decorators.types import AsyncView, Decorator, ViewResult
from gateway.response_type import RawStreamingResponse
from management.plugins import PluginSnippet, after_hook, after_streaming_hook, before_hook

ResponseKind = Literal["json", "streaming", "json_or_streaming"]


def _type_name(t: Any) -> str:
    """A short, readable name for a request-body type.

    OpenAI ``CreateParams`` are often ``NonStreaming | Streaming`` unions, which
    report ``__name__ == "Union"``. Strip those suffixes to produce a stable base
    name (e.g. ``CompletionCreateParams``).
    """
    name = getattr(t, "__name__", None)
    if name and name != "Union":
        return str(name)
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if args and origin in (typing.Union, types.UnionType):
        bases = set()
        for arg in args:
            member = _type_name(arg)
            for suffix in ("NonStreaming", "Streaming"):
                if member.endswith(suffix):
                    member = member[: -len(suffix)]
                    break
            bases.add(member)
        if len(bases) == 1:
            return bases.pop()
        return " | ".join(sorted(bases))
    return str(t)


@dataclass(frozen=True)
class PluginEndpoint:
    """Metadata for a plugin-capable endpoint, used by the admin registry."""

    key: str
    pydantic_type: Any
    response_kind: ResponseKind

    @property
    def type_name(self) -> str:
        """A short, readable name for the request-body type."""
        return _type_name(self.pydantic_type)


#: Registry of plugin-capable endpoints, keyed by normalized path (no ``/v1/``).
#: Populated at import time by ``@run_plugins(endpoint_key=...)``.
_ENDPOINT_REGISTRY: dict[str, PluginEndpoint] = {}


def register_plugin_endpoint(
    endpoint_key: str, pydantic_type: Any, response_kind: ResponseKind
) -> None:
    """Register a plugin-capable endpoint in the admin registry."""
    _ENDPOINT_REGISTRY[endpoint_key] = PluginEndpoint(
        key=endpoint_key, pydantic_type=pydantic_type, response_kind=response_kind
    )


def get_plugin_endpoint_registry() -> dict[str, PluginEndpoint]:
    """Return the registry of plugin-capable endpoints.

    The registry is populated when the gateway views are imported. If it is still
    empty (e.g. the admin is rendered before the urlconf is loaded), importing the
    urlconf here triggers the view decorators to run and populate it.
    """
    if not _ENDPOINT_REGISTRY:
        from gateway import urls as _urls  # noqa: F401  (imports views -> registers endpoints)

    return dict(_ENDPOINT_REGISTRY)


def generate_plugin_stub(endpoints: list[dict[str, Any]], class_name: str = "MyPlugin") -> str:
    """Build a runnable ``PluginSnippet`` stub for the given endpoints.

    ``endpoints`` is a list of dicts with ``key``, ``type_name`` and
    ``response_kind`` (the shape produced by ``get_plugin_endpoint_registry()``).
    An empty list gives the default plugin code: every endpoint, every hook.
    """
    kinds = {e.get("response_kind") for e in endpoints} or {"json_or_streaming"}
    context = {
        "class_name": class_name,
        "keys": sorted({e["key"] for e in endpoints}),
        "type_names": sorted({e["type_name"] for e in endpoints if e.get("type_name")}),
        "has_json": bool(kinds & {"json", "json_or_streaming"}),
        "has_streaming": bool(kinds & {"streaming", "json_or_streaming"}),
    }
    return render_to_string("gateway/plugin_stub.py.txt", context).rstrip() + "\n"


def run_plugins(*, endpoint_key: str, pydantic_type: Any, response_kind: ResponseKind) -> Decorator:
    """Wrap a view to run plugins and register it as plugin-capable in the admin registry."""
    register_plugin_endpoint(endpoint_key, pydantic_type, response_kind)

    def decorator(fn: AsyncView) -> AsyncView:
        @wraps(fn)
        async def wrapper(request: ASGIRequest, *args: Any, **kwargs: Any) -> ViewResult:
            plugins: list[PluginSnippet] = getattr(request, "active_plugins", [])
            if not plugins:
                return await fn(request, *args, **kwargs)

            token = kwargs.get("token")
            body = kwargs.get("pydantic_model")

            final_body = before_hook(plugins, request, token, body)

            if final_body is not None:
                kwargs["pydantic_model"] = final_body

            response = await fn(request, *args, **kwargs)

            if isinstance(response, RawStreamingResponse):
                return cast("ViewResult", after_streaming_hook(plugins, request, response))
            return cast("ViewResult", after_hook(plugins, request, response))

        return wrapper

    return decorator
