"""Generate request/response examples for the plugin test console.

The plugin test console lets a superuser select which API endpoint they are
simulating and see a sample request body and sample response body. Instead of a
hand-maintained list (which drifts when endpoints are added or removed), this
module reads the live plugin endpoint registry (populated by the ``@run_plugins``
decorator annotations on each view) and derives examples from the datatypes each
view declares:

* **request example** — from the endpoint's ``pydantic_type`` (the view's request
  body datatype).
* **response example** — from the matching response body datatype, formatted as
  JSON for JSON-only endpoints, SSE for streaming endpoints, and both for
  ``json_or_streaming`` endpoints.
"""

from __future__ import annotations

import json
from typing import Any

from litellm.types.utils import EmbeddingResponse, ModelResponse, TextCompletionResponse
from openai.types import Batch, FileObject, ImagesResponse, VectorStore
from openai.types.audio import Transcription
from openai.types.decision import Decision
from openai.types.responses import Response
from openai.types.vector_stores import VectorStoreFile, VectorStoreFileBatch
from pydantic import TypeAdapter

from gateway.decorators.plugins import get_plugin_endpoint_registry

#: Endpoint key (normalized path, no ``/v1/``) -> the JSON response body datatype
#: that the view builds. This mirrors the litellm/openai types each view returns.
#: Endpoints not listed fall back to a generic JSON object for their example.
_RESPONSE_TYPES: dict[str, type[Any]] = {
    "chat/completions": ModelResponse,
    "completions": TextCompletionResponse,
    "embeddings": EmbeddingResponse,
    "decisions": Decision,
    "responses": Response,
    "audio/transcriptions": Transcription,
    "images/generations": ImagesResponse,
    "images/edits": ImagesResponse,
    "batches": Batch,
    "files": FileObject,
    "vector_stores": VectorStore,
    "vector_stores/id": VectorStore,
    "vector_stores/id/files": VectorStoreFile,
    "vector_stores/id/files/id": VectorStoreFile,
    "vector_stores/id/file_batches": VectorStoreFileBatch,
    "vector_stores/id/file_batches/id": VectorStoreFileBatch,
}

#: Field-name hints used to pick readable placeholder values for string fields.
_STRING_HINTS: dict[str, str] = {
    "model": "gpt-4.1-nano",
    "object": "chat.completion",
    "id": "chatcmpl-...",
    "content": "Hello, world!",
    "url": "https://example.com/file.txt",
    "purpose": "assistants",
    "name": "example",
    "type": "text",
}

#: Optional fields worth including in a *request* example when a request type has
#: no required fields (e.g. ``responses``, ``vector_stores``), so the sample body
#: is not just ``{}``. Filled in this order, capped by ``_MAX_OPTIONAL_FIELDS``.
_REQUEST_PRIORITY_FIELDS: list[str] = [
    "model",
    "messages",
    "input",
    "prompt",
    "name",
    "query",
    "documents",
    "instructions",
    "file",
    "input_file_id",
]

_MAX_OPTIONAL_FIELDS = 4
_MAX_DEPTH = 6


def _resolve_ref(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    while "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        schema = defs.get(name, {})
    return schema


def _sample_from_schema(
    schema: dict[str, Any],
    defs: dict[str, Any],
    depth: int = 0,
    field: str | None = None,
    include_optional: bool = False,
) -> Any:
    """Build a concise sample value from a JSON schema.

    Only required object properties are filled (plus a few priority optional
    fields when ``include_optional`` is set for the request body) so the examples
    stay readable; ``$ref``/``$defs`` are resolved recursively.
    """
    if depth > _MAX_DEPTH:
        return None
    schema = _resolve_ref(schema, defs)
    schema_type = schema.get("type")

    if schema_type == "object":
        return _object_sample(schema, defs, depth, include_optional)
    if schema_type == "array":
        item = _sample_from_schema(schema.get("items", {}), defs, depth + 1)
        return [item] if item is not None else [{}]
    return _scalar_sample(schema, defs, depth, field)


def _object_sample(
    schema: dict[str, Any], defs: dict[str, Any], depth: int, include_optional: bool
) -> dict[str, Any]:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    result: dict[str, Any] = {}
    for prop in required:
        if prop in properties:
            value = _sample_from_schema(properties[prop], defs, depth + 1, prop)
            if value is not None:
                result[prop] = value
    if include_optional:
        for prop in _REQUEST_PRIORITY_FIELDS:
            if len(result) >= _MAX_OPTIONAL_FIELDS:
                break
            if prop in properties and prop not in required:
                value = _sample_from_schema(properties[prop], defs, depth + 1, prop)
                if value is not None:
                    result[prop] = value
    return result


def _scalar_sample(
    schema: dict[str, Any], defs: dict[str, Any], depth: int, field: str | None
) -> Any:
    schema_type = schema.get("type")

    if schema_type == "string":
        if schema.get("const"):
            return schema["const"]
        if schema.get("enum"):
            return schema["enum"][0]
        if schema.get("examples"):
            return schema["examples"][0]
        if field in _STRING_HINTS:
            return _STRING_HINTS[field]
        if field and field.endswith("_id"):
            return f"{field}..."
        return "..."

    if schema_type == "integer":
        return 0
    if schema_type == "number":
        return 0.0
    if schema_type == "boolean":
        return False
    if schema_type == "null":
        return None

    # Union: pick the first branch that yields a non-None value.
    for branch in schema.get("anyOf", []) + schema.get("oneOf", []):
        value = _sample_from_schema(branch, defs, depth + 1, field)
        if value is not None:
            return value
    return None


def _schema_example(pydantic_type: type[Any], *, request: bool = False) -> str:
    """Return a pretty JSON example for a request/response pydantic type."""
    try:
        schema = TypeAdapter(pydantic_type).json_schema()
    except Exception:
        return "{}"
    defs = schema.get("$defs", {})
    # For unions (e.g. NonStreaming | Streaming) use the first member.
    members = schema.get("anyOf") or schema.get("oneOf") or [schema]
    example = _sample_from_schema(members[0], defs, include_optional=request)
    return json.dumps(example, indent=2)


def _request_example(pydantic_type: Any) -> str:
    return _schema_example(pydantic_type, request=True)


def _json_response_example(key: str) -> str:
    response_type = _RESPONSE_TYPES.get(key)
    if response_type is None:
        return json.dumps({"object": "list", "data": []}, indent=2)
    return _schema_example(response_type)


def _streaming_example(key: str) -> str:
    """A representative SSE stream for the endpoint."""
    if key == "audio/speech":
        # The speech view streams raw audio bytes (not JSON chunks), so a chat
        # SSE illustration would be misleading.
        return (
            "Binary audio streamed as chunks (content-type: text/event-stream).\n"
            "Example: <audio bytes>\n"
            "...\n"
        )
    chunks = [
        {
            "id": "chatcmpl-...",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4.1-nano",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-...",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4.1-nano",
            "choices": [{"index": 0, "delta": {"content": " world!"}, "finish_reason": "stop"}],
        },
    ]
    lines = [f"data: {json.dumps(chunk)}" for chunk in chunks]
    lines.append("data: [DONE]")
    return "\n\n".join(lines) + "\n\n"


def _response_examples(key: str, response_kind: str) -> list[dict[str, str]]:
    """Return the response examples for an endpoint based on its response kind."""
    examples: list[dict[str, str]] = []
    if response_kind in ("json", "json_or_streaming"):
        examples.append(
            {"kind": "json", "label": "JSON response", "content": _json_response_example(key)}
        )
    if response_kind in ("streaming", "json_or_streaming"):
        examples.append(
            {"kind": "streaming", "label": "Streaming (SSE)", "content": _streaming_example(key)}
        )
    return examples


def build_api_examples() -> list[dict[str, Any]]:
    """Build the ``api_list`` for the plugin test console.

    Reads the live plugin endpoint registry (derived from the ``@run_plugins``
    annotations on each view), so endpoints are added/removed automatically as the
    gateway's views change.
    """
    entries: list[dict[str, Any]] = []
    for key, endpoint in get_plugin_endpoint_registry().items():
        entries.append(
            {
                "key": key,
                "type_name": endpoint.type_name,
                "response_kind": endpoint.response_kind,
                "request_example": _request_example(endpoint.pydantic_type),
                "response_examples": _response_examples(key, endpoint.response_kind),
            }
        )
    return sorted(entries, key=lambda item: item["key"])
