"""Tests for how plugin hooks observe and mutate streaming responses.

These answer three questions:
* does ``after_streaming_response`` receive the streaming response (and can it
  change status/headers, not content)?
* is a non-streaming request routed to ``after_response`` instead?
* does a plugin only affect the endpoints it declares (``endpoints``), so not
  "every" streaming response is touched?
"""

from http import HTTPStatus
from typing import ClassVar

from django.test import override_settings

from gateway.tests.utils import _read_streaming_response_lines
from gateway.tests.utils.base import ChatCompletionsBase
from management.models import Snippet, SnippetType
from management.plugins import _plugin_class

CALLED: list[str] = []
SEEN: dict[str, object] = {}

#: Mutates the streaming response's status + header, and records what it saw.
STREAM_MUTATOR = """\
from gateway.tests.test_streaming_plugin_behavior import CALLED, SEEN

class StreamMutator(PluginSnippet):
    endpoints = ["chat/completions"]

    def after_streaming_response(self, response):
        CALLED.append("after_streaming_response")
        SEEN["type"] = type(response).__name__
        SEEN["status_code"] = response.status_code
        SEEN["content_type"] = response.get("Content-Type")
        SEEN["has_streaming_content"] = hasattr(response, "streaming_content")
        # Mutate status + header, then hand the (same) response back.
        response.status_code = 201
        response["X-Plugin"] = "streamed"
        return response

    def after_response(self, response):
        CALLED.append("after_response")
"""

#: Records which hook fires for a non-streaming request.
NONSTREAM_TAPPER = """\
from gateway.tests.test_streaming_plugin_behavior import CALLED

class NonStreamTapper(PluginSnippet):
    endpoints = ["chat/completions"]

    def after_response(self, response):
        CALLED.append("after_response")

    def after_streaming_response(self, response):
        CALLED.append("after_streaming_response")
        return response
"""

#: Runs on every endpoint (endpoints == []).
GLOBAL_STREAM_TAPPER = """\
from gateway.tests.test_streaming_plugin_behavior import CALLED

class GlobalStreamTapper(PluginSnippet):
    endpoints = []

    def after_streaming_response(self, response):
        CALLED.append("after_streaming_response")
        return response
"""

#: Targets a different endpoint, so it must NOT fire for chat/completions.
MISMATCHED_STREAM_TAPPER = """\
from gateway.tests.test_streaming_plugin_behavior import CALLED

class MismatchedStreamTapper(PluginSnippet):
    endpoints = ["embeddings"]

    def after_streaming_response(self, response):
        CALLED.append("after_streaming_response")
        return response
"""


@override_settings(TIKA_SERVER_URL=None)
class StreamingPluginBehaviorTest(ChatCompletionsBase):
    MESSAGES: ClassVar[list[dict[str, str]]] = [{"role": "user", "content": "hello"}]

    def setUp(self) -> None:
        super().setUp()
        _plugin_class.cache_clear()
        CALLED.clear()
        SEEN.clear()

    def tearDown(self) -> None:
        _plugin_class.cache_clear()
        super().tearDown()

    async def _seed(self, code: str) -> None:
        await Snippet.objects.acreate(
            name="stream-plugin", type=SnippetType.PLUGIN, active=True, order=0, code=code
        )

    async def test_after_streaming_response_receives_raw_streaming_response(self):
        await self._seed(STREAM_MUTATOR)
        response = await self._send_chat_completion_streaming(self.MESSAGES)

        # The plugin mutated the response status + header, so they reach the client.
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.get("X-Plugin"), "streamed")

        # The streamed content is still delivered as SSE.
        lines = await _read_streaming_response_lines(response)
        self.assertTrue(lines, "expected streamed SSE data lines")

        # What the hook actually received:
        self.assertEqual(SEEN["type"], "RawStreamingResponse")
        self.assertEqual(SEEN["content_type"], "text/event-stream")
        self.assertTrue(SEEN["has_streaming_content"])
        self.assertIn("after_streaming_response", CALLED)
        # `after_response` is for non-streaming only -> must NOT fire here.
        self.assertNotIn("after_response", CALLED)

    def test_non_streaming_request_uses_after_response(self):
        Snippet.objects.create(
            name="nonstream", type=SnippetType.PLUGIN, active=True, order=0, code=NONSTREAM_TAPPER
        )
        response = self._send_chat_completion(self.MESSAGES)
        self.assertEqual(response.status_code, HTTPStatus.OK)
        self.assertIn("after_response", CALLED)
        self.assertNotIn("after_streaming_response", CALLED)

    async def test_plugin_with_empty_endpoints_applies_to_streaming(self):
        await self._seed(GLOBAL_STREAM_TAPPER)
        response = await self._send_chat_completion_streaming(self.MESSAGES)
        self.assertEqual(response.status_code, HTTPStatus.OK)
        self.assertIn("after_streaming_response", CALLED)

    async def test_plugin_with_unrelated_endpoint_skips_streaming(self):
        await self._seed(MISMATCHED_STREAM_TAPPER)
        response = await self._send_chat_completion_streaming(self.MESSAGES)
        self.assertEqual(response.status_code, HTTPStatus.OK)
        self.assertNotIn("after_streaming_response", CALLED)
