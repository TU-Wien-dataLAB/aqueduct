"""Property tests: streamed responses as clients read them.

1. Every streamed event survives any line splitter: split with `str.splitlines()` (as
   httpx's `iter_lines()` and many hand-written clients do), each `data:` line is still
   whole JSON, and the client gets back exactly the text the upstream sent, even half
   an emoji (a lone surrogate).
"""

import json
import re
from unittest.mock import AsyncMock, MagicMock

from asgiref.sync import async_to_sync
from django.test import SimpleTestCase, tag
from hypothesis import example, given
from hypothesis import strategies as st
from litellm.types.utils import ModelResponseStream
from mcp import JSONRPCResponse

from gateway.response_type import RawStreamingResponse

# Any text, with extra weight on the characters str.splitlines() treats as line breaks.
LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
# Lone surrogates are included: an upstream can send one as a JSON escape ("\ud83d", half
# an emoji). A high surrogate right before a low one can't arrive that way, because
# parsing the JSON already joins them into one character.
SURROGATE_PAIR = re.compile("[\ud800-\udbff][\udc00-\udfff]")
texts = st.text(st.sampled_from(LINE_BREAKS) | st.characters(), max_size=30).filter(
    lambda text: not SURROGATE_PAIR.search(text)
)


def _openai_chunk(text: str) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1", model="m", created=1, choices=[{"index": 0, "delta": {"content": text}}]
    )


def _openai_text(event: dict) -> str:
    return event["choices"][0]["delta"]["content"]


def _mcp_chunk(text: str) -> JSONRPCResponse:
    return JSONRPCResponse(jsonrpc="2.0", id=0, result={"text": text})


def _mcp_text(event: dict) -> str:
    return event["result"]["text"]


MODES = {"openai": (_openai_chunk, _openai_text), "mcp": (_mcp_chunk, _mcp_text)}


@tag("property")
class StreamedEventProperties(SimpleTestCase):
    def _stream(self, mode: str, chunks: list) -> bytes:
        async def content():
            for chunk in chunks:
                yield chunk

        request_log = None
        if mode == "openai":
            request_log = AsyncMock(token_usage=None, response_time_ms=None, token_id=1)
            request_log.save = MagicMock()
        response = RawStreamingResponse(
            streaming_content=content(), request_log=request_log, mode=mode
        )

        async def read() -> bytes:
            return b"".join([part async for part in response.streaming_content])

        return async_to_sync(read)()

    @given(st.sampled_from(sorted(MODES)), st.lists(texts, min_size=1, max_size=5))
    # Found by Hypothesis: a raw U+0085 in the JSON split the event for splitlines().
    @example(mode="openai", sent=["\x85"])
    # Found by Hypothesis: a lone surrogate could not be serialized and ended the stream.
    @example(mode="openai", sent=["\ud83d"])
    def test_every_event_survives_splitlines(self, mode, sent):
        build, read_text = MODES[mode]
        body = self._stream(mode, [build(text) for text in sent]).decode()

        lines = [line for line in body.splitlines() if line]
        events = [line.removeprefix("data: ") for line in lines if line != "data: [DONE]"]
        self.assertTrue(all(line.startswith("data: ") for line in lines), lines)
        self.assertEqual([read_text(json.loads(event)) for event in events], sent)
