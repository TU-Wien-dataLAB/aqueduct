import json
import warnings

from openai.types.chat import ChatCompletionChunk


def _build_chat_headers(access_token):
    return {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}


def _build_chat_payload(model, messages, max_completion_tokens=50, stream=False):
    payload = {"model": model, "messages": messages, "max_completion_tokens": max_completion_tokens}
    if stream:
        payload["stream"] = True
    return payload


async def _read_streaming_response_lines(response) -> list[str]:
    """
    Collect all streamed lines (each line is a data: ... event) from a StreamingHttpResponse.
    """
    streamed_lines = []
    async for chunk in response.streaming_content:
        chunk_text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        # SSE lines end with \n only; splitlines() would also split on U+2028 etc.
        for line_text in chunk_text.strip().split("\n"):
            stripped_line = line_text.strip()
            if stripped_line.startswith("data: "):
                data = stripped_line.removeprefix("data: ")
                if data == "[DONE]":
                    continue
                streamed_lines.append(data)
    return streamed_lines


def _parse_streamed_content_pieces(streamed_lines: list[str]) -> list[str]:
    """
    Parse each chunk as JSON and collect content pieces from OpenAI streaming response.
    """
    content_pieces = []
    for data in streamed_lines:
        try:
            chunk = ChatCompletionChunk.model_validate(json.loads(data))
        except Exception:
            warnings.warn("Chat completion request returned invalid JSON data!", stacklevel=2)
            continue
        choices = chunk.choices
        if choices:
            delta = choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                content_pieces.append(piece)
    return content_pieces
