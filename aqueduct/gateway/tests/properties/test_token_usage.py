"""Property tests: reading token usage from upstream responses.

Guarantees, for every upstream response:
1. `get_token_usage` never raises.
2. Every count it returns is a non-negative int.
3. The same counts give the same `Usage`, whatever shape the upstream sends them in.
"""

import logging

from django.test import SimpleTestCase, tag
from hypothesis import given
from hypothesis import strategies as st
from litellm.types.utils import ModelResponse, ModelResponseStream
from litellm.types.utils import Usage as LiteLLMUsage
from openai.types.responses import Response, ResponseCompletedEvent, ResponseUsage

from gateway.response_type import get_token_usage
from gateway.tests.properties.strategies import (
    any_token_count,
    invalid_token_counts,
    token_counts,
    upstream_json_payloads,
    usages,
)
from management.models import Usage
from mock_api.mock_configs import responses_detail_response

COUNT_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens")


def _chat_dict(u: Usage) -> dict:
    return {
        "usage": {
            "prompt_tokens": u.input_tokens,
            "completion_tokens": u.output_tokens,
            "total_tokens": u.total_tokens,
            "prompt_tokens_details": {"cached_tokens": u.cached_input_tokens},
            "completion_tokens_details": {"reasoning_tokens": u.reasoning_tokens},
        }
    }


def _responses_dict(u: Usage) -> dict:
    return {
        "usage": {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "total_tokens": u.total_tokens,
            "input_tokens_details": {
                "cached_tokens": u.cached_input_tokens,
                "cache_write_tokens": 0,
            },
            "output_tokens_details": {"reasoning_tokens": u.reasoning_tokens},
        }
    }


def _litellm_usage(u: Usage) -> LiteLLMUsage:
    return LiteLLMUsage(
        prompt_tokens=u.input_tokens,
        completion_tokens=u.output_tokens,
        total_tokens=u.total_tokens,
        prompt_tokens_details={"cached_tokens": u.cached_input_tokens},
        completion_tokens_details={"reasoning_tokens": u.reasoning_tokens},
    )


def _litellm_response(u: Usage) -> ModelResponse:
    return ModelResponse(model="m", usage=_litellm_usage(u))


def _litellm_last_stream_chunk(u: Usage) -> ModelResponseStream:
    return ModelResponseStream(model="m", choices=[], usage=_litellm_usage(u))


def _openai_response(u: Usage) -> Response:
    response = Response.model_validate(responses_detail_response(()))
    usage = ResponseUsage.model_validate(_responses_dict(u)["usage"])
    return response.model_copy(update={"usage": usage})


def _openai_completed_event(u: Usage) -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type="response.completed", sequence_number=1, response=_openai_response(u)
    )


# Each shape the gateway reads usage from, as (name, build the response from a Usage).
FULL_SHAPES = [
    ("chat dict", _chat_dict),
    ("Responses API dict", _responses_dict),
    ("LiteLLM ModelResponse", _litellm_response),
    ("LiteLLM last stream chunk", _litellm_last_stream_chunk),
    ("OpenAI Response", _openai_response),
    ("OpenAI response.completed event", _openai_completed_event),
]


def _cohere_dict(u: Usage) -> dict:
    """Cohere's `meta.tokens` carries input and output only."""
    return {"meta": {"tokens": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}}}


@tag("property")
class GetTokenUsageProperties(SimpleTestCase):
    def setUp(self):
        # Junk counts are logged on purpose; keep them out of the test output.
        logger = logging.getLogger("aqueduct")
        self.addCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.ERROR)

    @given(upstream_json_payloads)
    def test_never_raises_and_counts_are_valid(self, payload):
        """Guarantees 1 and 2, for any JSON an upstream could send."""
        usage = get_token_usage(payload)
        for field in COUNT_FIELDS:
            value = getattr(usage, field)
            self.assertIs(type(value), int, (field, payload))
            self.assertGreaterEqual(value, 0, (field, payload))

    @given(
        st.fixed_dictionaries(
            {
                "prompt_tokens": any_token_count,
                "completion_tokens": any_token_count,
                "input_tokens": any_token_count,
                "output_tokens": any_token_count,
                "prompt_tokens_details": st.fixed_dictionaries({"cached_tokens": any_token_count}),
                "completion_tokens_details": st.fixed_dictionaries(
                    {"reasoning_tokens": any_token_count}
                ),
            }
        )
    )
    def test_counts_are_valid_whatever_the_count_values(self, usage_dict):
        """Guarantee 2 where the shape is right but the values may be junk (null, -1, "5")."""
        usage = get_token_usage({"usage": usage_dict})
        for field in COUNT_FIELDS:
            value = getattr(usage, field)
            self.assertIs(type(value), int, (field, usage_dict))
            self.assertGreaterEqual(value, 0, (field, usage_dict))

    @given(invalid_token_counts, token_counts)
    def test_an_invalid_count_counts_as_zero(self, invalid, valid):
        with self.assertLogs("aqueduct", "WARNING"):
            usage = get_token_usage(
                {"usage": {"input_tokens": invalid, "completion_tokens": valid}}
            )
        self.assertEqual((usage.input_tokens, usage.output_tokens), (0, valid))

    def test_a_missing_count_counts_as_zero_without_a_warning(self):
        with self.assertNoLogs("aqueduct", "WARNING"):
            usage = get_token_usage({"usage": {"input_tokens": None, "output_tokens": 3}})
        self.assertEqual(usage, Usage(input_tokens=0, output_tokens=3))

    @given(usages, st.sampled_from(FULL_SHAPES))
    def test_every_shape_gives_the_same_usage(self, usage, shape):
        """Guarantee 3: chat, Responses API, LiteLLM and OpenAI objects, streamed or not."""
        name, build = shape
        self.assertEqual(get_token_usage(build(usage)), usage, name)

    @given(usages)
    def test_cohere_meta_gives_input_and_output(self, usage):
        """Guarantee 3 for Cohere's `meta.tokens`, which has no cached or reasoning count."""
        self.assertEqual(
            get_token_usage(_cohere_dict(usage)),
            Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens),
        )
