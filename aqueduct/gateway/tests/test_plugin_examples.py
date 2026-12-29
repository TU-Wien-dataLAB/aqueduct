"""Tests for the plugin test-console request/response example generation."""

import json
from unittest.mock import patch

import openai
from django.test import SimpleTestCase

from gateway.decorators.plugins import PluginEndpoint, get_plugin_endpoint_registry
from gateway.plugin_examples import (
    _json_response_example,
    _request_example,
    _response_examples,
    _streaming_example,
    build_api_examples,
)


class BuildApiExamplesTestCase(SimpleTestCase):
    def test_includes_all_registry_endpoints(self) -> None:
        entries = build_api_examples()
        keys = {entry["key"] for entry in entries}
        self.assertIn("chat/completions", keys)
        self.assertIn("embeddings", keys)
        self.assertIn("audio/speech", keys)

    def test_entries_sorted_by_key(self) -> None:
        keys = [entry["key"] for entry in build_api_examples()]
        self.assertEqual(keys, sorted(keys))

    def test_chat_completions_has_request_and_both_response_kinds(self) -> None:
        chat = next(e for e in build_api_examples() if e["key"] == "chat/completions")
        request = json.loads(chat["request_example"])
        self.assertIn("messages", request)
        self.assertIn("model", request)
        kinds = {ex["kind"] for ex in chat["response_examples"]}
        self.assertEqual(kinds, {"json", "streaming"})

    def test_json_only_endpoint_has_only_json_response(self) -> None:
        embeddings = next(e for e in build_api_examples() if e["key"] == "embeddings")
        self.assertEqual([ex["kind"] for ex in embeddings["response_examples"]], ["json"])

    def test_streaming_only_endpoint_has_only_streaming_response(self) -> None:
        speech = next(e for e in build_api_examples() if e["key"] == "audio/speech")
        self.assertEqual([ex["kind"] for ex in speech["response_examples"]], ["streaming"])

    def test_examples_keyed_exactly_like_registry(self) -> None:
        """The console example list is derived from the live plugin registry."""
        registry_keys = set(get_plugin_endpoint_registry())
        example_keys = {entry["key"] for entry in build_api_examples()}
        self.assertEqual(example_keys, registry_keys)


class BuildApiExamplesSyncTestCase(SimpleTestCase):
    """Adding/removing an API endpoint updates the console examples."""

    @staticmethod
    def _endpoint(key: str) -> PluginEndpoint:
        return PluginEndpoint(
            key=key, pydantic_type=openai.types.EmbeddingCreateParams, response_kind="json"
        )

    def test_adding_api_adds_its_example(self) -> None:
        with patch("gateway.plugin_examples.get_plugin_endpoint_registry", return_value={}):
            self.assertEqual(build_api_examples(), [])

        with patch(
            "gateway.plugin_examples.get_plugin_endpoint_registry",
            return_value={"custom/foo": self._endpoint("custom/foo")},
        ):
            entries = build_api_examples()
            self.assertEqual([entry["key"] for entry in entries], ["custom/foo"])
            entry = entries[0]
            self.assertEqual(entry["type_name"], "EmbeddingCreateParams")
            self.assertIn("model", json.loads(entry["request_example"]))
            self.assertEqual([ex["kind"] for ex in entry["response_examples"]], ["json"])

    def test_removing_api_removes_its_example(self) -> None:
        with patch(
            "gateway.plugin_examples.get_plugin_endpoint_registry",
            return_value={"custom/foo": self._endpoint("custom/foo")},
        ):
            self.assertEqual([entry["key"] for entry in build_api_examples()], ["custom/foo"])

        with patch("gateway.plugin_examples.get_plugin_endpoint_registry", return_value={}):
            self.assertEqual(build_api_examples(), [])


class ExampleHelpersTestCase(SimpleTestCase):
    def test_response_examples_json_or_streaming(self) -> None:
        examples = _response_examples("chat/completions", "json_or_streaming")
        self.assertEqual([ex["kind"] for ex in examples], ["json", "streaming"])

    def test_response_examples_json_only(self) -> None:
        examples = _response_examples("embeddings", "json")
        self.assertEqual([ex["kind"] for ex in examples], ["json"])

    def test_response_examples_streaming_only(self) -> None:
        examples = _response_examples("audio/speech", "streaming")
        self.assertEqual([ex["kind"] for ex in examples], ["streaming"])

    def test_request_example_is_valid_json_object(self) -> None:
        import openai

        example = json.loads(_request_example(openai.types.EmbeddingCreateParams))
        self.assertIsInstance(example, dict)
        self.assertIn("model", example)

    def test_streaming_example_is_sse(self) -> None:
        content = _streaming_example("chat/completions")
        self.assertIn("data: ", content)
        self.assertIn("data: [DONE]", content)

    def test_json_response_example_parses(self) -> None:
        example = json.loads(_json_response_example("chat/completions"))
        self.assertIsInstance(example, dict)
