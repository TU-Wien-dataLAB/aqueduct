from django.core.exceptions import ValidationError
from django.test import TestCase

from gateway.response_type import RawJsonResponse
from management.models import Snippet, SnippetType
from management.plugins import (
    PluginSnippet,
    _plugin_class,
    after_hook,
    after_streaming_hook,
    before_hook,
    compile_plugin_class,
    resolve_active_plugins,
)

GOOD_PLUGIN = """\
class MyPlugin(PluginSnippet):
    endpoints = ["chat/completions"]

    def before_request(self, request, token, body):
        body["flagged"] = True
        return body

    def after_response(self, response):
        self.seen = response
        return response
"""

BAD_SYNTAX = "class MyPlugin(PluginSnippet):\n   def before_request(self"


class _FakeRequest:
    def __init__(self, path: str) -> None:
        self.path = path


class PluginBaseTestCase(TestCase):
    def test_default_hooks_return_their_input(self):
        p = PluginSnippet()
        self.assertEqual(p.before_request("r", "t", "b"), "b")
        self.assertEqual(p.after_response("resp"), "resp")
        self.assertEqual(p.after_streaming_response("resp"), "resp")

    def test_default_endpoints_is_empty(self):
        self.assertEqual(PluginSnippet.endpoints, [])


class CompilePluginTestCase(TestCase):
    def test_compiles_valid_plugin(self):
        cls = compile_plugin_class(GOOD_PLUGIN)
        self.assertTrue(issubclass(cls, PluginSnippet))
        self.assertIsNot(cls, PluginSnippet)
        self.assertEqual(cls.endpoints, ["chat/completions"])

    def test_base_class_auto_injected(self):
        cls = compile_plugin_class("class P(PluginSnippet):\n    pass\n")
        self.assertTrue(issubclass(cls, PluginSnippet))

    def test_rejects_syntax_error(self):
        with self.assertRaises(ValidationError):
            compile_plugin_class(BAD_SYNTAX)

    def test_rejects_exec_error(self):
        with self.assertRaises(ValidationError):
            compile_plugin_class("raise RuntimeError('boom')")

    def test_rejects_no_subclass(self):
        with self.assertRaises(ValidationError):
            compile_plugin_class("x = 1")

    def test_rejects_non_subclass(self):
        with self.assertRaises(ValidationError):
            compile_plugin_class("class Anything:\n    pass\n")

    def test_rejects_multiple_subclasses(self):
        with self.assertRaises(ValidationError):
            compile_plugin_class(
                "class A(PluginSnippet):\n    pass\n\nclass B(PluginSnippet):\n    pass\n"
            )


class ResolvePluginsTestCase(TestCase):
    def setUp(self):
        _plugin_class.cache_clear()

    def _plugin(self, name: str, cap: str, active: bool = True, order: int = 0) -> Snippet:
        return Snippet.objects.create(
            name=name,
            type=SnippetType.PLUGIN,
            active=active,
            order=order,
            code=(
                f"class P(PluginSnippet):\n    def after_response(self, response):\n        {cap}\n"
            ),
        )

    def test_no_active_plugins_by_default(self):
        self.assertEqual(resolve_active_plugins(), [])

    def test_only_active_plugins_resolved(self):
        self._plugin("on", "pass", active=True)
        self._plugin("off", "pass", active=False)
        plugins = resolve_active_plugins()
        self.assertEqual(len(plugins), 1)
        self.assertEqual(type(plugins[0]).__name__, "P")

    def test_config_snippets_are_not_plugins(self):
        Snippet.objects.create(
            name="cfg",
            type=SnippetType.CONFIG,
            active=True,
            code="class C(ConfigSnippet):\n    pass\n",
        )
        self.assertEqual(resolve_active_plugins(), [])

    def test_ordered_by_order_pk(self):
        self._plugin("first", "pass", order=2)
        self._plugin("second", "pass", order=0)
        self._plugin("third", "pass", order=1)
        expected = list(
            Snippet.objects.filter(type=SnippetType.PLUGIN, active=True)
            .order_by("order", "id")
            .values_list("pk", "updated_at")
        )
        instances = resolve_active_plugins()
        for pk, updated_at in expected:
            _plugin_class(pk, updated_at)
        self.assertIsInstance(instances[0], PluginSnippet)
        self.assertEqual(len(instances), len(expected))

    def test_fresh_instance_per_call_and_class_cached(self):
        self._plugin("on", "pass")
        plugins_a = resolve_active_plugins()
        plugins_b = resolve_active_plugins()
        self.assertIsNot(plugins_a[0], plugins_b[0])
        self.assertIs(type(plugins_a[0]), type(plugins_b[0]))

    def test_cache_invalidated_on_snippet_update(self):
        snippet = self._plugin("on", "pass", active=True)
        old_cls = type(resolve_active_plugins()[0])

        snippet.code = (
            "class P(PluginSnippet):\n"
            "    def before_request(self, request, token, body):\n"
            "        body['updated'] = True\n"
            "        return body\n"
        )
        snippet.save()

        new_cls = type(resolve_active_plugins()[0])
        self.assertIsNot(new_cls, old_cls, "Updating a plugin must recompile its class")

    def test_cache_invalidated_on_snippet_delete(self):
        snippet = self._plugin("on", "pass", active=True)
        _plugin_class(snippet.pk, snippet.updated_at)  # populate the cache
        snippet.delete()
        # Cache must be cleared so a re-query raises instead of returning a stale class.
        with self.assertRaises(Snippet.DoesNotExist):
            _plugin_class(snippet.pk, snippet.updated_at)


class DispatchPluginsTestCase(TestCase):
    def _make(self, before=None, after=None, on_stream_after=None, endpoints=None) -> PluginSnippet:
        class P(PluginSnippet):
            pass

        if before is not None:
            P.before_request = staticmethod(before)
        if after is not None:
            P.after_response = staticmethod(after)
        if on_stream_after is not None:
            P.after_streaming_response = staticmethod(on_stream_after)
        if endpoints is not None:
            P.endpoints = endpoints
        return P()

    def test_before_hook_pipeline(self):
        calls = []

        def a(request, token, body):
            calls.append("a")
            body["a"] = 1
            return body

        def b(request, token, body):
            calls.append("b")
            return body

        plugins = [self._make(before=a), self._make(before=b)]
        body = {"x": 0}
        result = before_hook(plugins, _FakeRequest("chat/completions"), "tok", body)
        self.assertEqual(result, {"x": 0, "a": 1})
        self.assertEqual(calls, ["a", "b"])

    def test_before_hook_records_processing_time(self):
        p = self._make(before=lambda r, t, b: b)
        before_hook([p], _FakeRequest("chat/completions"), "tok", {})
        self.assertIsInstance(p.processing_time_ms, int)

    def test_after_hook_runs_all(self):
        calls = []

        def a(response):
            calls.append(("a", response))
            return response

        def b(response):
            calls.append(("b", response))
            return response

        plugins = [self._make(after=a), self._make(after=b)]
        result = after_hook(plugins, _FakeRequest("chat/completions"), "resp")
        self.assertEqual(result, "resp")
        self.assertEqual(calls, [("a", "resp"), ("b", "resp")])

    def test_after_hook_replaces_response(self):
        replacement = RawJsonResponse({"replaced": True})
        plugins = [self._make(after=lambda r: replacement)]
        original = RawJsonResponse({"orig": True})
        result = after_hook(plugins, _FakeRequest("chat/completions"), original)
        self.assertIs(result, replacement)

    def test_before_hook_rejects_none(self):
        plugins = [self._make(before=lambda r, t, b: None)]
        with self.assertRaisesRegex(TypeError, "before_request must return the request body"):
            before_hook(plugins, _FakeRequest("chat/completions"), "tok", {"x": 0})

    def test_before_hook_allows_none_for_requests_without_body(self):
        result = before_hook([PluginSnippet()], _FakeRequest("vector_stores"), "tok", None)
        self.assertIsNone(result)

    def test_after_hook_rejects_anything_but_a_json_response(self):
        for bad in (None, {"replaced": True}):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "RawJsonResponse"):
                after_hook(
                    [self._make(after=lambda r, bad=bad: bad)],
                    _FakeRequest("chat/completions"),
                    RawJsonResponse({"orig": True}),
                )

    def test_after_hook_records_processing_time(self):
        p = self._make(after=lambda r: r)
        after_hook([p], _FakeRequest("chat/completions"), "resp")
        self.assertIsInstance(p.processing_time_ms, int)

    def test_after_streaming_hook_runs_all(self):
        seen = []

        def a(response):
            seen.append(("a", response))
            return response

        def b(response):
            seen.append(("b", response))
            return response

        plugins = [self._make(on_stream_after=a), self._make(on_stream_after=b)]
        result = after_streaming_hook(plugins, _FakeRequest("chat/completions"), "resp")
        self.assertEqual(result, "resp")
        self.assertEqual(seen, [("a", "resp"), ("b", "resp")])

    def test_after_streaming_hook_rejects_anything_but_the_same_object(self):
        for bad in (None, "new response"):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "the same"):
                after_streaming_hook(
                    [self._make(on_stream_after=lambda r, bad=bad: bad)],
                    _FakeRequest("chat/completions"),
                    "resp",
                )

    def test_plugin_skipped_for_non_listed_endpoint(self):
        calls = []

        def a(request, token, body):
            calls.append(body)
            return body

        plugin = self._make(before=a, endpoints=["chat/completions"])
        before_hook([plugin], _FakeRequest("/v1/chat/completions"), "tok", {"x": 1})
        before_hook([plugin], _FakeRequest("/v1/embeddings"), "tok", {"x": 2})
        self.assertEqual(calls, [{"x": 1}], "plugin must only run on its listed endpoint")

    def test_endpoint_normalizes_v1_and_leading_slash(self):
        calls = []

        def a(request, token, body):
            calls.append(True)
            return body

        plugin = self._make(before=a, endpoints=["chat/completions"])
        before_hook([plugin], _FakeRequest("/v1/chat/completions"), "tok", {})
        before_hook([plugin], _FakeRequest("/chat/completions"), "tok", {})
        self.assertEqual(calls, [True, True])
