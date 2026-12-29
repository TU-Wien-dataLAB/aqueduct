import json
from typing import ClassVar

from django.test import override_settings

from gateway.tests.utils.base import ChatCompletionsBase
from management.models import Snippet, SnippetType
from management.plugins import _plugin_class, compile_plugin_class

#: Plugin snippet that passes VS Code Copilot Chat's ``reasoning_effort`` to GLM's chat
#: template on vLLM. Paste this into Admin -> Snippets -> Plugin.
VSCODE_TO_VLLM_PLUGIN = """\
class VscodeToGlm(PluginSnippet):
    \"\"\"Send VS Code's effort level (low, high, max) to where GLM's chat template reads it.

    GLM 5.3 reads `reasoning_effort` and ignores `thinking`. Other models are left alone.
    \"\"\"
    endpoints = ["chat/completions"]

    def before_request(self, request, token, body):
        if "glm" not in str(body.get("model", "")).lower():
            return body
        body = dict(body)
        effort = body.pop("reasoning_effort", None)
        if effort is not None:
            template_kwargs = dict(body.get("chat_template_kwargs") or {})
            template_kwargs["reasoning_effort"] = effort
            body["chat_template_kwargs"] = template_kwargs
        return body
"""


@override_settings(TIKA_SERVER_URL=None)
class VscodeToVllmPluginTest(ChatCompletionsBase):
    MESSAGES: ClassVar[list[dict[str, str]]] = [{"role": "user", "content": "hello"}]

    def setUp(self):
        super().setUp()
        _plugin_class.cache_clear()

    def tearDown(self):
        _plugin_class.cache_clear()
        super().tearDown()

    def _seed_plugin(self) -> Snippet:
        # The mock router has no GLM model, so match the test model instead.
        return Snippet.objects.create(
            name="vscode->vllm",
            type=SnippetType.PLUGIN,
            active=True,
            order=0,
            code=VSCODE_TO_VLLM_PLUGIN.replace('"glm"', '"gpt"'),
        )

    def _post_vscode_style(self, extra: dict | None = None):
        """POST a VS Code-Copilot-style chat completion (OpenAI ``reasoning_effort``)."""
        payload = {"model": self.model, "messages": self.MESSAGES, "max_completion_tokens": 50}
        payload.update(extra or {})
        request = {"path": self.url, "data": json.dumps(payload), "headers": self.headers}
        return self.client.post(**request, content_type="application/json")

    def test_effort_moves_to_chat_template_kwargs(self):
        self._seed_plugin()
        for effort in ("low", "high", "max"):
            with self.subTest(effort=effort):
                resp = self._post_vscode_style({"reasoning_effort": effort})
                self.assertEqual(resp.status_code, 200)
                forwarded = self.mock_server.get_last_request("chat/completions")
                self.assertNotIn("reasoning_effort", forwarded)
                self.assertEqual(forwarded["chat_template_kwargs"], {"reasoning_effort": effort})

    def test_other_models_are_left_alone(self):
        plugin = compile_plugin_class(VSCODE_TO_VLLM_PLUGIN)()
        body = {"model": "qwen", "reasoning_effort": "high"}
        self.assertEqual(plugin.before_request(None, None, dict(body)), body)

    def test_no_effort_leaves_body_untouched(self):
        self._seed_plugin()
        resp = self._post_vscode_style()
        self.assertEqual(resp.status_code, 200)
        forwarded = self.mock_server.get_last_request("chat/completions")
        self.assertIsNotNone(forwarded)
        self.assertNotIn("reasoning_effort", forwarded)
        self.assertNotIn("chat_template_kwargs", forwarded)
