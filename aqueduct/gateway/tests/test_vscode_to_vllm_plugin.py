import json
from typing import ClassVar

from django.test import override_settings

from gateway.tests.utils.base import ChatCompletionsBase
from management.models import Snippet, SnippetType
from management.plugins import _plugin_class

#: Plugin snippet that maps VS Code Copilot Chat's OpenAI ``reasoning_effort`` to the
#: GLM/vLLM ``thinking`` flag. Paste this into Admin -> Snippets -> Plugin.
VSCODE_TO_VLLM_PLUGIN = """\
import logging

log = logging.getLogger("aqueduct.plugins.vscode")


class VscodeToVllm(PluginSnippet):
    \"\"\"Map VS Code Copilot Chat's `reasoning_effort` to GLM/vLLM `thinking`.

    VS Code sends `reasoning_effort` (high/max/low); GLM via vLLM uses a `thinking`
    toggle instead, so we translate it and drop the OpenAI-only key. The request is
    logged so you can see what VS Code actually sends.
    \"\"\"
    endpoints = ["chat/completions"]

    def before_request(self, request, token, body):
        body = dict(body)  # copy; don't mutate the caller's dict
        log.info("vscode->vllm received body: %s", body)
        effort = body.pop("reasoning_effort", None)
        if effort is not None:
            body["thinking"] = {
                "type": "enabled" if effort in ("high", "max") else "disabled"
            }
        log.info("vscode->vllm forwarded body: %s", body)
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
        return Snippet.objects.create(
            name="vscode->vllm",
            type=SnippetType.PLUGIN,
            active=True,
            order=0,
            code=VSCODE_TO_VLLM_PLUGIN,
        )

    def _post_vscode_style(self, extra: dict | None = None):
        """POST a VS Code-Copilot-style chat completion (OpenAI ``reasoning_effort``)."""
        payload = {"model": self.model, "messages": self.MESSAGES, "max_completion_tokens": 50}
        payload.update(extra or {})
        request = {"path": self.url, "data": json.dumps(payload), "headers": self.headers}
        return self.client.post(**request, content_type="application/json")

    def test_reasoning_effort_mapped_to_thinking(self):
        self._seed_plugin()
        resp = self._post_vscode_style({"reasoning_effort": "high"})
        self.assertEqual(resp.status_code, 200)
        forwarded = self.mock_server.get_last_request("chat/completions")
        self.assertIsNotNone(forwarded, "The transformed request should reach the upstream.")
        self.assertNotIn("reasoning_effort", forwarded)
        self.assertEqual(forwarded.get("thinking"), {"type": "enabled"})

    def test_low_effort_disables_thinking(self):
        self._seed_plugin()
        resp = self._post_vscode_style({"reasoning_effort": "low"})
        self.assertEqual(resp.status_code, 200)
        forwarded = self.mock_server.get_last_request("chat/completions")
        self.assertEqual(forwarded.get("thinking"), {"type": "disabled"})

    def test_no_effort_leaves_body_untouched(self):
        self._seed_plugin()
        resp = self._post_vscode_style()
        self.assertEqual(resp.status_code, 200)
        forwarded = self.mock_server.get_last_request("chat/completions")
        self.assertIsNotNone(forwarded)
        self.assertNotIn("reasoning_effort", forwarded)
        self.assertNotIn("thinking", forwarded)
