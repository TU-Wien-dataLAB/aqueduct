"""Public-model budgets through gateway endpoints; no distributed-state claim."""

import json
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

from django.core.cache import cache
from django.test import override_settings
from django.urls import reverse

from gateway.config import get_router, get_router_config
from gateway.tests.utils import _build_chat_headers
from gateway.tests.utils.base import INTEGRATION_TEST_BACKEND, GatewayIntegrationTestCase
from management.models import AccessEffect, AccessRule, Request, Resource, ResourceKind, Token


@contextmanager
def model_rpm_limits(limits):
    config = get_router_config()
    updated = deepcopy(config)
    for model in updated["model_list"]:
        info = model.setdefault("model_info", {})
        info.pop("rpm", None)
        if model["model_name"] in limits:
            info["rpm"] = limits[model["model_name"]]
    with patch.dict(config, updated, clear=True):
        yield


@override_settings(AQUEDUCT_RATE_LIMIT_ENABLED=False)
class PublicModelLimitTests(GatewayIntegrationTestCase):
    def setUp(self):
        super().setUp()
        if INTEGRATION_TEST_BACKEND != "openai":
            self.skipTest("These model names require the OpenAI test configuration")
        cache.clear()
        self.addCleanup(cache.clear)
        self.enterContext(model_rpm_limits({"text-embedding-ada-002": 1}))
        clock = patch(
            "django.utils.timezone.now",
            return_value=datetime(2026, 7, 2, 10, 0, 45, 500000, tzinfo=UTC),
        )
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.url = reverse("gateway:embeddings")

    def post_embedding(self, model, client=None, headers=None):
        return (client or self.client).post(
            self.url,
            data=json.dumps({"model": model, "input": "Hello"}),
            headers=headers or self.headers,
            content_type="application/json",
        )

    def test_aliases_and_different_tokens_share_one_public_model_budget(self):
        other_token, _ = self.create_new_user()
        self.assertEqual(self.post_embedding("embed").status_code, 200)
        with patch("litellm.Router.aembedding", new_callable=AsyncMock) as upstream:
            response = self.post_embedding(
                "text-embedding-ada-002", self.client_class(), _build_chat_headers(other_token)
            )
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response["Retry-After"], "15")
            self.assertEqual(
                response.json()["error"],
                {
                    "message": "Model 'text-embedding-ada-002' has reached its shared limit of "
                    "1 request per minute across all users. Retry after 15s.",
                    "type": "rate_limit_error",
                    "code": "model_rate_limit_exceeded",
                },
            )
            upstream.assert_not_awaited()

    def test_rate_limited_request_is_logged(self):
        """A request rejected by the public model budget is logged with status 429,
        under the model name its alias resolves to."""
        self.assertEqual(self.post_embedding("embed").status_code, 200)
        self.assertEqual(self.post_embedding("embed").status_code, 429)

        rejected = Request.objects.get(status_code=429)
        self.assertEqual(rejected.token.key_hash, Token._hash_key(self.AQUEDUCT_ACCESS_TOKEN))
        self.assertEqual(rejected.model, "text-embedding-ada-002")
        self.assertEqual(rejected.path, self.url)

    def test_denied_tokens_cannot_consume_a_public_model_budget(self):
        other_token, _ = self.create_new_user()
        AccessRule.objects.create(
            resource=Resource.objects.get(kind=ResourceKind.MODEL, name="text-embedding-ada-002"),
            effect=AccessEffect.DENY,
            token=Token.objects.get(pk=1),
        )
        self.assertEqual(self.post_embedding("embed").status_code, 404)
        self.assertEqual(
            self.post_embedding(
                "embed", self.client_class(), _build_chat_headers(other_token)
            ).status_code,
            200,
        )
        self.assertEqual(self.post_embedding("embed").status_code, 404)

    def test_unregistered_sdk_model_names_are_rejected_before_routing(self):
        with patch(
            "litellm.Router.aembedding",
            new_callable=AsyncMock,
            side_effect=AssertionError("Unregistered model reached the router"),
        ) as upstream:
            response = self.post_embedding("internal-deployment-id")
            self.assertEqual(response.status_code, 400)
            self.assertIn("deployment ID", response.json()["error"]["message"])
            upstream.assert_not_awaited()

    @model_rpm_limits({"text-embedding-ada-002": 2})
    def test_budget_resets_at_the_next_utc_minute(self):
        for _ in range(2):
            self.assertEqual(self.post_embedding("embed").status_code, 200)
        self.clock.return_value += timedelta(seconds=14)
        response = self.post_embedding("embed")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response["Retry-After"], "1")
        self.clock.return_value += timedelta(seconds=1)
        self.assertEqual(self.post_embedding("embed").status_code, 200)

    @model_rpm_limits({})
    def test_unconfigured_models_do_not_touch_the_admission_cache(self):
        with patch("django.core.cache.cache.incr", side_effect=ConnectionError("unavailable")):
            self.assertEqual(self.post_embedding("embed").status_code, 200)

    def test_cache_failure_stops_the_request_before_upstream(self):
        with (
            patch("django.core.cache.cache.incr", side_effect=ConnectionError("unavailable")),
            patch("litellm.Router.aembedding", new_callable=AsyncMock) as upstream,
        ):
            response = self.post_embedding("embed")
            self.assertEqual(response.status_code, 500)
            upstream.assert_not_awaited()

    @model_rpm_limits({"gpt-4.1-nano": 2, "dall-e-2": 2})
    def test_direct_openai_endpoints_share_public_budgets_with_legacy_deployment_ids(self):
        config = deepcopy(get_router_config())
        for model in config["model_list"]:
            model["model_info"]["id"] = f"private-{model['model_name']}"
            # The model's id is its stable resource ID, so its access record moves along.
            Resource.objects.filter(kind=ResourceKind.MODEL, config_id=model["model_name"]).update(
                config_id=f"private-{model['model_name']}"
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "router.json"
            path.write_text(json.dumps(config))
            with override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=path):
                for loader in (get_router, get_router_config):
                    loader.cache_clear()
                    self.addCleanup(loader.cache_clear)
                for endpoint, payload in [
                    ("v1_responses", {"model": "main", "input": "Hello"}),
                    ("image_generation", {"model": "dall-e-2", "prompt": "A landscape"}),
                ]:
                    with self.subTest(endpoint=endpoint):
                        url = reverse(f"gateway:{endpoint}")
                        public = "gpt-4.1-nano" if endpoint == "v1_responses" else "dall-e-2"
                        for expected in [200, 200, 429]:
                            response = self.client.post(
                                url,
                                data=json.dumps({**payload, "model": f"private-{public}"}),
                                headers=self.headers,
                                content_type="application/json",
                            )
                            self.assertEqual(response.status_code, expected)

    async def test_speech_and_streaming_chat_have_independent_model_budgets(self):
        self.enterContext(model_rpm_limits({"gpt-4o-mini-tts": 1, "gpt-4.1-nano": 1}))
        for endpoint, payload in [
            ("speech", {"model": "voice", "input": "Hello", "voice": "alloy"}),
            (
                "chat_completions",
                {
                    "model": "main",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
            ),
        ]:
            with self.subTest(endpoint=endpoint):
                url = reverse(f"gateway:{endpoint}")
                response = await self.async_client.post(
                    url,
                    data=json.dumps(payload),
                    headers=self.headers,
                    content_type="application/json",
                )
                self.assertEqual(response.status_code, 200)
                content = b"".join([chunk async for chunk in response.streaming_content])
                self.assertGreater(len(content), 0)
                response = await self.async_client.post(
                    url,
                    data=json.dumps(payload),
                    headers=self.headers,
                    content_type="application/json",
                )
                self.assertEqual(response.status_code, 429)
