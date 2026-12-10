import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import yaml
from django.core.cache import caches
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from litellm import Router

from gateway.config import _validate_router_config
from gateway.rate_limiting import reserve_with_usage
from gateway.tests.utils.base import ROUTER_CONFIG_PATH, GatewayIntegrationTestCase
from management.models import LimitSet
from mock_api.mock_configs import MockConfig


class VllmPriorityTest(GatewayIntegrationTestCase):
    def setUp(self):
        super().setUp()
        self.set_priority_window("hour")

    def set_priority_window(self, window):
        config = yaml.safe_load(ROUTER_CONFIG_PATH.read_text())
        info = next(m["model_info"] for m in config["model_list"] if m["model_name"] == self.model)
        info["vllm_priority_window"] = window
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "router.yaml"
        path.write_text(yaml.safe_dump(config))
        self.enterContext(override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=path))

    def test_chat_and_completions_send_header(self):
        for index, (path, payload) in enumerate(
            [
                (
                    "/chat/completions",
                    {
                        "model": self.model,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "priority": -100,
                    },
                ),
                ("/completions", {"model": self.model, "prompt": "Hi"}),
            ],
            start=1,
        ):
            response = self.client.post(
                path,
                data=json.dumps(payload),
                headers=self.headers,
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 200, response.content)
            self.assertEqual(self.mock_server.get_last_priority("chat/completions"), str(index))

    def test_responses_send_header(self):
        response = self.client.post(
            reverse("gateway:v1_responses"),
            data=json.dumps({"model": self.model, "input": "Hi", "priority": -100}),
            headers=self.headers,
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(self.mock_server.get_last_priority("responses"), "1")

    def test_minute_priority_sends_header(self):
        self.set_priority_window("minute")
        response = self.client.post(
            "/chat/completions",
            data=json.dumps({"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}),
            headers=self.headers,
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(self.mock_server.get_last_priority("chat/completions"), "1")

    def test_daily_priority_spans_hours(self):
        self.set_priority_window("day")
        now = datetime(2026, 1, 1, 11, 59, tzinfo=UTC)
        with patch("gateway.rate_limiting.timezone.now", return_value=now) as clock:
            for expected in ("1", "2"):
                response = self.client.post(
                    "/chat/completions",
                    data=json.dumps({"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}),
                    headers=self.headers,
                    content_type="application/json",
                )
                self.assertEqual(response.status_code, 200, response.content)
                self.assertEqual(self.mock_server.get_last_priority("chat/completions"), expected)
                clock.return_value = now + timedelta(minutes=1)

    async def test_streaming_chat_sends_header(self):
        response = await self.async_client.post(
            "/chat/completions",
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                }
            ),
            headers=self.headers,
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        async for _ in response.streaming_content:
            pass
        self.assertEqual(self.mock_server.get_last_priority("chat/completions"), "1")

    @override_settings(AQUEDUCT_RATE_LIMIT_ENABLED=False)
    def test_no_limit_enforcement_still_tracks(self):
        for expected in ("1", "2"):
            response = self.client.post(
                "/chat/completions",
                data=json.dumps(
                    {"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}
                ),
                headers=self.headers,
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 200, response.content)
            self.assertEqual(self.mock_server.get_last_priority("chat/completions"), expected)

    def test_weighted_reservation(self):
        with patch("gateway.rate_limiting.get_model_request_limit_multiplier", return_value=2.0):
            self.assertEqual(reserve_with_usage(LimitSet(), 99999, self.model)[2], 0.5)
            self.assertEqual(reserve_with_usage(LimitSet(), 99999, self.model)[2], 1.0)

    def test_disabled_model_sends_no_header(self):
        for model, expected in [("LiquidAI/d1-3B", None), (self.model, "2")]:
            response = self.client.post(
                "/chat/completions",
                data=json.dumps({"model": model, "messages": [{"role": "user", "content": "Hi"}]}),
                headers=self.headers,
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 200, response.content)
            self.assertEqual(self.mock_server.get_last_priority("chat/completions"), expected)

    def test_upstream_error_keeps_priority(self):
        with self.mock_server.patch_external_api(
            "chat/completions", MockConfig(status_code=500, response_data={"error": "unavailable"})
        ):
            response = self.client.post(
                "/chat/completions",
                data=json.dumps(
                    {"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}
                ),
                headers=self.headers,
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 500)
            self.assertEqual(self.mock_server.get_last_priority("chat/completions"), "1")

    def test_configured_fallback_receives_priority(self):
        fallback = "fallback-model"
        router = Router(
            model_list=[
                {
                    "model_name": self.model,
                    "litellm_params": {
                        "model": "openai/primary",
                        "api_base": "http://127.0.0.1:9/v1",
                        "api_key": "unused",
                    },
                },
                {
                    "model_name": fallback,
                    "litellm_params": {
                        "model": "openai/fallback",
                        "api_base": f"{self.mock_server.base_url}/v1",
                        "api_key": "unused",
                    },
                },
            ],
            fallbacks=[{self.model: [fallback]}],
            num_retries=0,
        )
        with patch("gateway.views.chat_completions.get_router", return_value=router):
            response = self.client.post(
                "/chat/completions",
                data=json.dumps(
                    {"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}
                ),
                headers=self.headers,
                content_type="application/json",
            )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(self.mock_server.get_last_request("chat/completions")["model"], "fallback")
        self.assertEqual(self.mock_server.get_last_priority("chat/completions"), "1")

    @override_settings(AQUEDUCT_RATE_LIMIT_ENABLED=False)
    def test_priority_only_cache_failure_fails_open(self):
        with patch(
            "gateway.decorators.limits.reserve_with_usage", side_effect=RuntimeError("cache")
        ):
            response = self.client.post(
                "/chat/completions",
                data=json.dumps(
                    {"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}
                ),
                headers=self.headers,
                content_type="application/json",
            )
            self.assertEqual(response.status_code, 200, response.content)
            self.assertEqual(self.mock_server.get_last_priority("chat/completions"), str(2**31 - 1))


class VllmPriorityConfigTest(SimpleTestCase):
    def test_invalid_and_conflicting_flags_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "must be minute, hour, or day"):
            _validate_router_config(
                {
                    "model_list": [
                        {"model_name": "m", "model_info": {"vllm_priority_window": "true"}}
                    ]
                }
            )
        with self.assertRaisesRegex(RuntimeError, "Conflicting"):
            _validate_router_config(
                {
                    "model_list": [
                        {"model_name": "m", "model_info": {"vllm_priority_window": "hour"}},
                        {"model_name": "m"},
                    ]
                }
            )

    def test_hour_rollover(self):
        now = datetime(2026, 1, 1, 11, 59, tzinfo=UTC)
        with patch("gateway.rate_limiting.timezone.now", return_value=now) as clock:
            self.assertEqual(reserve_with_usage(LimitSet(), 918, None)[2], 1)
            clock.return_value = now + timedelta(minutes=1)
            self.assertEqual(reserve_with_usage(LimitSet(), 918, None)[2], 1)

    def test_day_rollover(self):
        now = datetime(2026, 1, 1, 23, 59, tzinfo=UTC)
        with patch("gateway.rate_limiting.timezone.now", return_value=now) as clock:
            self.assertEqual(reserve_with_usage(LimitSet(), 919, None, window="day")[2], 1)
            clock.return_value = now + timedelta(minutes=1)
            self.assertEqual(reserve_with_usage(LimitSet(), 919, None, window="day")[2], 1)

    def test_minute_rollover(self):
        now = datetime(2026, 1, 1, 11, 59, 59, tzinfo=UTC)
        with patch("gateway.rate_limiting.timezone.now", return_value=now) as clock:
            self.assertEqual(reserve_with_usage(LimitSet(), 920, None, window="minute")[2], 1)
            clock.return_value = now + timedelta(seconds=1)
            self.assertEqual(reserve_with_usage(LimitSet(), 920, None, window="minute")[2], 1)

    def test_concurrent_reservation_fails_open_without_losing_lock_owner_usage(self):
        entered = Event()
        release = Event()
        backend = type(caches["default"])
        original = backend.get_many

        def slow_get_many(instance, keys, *args, **kwargs):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("reservation was not released")
            return original(instance, keys, *args, **kwargs)

        with patch.object(backend, "get_many", autospec=True, side_effect=slow_get_many):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(reserve_with_usage, LimitSet(), 101, None)
                self.assertTrue(entered.wait(timeout=5))
                second = executor.submit(reserve_with_usage, LimitSet(), 101, None)
                self.assertEqual(second.result(timeout=5), (True, [], None))
                release.set()
                self.assertEqual(first.result(timeout=5), (True, [], 1.0))
        self.assertEqual(reserve_with_usage(LimitSet(), 101, None), (True, [], 2.0))
