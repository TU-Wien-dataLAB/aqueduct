import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import yaml
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from gateway.config import _validate_router_config
from gateway.rate_limiting import reserve_with_usage
from gateway.tests.utils.base import ROUTER_CONFIG_PATH, GatewayIntegrationTestCase
from management.models import LimitSet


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
                    data=json.dumps(
                        {"model": self.model, "messages": [{"role": "user", "content": "Hi"}]}
                    ),
                    headers=self.headers,
                    content_type="application/json",
                )
                self.assertEqual(response.status_code, 200, response.content)
                self.assertEqual(self.mock_server.get_last_priority("chat/completions"), expected)
                clock.return_value = now + timedelta(minutes=1)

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

    def test_window_rollover(self):
        cases = (
            ("minute", datetime(2026, 1, 1, 11, 59, 59, tzinfo=UTC), timedelta(seconds=1)),
            ("hour", datetime(2026, 1, 1, 11, 59, tzinfo=UTC), timedelta(minutes=1)),
            ("day", datetime(2026, 1, 1, 23, 59, tzinfo=UTC), timedelta(minutes=1)),
        )
        for token_id, (window, now, step) in enumerate(cases, start=918):
            with (
                self.subTest(window=window),
                patch("gateway.rate_limiting.timezone.now", return_value=now) as clock,
            ):
                self.assertEqual(
                    reserve_with_usage(LimitSet(), token_id, None, window=window)[2], 1
                )
                clock.return_value = now + step
                self.assertEqual(
                    reserve_with_usage(LimitSet(), token_id, None, window=window)[2], 1
                )
