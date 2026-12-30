import os
import subprocess
import sys

from django.test import SimpleTestCase

TTL = "AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS"
OLD_TTL = "AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_TTL_SECONDS"


class QueueSettingsTests(SimpleTestCase):
    def read_setting(self, name: str, **env: str) -> str:
        """The setting's value in a fresh process with only `env` set of the variables here."""
        environ = {**os.environ, "DJANGO_SETTINGS_MODULE": "aqueduct.settings"}
        # Set but empty: left out, settings would read them from a local `.env` file.
        environ |= {TTL: "", OLD_TTL: "", "REDIS_QUEUE_URL": ""} | env
        code = f"from django.conf import settings; print(settings.{name})"
        result = subprocess.run(
            [sys.executable, "-c", code], env=environ, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    def test_lease_ttl_falls_back_to_the_old_setting(self):
        for env, expected in (
            ({}, "600"),
            ({OLD_TTL: "120"}, "120"),
            ({TTL: "60"}, "60"),
            ({TTL: "60", OLD_TTL: "120"}, "60"),
        ):
            with self.subTest(env=env):
                self.assertEqual(self.read_setting(TTL, **env), expected)

    def test_queue_db_is_apart_from_the_cache_db_unless_set(self):
        for env, expected in (
            ({"REDIS_URL": "redis://valkey:6379/0"}, "redis://valkey:6379/1"),
            ({"REDIS_URL": "redis://:pw@valkey:6379"}, "redis://:pw@valkey:6379/1"),
            ({"REDIS_URL": "rediss://valkey:6379/1"}, "rediss://valkey:6379/2"),
            (
                {"REDIS_URL": "redis://valkey:6379/0", "REDIS_QUEUE_URL": "redis://queue:6379/5"},
                "redis://queue:6379/5",
            ),
        ):
            with self.subTest(env=env):
                self.assertEqual(self.read_setting("REDIS_QUEUE_URL", **env), expected)
