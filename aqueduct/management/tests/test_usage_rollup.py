import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.checks import Error
from django.core.management import call_command
from django.core.management.base import SystemCheckError
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from aqueduct.celery import delete_old_requests, roll_up_daily_usage
from management import usage_rollup
from management.checks import check_request_retention
from management.models import DailyUsage, Request, RolledUpDay, TokenKind
from management.tests.helpers import RoleWorld
from management.usage_rollup import delete_old_daily_usage, roll_up_usage

User = get_user_model()

DAY = date(2026, 12, 14)
NOW = datetime(2026, 12, 15, 3, 0, tzinfo=UTC)
"""A run on the morning after DAY, past the grace period."""


def at(day: date, hour: int = 12, minute: int = 0, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=UTC)


def make_request(token, timestamp: datetime, model: str = "gpt-4.1-nano", **fields) -> Request:
    fields.setdefault("status_code", 200)
    return Request.objects.create(token=token, model=model, timestamp=timestamp, **fields)


class RollupFiguresTests(RoleWorld):
    def test_counts_requests_per_status_class(self):
        for status in (200, 302, 429, 400, 404, 500, 503, None):
            make_request(self.solo_key, at(DAY), status_code=status)

        roll_up_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(
            (row.requests, row.ok, row.rate_limited, row.client_error, row.server_error),
            (8, 2, 1, 2, 2),
        )

    def test_sums_tokens_and_response_times(self):
        big = 2**31 - 1  # the sums of a day must not overflow a 32-bit column
        make_request(
            self.solo_key,
            at(DAY, 9),
            input_tokens=big,
            cached_input_tokens=40,
            output_tokens=big,
            reasoning_tokens=7,
            response_time_ms=big,
        )
        make_request(
            self.solo_key,
            at(DAY, 10),
            input_tokens=100,
            cached_input_tokens=10,
            output_tokens=20,
            reasoning_tokens=3,
            response_time_ms=500,
        )
        make_request(self.solo_key, at(DAY, 11), status_code=None, input_tokens=5)

        roll_up_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(row.input_tokens, big + 105)
        self.assertEqual(row.cached_input_tokens, 50)
        self.assertEqual(row.output_tokens, big + 20)
        self.assertEqual(row.reasoning_tokens, 10)
        self.assertEqual(row.response_time_ms_sum, big + 500)
        self.assertEqual(row.response_time_ms_count, 2)

    def test_last_request_at_is_the_latest_timestamp(self):
        make_request(self.solo_key, at(DAY, 9))
        make_request(self.solo_key, at(DAY, 17, 30))
        make_request(self.solo_key, at(DAY, 11))

        roll_up_usage(NOW)

        self.assertEqual(DailyUsage.objects.get().last_request_at, at(DAY, 17, 30))

    @override_settings(TIME_ZONE="Europe/Vienna")
    def test_days_are_cut_at_utc_midnight(self):
        before = DAY - timedelta(days=1)
        make_request(self.solo_key, at(before, 23, 59, 59), input_tokens=1)
        make_request(self.solo_key, at(DAY, 0, 0, 0), input_tokens=2)
        make_request(self.solo_key, at(DAY, 23, 59, 59), input_tokens=4)
        make_request(self.solo_key, at(DAY + timedelta(days=1), 0, 0, 0), input_tokens=8)

        roll_up_usage(NOW)

        self.assertEqual(
            dict(DailyUsage.objects.values_list("day", "input_tokens")), {before: 1, DAY: 6}
        )

    def test_one_row_per_token_and_model(self):
        make_request(self.solo_key, at(DAY, 9), model="a")
        make_request(self.solo_key, at(DAY, 10), model="a")
        make_request(self.solo_key, at(DAY, 11), model="b")
        make_request(self.pipeline_key, at(DAY, 12), model="a")

        roll_up_usage(NOW)

        self.assertEqual(
            sorted(DailyUsage.objects.values_list("token__name", "model", "requests")),
            [("pipeline", "a", 1), ("solo-laptop", "a", 2), ("solo-laptop", "b", 1)],
        )


class RollupOwnershipTests(RoleWorld):
    def test_personal_key_belongs_to_its_user_and_their_org(self):
        make_request(self.solo_key, at(DAY))

        roll_up_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(
            (row.token, row.user, row.team, row.org), (self.solo_key, self.solo, None, self.org)
        )
        self.assertEqual(row.token_name, "solo-laptop")
        self.assertEqual(row.token_kind, TokenKind.PERSONAL)
        self.assertEqual(row.user_email, "solo@example.com")
        self.assertEqual(row.team_name, "")
        self.assertEqual(row.org_name, "lab-org")

    def test_service_account_key_belongs_to_its_team_and_the_team_org(self):
        # The creator's profile org differs from the team's org: the team's org wins.
        self.team_admin.profile.org = self.other_org
        self.team_admin.profile.save()
        make_request(self.pipeline_key, at(DAY))

        roll_up_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(
            (row.token, row.user, row.team, row.org),
            (self.pipeline_key, self.team_admin, self.team, self.org),
        )
        self.assertEqual(row.token_name, "pipeline")
        self.assertEqual(row.token_kind, TokenKind.SERVICE_ACCOUNT)
        self.assertEqual(row.user_email, "team-admin@example.com")
        self.assertEqual(row.team_name, "NLP Lab")
        self.assertEqual(row.org_name, "lab-org")

    def test_rows_outlive_their_token_user_team_and_org(self):
        make_request(self.solo_key, at(DAY))
        make_request(self.pipeline_key, at(DAY))
        roll_up_usage(NOW)

        self.team.delete()  # takes the service account and its key along
        self.solo.delete()  # takes the personal key along
        User.objects.filter(profile__org=self.org).delete()
        self.org.delete()

        self.assertEqual(
            sorted(
                DailyUsage.objects.values_list(
                    "token",
                    "user",
                    "team",
                    "org",
                    "token_name",
                    "token_kind",
                    "user_email",
                    "team_name",
                    "org_name",
                )
            ),
            [
                (
                    None,
                    None,
                    None,
                    None,
                    "pipeline",
                    "service_account",
                    "team-admin@example.com",
                    "NLP Lab",
                    "lab-org",
                ),
                (
                    None,
                    None,
                    None,
                    None,
                    "solo-laptop",
                    "personal",
                    "solo@example.com",
                    "",
                    "lab-org",
                ),
            ],
        )


class RollupScheduleTests(RoleWorld):
    def test_second_run_changes_nothing(self):
        make_request(self.solo_key, at(DAY), input_tokens=3)
        self.assertEqual(roll_up_usage(NOW), [DAY])
        before = list(DailyUsage.objects.values())

        self.assertEqual(roll_up_usage(NOW), [])

        self.assertEqual(list(DailyUsage.objects.values()), before)
        self.assertEqual(RolledUpDay.objects.count(), 1)

    def test_done_day_is_not_recomputed_when_raw_rows_change(self):
        request = make_request(self.solo_key, at(DAY), input_tokens=3)
        roll_up_usage(NOW)
        request.input_tokens = 300
        request.save()
        make_request(self.solo_key, at(DAY, 13))

        roll_up_usage(NOW + timedelta(days=1))

        row = DailyUsage.objects.get(day=DAY)
        self.assertEqual((row.requests, row.input_tokens), (1, 3))

    def test_catches_up_on_every_unmarked_day_including_empty_ones(self):
        first = DAY - timedelta(days=4)
        RolledUpDay.objects.create(day=DAY - timedelta(days=3))
        for offset in (4, 2, 0):
            make_request(self.solo_key, at(DAY - timedelta(days=offset)))

        done = roll_up_usage(NOW)

        self.assertEqual(done, [first, DAY - timedelta(days=2), DAY - timedelta(days=1), DAY])
        self.assertEqual(
            sorted(RolledUpDay.objects.values_list("day", flat=True)),
            [first + timedelta(days=n) for n in range(5)],
        )
        self.assertEqual(
            sorted(DailyUsage.objects.values_list("day", flat=True)),
            [first, DAY - timedelta(days=2), DAY],
        )

    def test_first_run_backfills_from_the_earliest_raw_request(self):
        first = DAY - timedelta(days=9)
        make_request(self.solo_key, at(first, 5))
        make_request(self.solo_key, at(DAY, 5))

        done = roll_up_usage(NOW)

        self.assertEqual(done, [first + timedelta(days=n) for n in range(10)])
        self.assertFalse(RolledUpDay.objects.filter(day__lt=first).exists())

    def test_nothing_to_do_without_requests(self):
        self.assertEqual(roll_up_usage(NOW), [])
        self.assertFalse(RolledUpDay.objects.exists())

    def test_a_day_is_finished_two_hours_after_it_ends(self):
        make_request(self.solo_key, at(DAY, 23, 59))
        make_request(self.solo_key, at(DAY + timedelta(days=1), 0, 30))  # today

        self.assertEqual(roll_up_usage(at(DAY + timedelta(days=1), 1, 59, 59)), [])
        self.assertFalse(RolledUpDay.objects.exists())

        self.assertEqual(roll_up_usage(at(DAY + timedelta(days=1), 2)), [DAY])
        self.assertEqual(DailyUsage.objects.get().requests, 1)

    def test_a_failing_day_does_not_block_the_others(self):
        broken = DAY - timedelta(days=1)
        for offset in (2, 1, 0):
            make_request(self.solo_key, at(DAY - timedelta(days=offset)))
        real = usage_rollup.roll_up_day

        def roll_up_day(day: date) -> int:
            if day == broken:
                raise RuntimeError("boom")
            return real(day)

        with (
            mock.patch.object(usage_rollup, "roll_up_day", side_effect=roll_up_day),
            self.assertLogs("aqueduct", "ERROR") as logs,
        ):
            done = roll_up_usage(NOW)

        self.assertEqual(done, [DAY - timedelta(days=2), DAY])
        self.assertIn(str(broken), logs.output[0])
        self.assertFalse(RolledUpDay.objects.filter(day=broken).exists())

        self.assertEqual(roll_up_usage(NOW), [broken])

    def test_a_failure_leaves_no_rows_of_the_day(self):
        make_request(self.solo_key, at(DAY))

        with (
            mock.patch.object(RolledUpDay.objects, "create", side_effect=RuntimeError("boom")),
            self.assertLogs("aqueduct", "ERROR"),
        ):
            self.assertEqual(roll_up_usage(NOW), [])

        self.assertFalse(DailyUsage.objects.exists())
        self.assertFalse(RolledUpDay.objects.exists())

    def test_retry_replaces_stale_rows_of_an_unmarked_day(self):
        # Rows without a marker, say from an interrupted run, are replaced, not added to.
        make_request(self.solo_key, at(DAY))
        DailyUsage.objects.create(
            day=DAY, model="gpt-4.1-nano", token=self.solo_key, requests=5, last_request_at=NOW
        )

        roll_up_usage(NOW)

        self.assertEqual(DailyUsage.objects.get().requests, 1)


class DeleteOldRequestsTests(RoleWorld):
    def setUp(self):
        self.now = timezone.now()

    def day_of(self, moment: datetime) -> date:
        return moment.astimezone(UTC).date()

    @override_settings(REQUEST_RETENTION_DAYS=7)
    def test_deletes_only_old_requests_of_rolled_up_days(self):
        done_old = make_request(self.solo_key, self.now - timedelta(days=10))
        pending_old = make_request(self.solo_key, self.now - timedelta(days=12))
        done_recent = make_request(self.solo_key, self.now - timedelta(days=1))
        for request in (done_old, done_recent):
            RolledUpDay.objects.create(day=self.day_of(request.timestamp))

        with self.assertLogs("aqueduct", "INFO") as logs:
            delete_old_requests()

        self.assertEqual(
            set(Request.objects.values_list("id", flat=True)), {pending_old.id, done_recent.id}
        )
        output = "\n".join(logs.output)
        self.assertIn("Deleted 1 requests", output)
        self.assertIn("1 requests of days not yet rolled up", output)

    @override_settings(REQUEST_RETENTION_DAYS=7)
    def test_respects_the_cutoff_within_a_rolled_up_day(self):
        cutoff = self.now - timedelta(days=7)
        older = make_request(self.solo_key, cutoff - timedelta(seconds=30))
        newer = make_request(self.solo_key, cutoff + timedelta(seconds=30))
        for request in (older, newer):
            RolledUpDay.objects.get_or_create(day=self.day_of(request.timestamp))

        with self.assertLogs("aqueduct", "INFO") as logs:
            delete_old_requests()

        self.assertEqual(list(Request.objects.values_list("id", flat=True)), [newer.id])
        self.assertNotIn("not yet rolled up", "\n".join(logs.output))


class AggregateRetentionTests(RoleWorld):
    def make_rows(self) -> None:
        for offset in (40, 31, 30, 1):
            day = NOW.date() - timedelta(days=offset)
            DailyUsage.objects.create(day=day, token=self.solo_key, last_request_at=at(day))
            RolledUpDay.objects.create(day=day)

    @override_settings(USAGE_AGGREGATE_RETENTION_DAYS=None)
    def test_keeps_rows_forever_by_default(self):
        self.make_rows()

        self.assertEqual(delete_old_daily_usage(NOW), 0)

        self.assertEqual(DailyUsage.objects.count(), 4)

    @override_settings(USAGE_AGGREGATE_RETENTION_DAYS=30)
    def test_deletes_rows_older_than_the_retention_but_keeps_the_markers(self):
        self.make_rows()

        self.assertEqual(delete_old_daily_usage(NOW), 2)

        self.assertEqual(
            sorted(DailyUsage.objects.values_list("day", flat=True)),
            [NOW.date() - timedelta(days=30), NOW.date() - timedelta(days=1)],
        )
        self.assertEqual(RolledUpDay.objects.count(), 4)

    @override_settings(USAGE_AGGREGATE_RETENTION_DAYS=30)
    def test_task_rolls_up_and_applies_the_retention(self):
        today = timezone.now().date()
        DailyUsage.objects.create(
            day=today - timedelta(days=40), token=self.solo_key, last_request_at=timezone.now()
        )
        make_request(self.solo_key, timezone.now() - timedelta(days=3))

        roll_up_daily_usage()

        self.assertEqual(
            list(DailyUsage.objects.values_list("day", flat=True)), [today - timedelta(days=3)]
        )


class RequestRetentionCheckTests(SimpleTestCase):
    def test_fails_below_three_days(self):
        for days, failing in ((2, True), (2.9, True), (3, False), (7, False)):
            with self.subTest(days=days), override_settings(REQUEST_RETENTION_DAYS=days):
                errors = check_request_retention(None)
                self.assertEqual(bool(errors), failing)
                if failing:
                    self.assertIsInstance(errors[0], Error)
                    self.assertIn("REQUEST_RETENTION_DAYS", errors[0].msg)
                    self.assertIn("rollup", errors[0].hint)

    def test_is_registered(self):
        with override_settings(REQUEST_RETENTION_DAYS=2), self.assertRaises(SystemCheckError):
            call_command("check")


class RollupSettingsTests(SimpleTestCase):
    script = (
        "import sys, json; sys.path.insert(0, sys.argv[1]); from django.conf import settings; "
        "entry = settings.CELERY_BEAT_SCHEDULE['roll-up-daily-usage']; s = entry['schedule']; "
        "print(json.dumps([entry['task'], s._orig_minute, s._orig_hour, "
        "settings.USAGE_AGGREGATE_RETENTION_DAYS]))"
    )

    def test_beat_schedule_and_retention_come_from_the_environment(self):
        chart_settings = Path(__file__).resolve().parents[3] / "charts" / "aqueduct" / "files"
        cases = (
            ({}, ["aqueduct.celery.roll_up_daily_usage", "0", "2", None]),
            (
                {"USAGE_ROLLUP_SCHEDULE": "30 1 * * *", "USAGE_AGGREGATE_RETENTION_DAYS": "400"},
                ["aqueduct.celery.roll_up_daily_usage", "30", "1", 400],
            ),
        )
        for settings_module, extra_path in (
            ("aqueduct.settings", ""),
            ("settings", str(chart_settings)),
        ):
            for overrides, expected in cases:
                with self.subTest(settings=settings_module, overrides=overrides):
                    env = os.environ.copy()
                    env.pop("USAGE_ROLLUP_SCHEDULE", None)
                    env.pop("USAGE_AGGREGATE_RETENTION_DAYS", None)
                    env.update(DJANGO_SETTINGS_MODULE=settings_module, **overrides)
                    result = subprocess.run(
                        [sys.executable, "-c", self.script, extra_path],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertEqual(json.loads(result.stdout.splitlines()[-1]), expected)


@override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)
class RollupAdminTests(RoleWorld):
    def test_superusers_can_view_but_not_edit_the_rollup(self):
        make_request(self.solo_key, at(DAY))
        roll_up_usage(NOW)
        self.client.force_login(User.objects.create_superuser("root", "root@example.com"))
        for name, obj in (
            ("dailyusage", DailyUsage.objects.get()),
            ("rolledupday", RolledUpDay.objects.get()),
        ):
            with self.subTest(model=name):
                change_url = reverse(f"admin:management_{name}_change", args=[obj.pk])
                listing = self.client.get(reverse(f"admin:management_{name}_changelist"))
                self.assertContains(listing, change_url)
                self.assertNotContains(self.client.get(change_url), 'name="_save"')
                add = self.client.get(reverse(f"admin:management_{name}_add"))
                self.assertEqual(add.status_code, 403)
