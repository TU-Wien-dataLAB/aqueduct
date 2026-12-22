from datetime import UTC, date, datetime, timedelta
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.checks import Error
from django.core.management import call_command
from django.core.management.base import SystemCheckError
from django.db.models import ProtectedError
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from aqueduct.celery import aggregate_daily_usage
from management import usage_aggregation
from management.checks import check_request_retention
from management.models import AggregatedDay, DailyUsage, Request, Resource, ResourceKind, Token
from management.tests.helpers import RoleWorld, approve_configured_resources
from management.usage_aggregation import aggregate_usage, delete_old_daily_usage

User = get_user_model()

DAY = date(2026, 12, 14)
NOW = datetime(2026, 12, 15, 3, 0, tzinfo=UTC)
"""A run on the morning after DAY, past the grace period."""


def at(day: date, hour: int = 12, minute: int = 0, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=UTC)


def make_request(token, timestamp: datetime, model: str = "gpt-4.1-nano", **fields) -> Request:
    fields.setdefault("status_code", 200)
    return Request.objects.create(token=token, model=model, timestamp=timestamp, **fields)


class AggregationOwnershipTests(RoleWorld):
    def test_personal_key_belongs_to_its_user_and_their_org(self):
        make_request(self.solo_key, at(DAY))

        aggregate_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(
            (row.token, row.user, row.team, row.org), (self.solo_key, self.solo, None, self.org)
        )
        self.assertEqual(row.token_name, "solo-laptop")
        self.assertEqual(row.token_kind, Token.Kind.USER)
        self.assertEqual(row.user_email, "solo@example.com")
        self.assertEqual(row.team_name, "")
        self.assertEqual(row.org_name, "lab-org")

    def test_service_account_key_belongs_to_its_team_and_the_team_org(self):
        # The creator's profile org differs from the team's org: the team's org wins.
        self.team_admin.profile.org = self.other_org
        self.team_admin.profile.save()
        make_request(self.pipeline_key, at(DAY))

        aggregate_usage(NOW)

        row = DailyUsage.objects.get()
        self.assertEqual(
            (row.token, row.user, row.team, row.org),
            (self.pipeline_key, self.team_admin, self.team, self.org),
        )
        self.assertEqual(row.token_name, "pipeline")
        self.assertEqual(row.token_kind, Token.Kind.WORKSPACE)
        self.assertEqual(row.user_email, "team-admin@example.com")
        self.assertEqual(row.team_name, "NLP Lab")
        self.assertEqual(row.org_name, "lab-org")

    def test_rows_point_to_the_record_of_their_model(self):
        approve_configured_resources()
        Resource.objects.create(
            kind=ResourceKind.MODEL, config_id="old-id", name="old-model", in_config=False
        )
        for model in ("gpt-4.1-nano", "old-model", "never-a-model", ""):
            make_request(self.solo_key, at(DAY), model=model)

        aggregate_usage(NOW)

        self.assertEqual(
            dict(DailyUsage.objects.values_list("model", "resource__config_id")),
            # In the router config; removed from it, with the record the sync keeps; no model.
            {
                "gpt-4.1-nano": "gpt-4.1-nano",
                "old-model": "old-id",
                "never-a-model": None,
                "": None,
            },
        )

    def test_of_two_models_of_one_name_the_configured_one_counts(self):
        approve_configured_resources()
        Resource.objects.create(
            kind=ResourceKind.MODEL, config_id="old-id", name="gpt-4.1-nano", in_config=False
        )
        make_request(self.solo_key, at(DAY))

        aggregate_usage(NOW)

        self.assertEqual(DailyUsage.objects.get().resource.config_id, "gpt-4.1-nano")

    def test_a_record_with_usage_cannot_be_deleted(self):
        approve_configured_resources()
        make_request(self.solo_key, at(DAY))
        aggregate_usage(NOW)

        with self.assertRaises(ProtectedError):
            Resource.objects.get(name="gpt-4.1-nano").delete()

    def test_rows_outlive_their_token_user_team_and_org(self):
        make_request(self.solo_key, at(DAY))
        make_request(self.pipeline_key, at(DAY))
        aggregate_usage(NOW)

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
                    "workspace",
                    "team-admin@example.com",
                    "NLP Lab",
                    "lab-org",
                ),
                (None, None, None, None, "solo-laptop", "user", "solo@example.com", "", "lab-org"),
            ],
        )


class AggregationScheduleTests(RoleWorld):
    def test_nothing_to_do_without_requests(self):
        self.assertEqual(aggregate_usage(NOW), [])
        self.assertFalse(AggregatedDay.objects.exists())

    def test_days_without_requests_left_are_marked_from_the_first_marked_day_on(self):
        # Nothing was sent for longer than the requests are kept, so no request is as old as
        # the days since the last run that found one.
        AggregatedDay.objects.create(day=DAY - timedelta(days=10))
        make_request(self.solo_key, at(DAY))

        done = aggregate_usage(NOW)

        self.assertEqual(done, [DAY - timedelta(days=offset) for offset in range(9, -1, -1)])
        self.assertEqual(DailyUsage.objects.count(), 1)

    def test_marks_the_days_since_the_first_marked_day_without_any_request(self):
        AggregatedDay.objects.create(day=DAY - timedelta(days=2))

        self.assertEqual(aggregate_usage(NOW), [DAY - timedelta(days=1), DAY])

    def test_a_failing_day_does_not_block_the_others(self):
        broken = DAY - timedelta(days=1)
        for offset in (2, 1, 0):
            make_request(self.solo_key, at(DAY - timedelta(days=offset)))
        real = usage_aggregation.aggregate_day

        def aggregate_day(day: date) -> int:
            if day == broken:
                raise RuntimeError("boom")
            return real(day)

        with (
            mock.patch.object(usage_aggregation, "aggregate_day", side_effect=aggregate_day),
            self.assertLogs("aqueduct", "ERROR") as logs,
        ):
            done = aggregate_usage(NOW)

        self.assertEqual(done, [DAY - timedelta(days=2), DAY])
        self.assertIn(str(broken), logs.output[0])
        self.assertFalse(AggregatedDay.objects.filter(day=broken).exists())

        self.assertEqual(aggregate_usage(NOW), [broken])

    def test_a_failure_leaves_no_rows_of_the_day(self):
        make_request(self.solo_key, at(DAY))

        with (
            mock.patch.object(AggregatedDay.objects, "create", side_effect=RuntimeError("boom")),
            self.assertLogs("aqueduct", "ERROR"),
        ):
            self.assertEqual(aggregate_usage(NOW), [])

        self.assertFalse(DailyUsage.objects.exists())
        self.assertFalse(AggregatedDay.objects.exists())

    def test_retry_replaces_stale_rows_of_an_unmarked_day(self):
        # Rows without a marker, say from an interrupted run, are replaced, not added to.
        make_request(self.solo_key, at(DAY))
        DailyUsage.objects.create(
            day=DAY, model="gpt-4.1-nano", token=self.solo_key, requests=5, last_request_at=NOW
        )

        aggregate_usage(NOW)

        self.assertEqual(DailyUsage.objects.get().requests, 1)


class AggregateRetentionTests(RoleWorld):
    def make_rows(self) -> None:
        for offset in (40, 31, 30, 1):
            day = NOW.date() - timedelta(days=offset)
            DailyUsage.objects.create(day=day, token=self.solo_key, last_request_at=at(day))
            AggregatedDay.objects.create(day=day)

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
        self.assertEqual(AggregatedDay.objects.count(), 4)

    @override_settings(USAGE_AGGREGATE_RETENTION_DAYS=30)
    def test_task_aggregates_and_applies_the_retention(self):
        today = timezone.now().date()
        DailyUsage.objects.create(
            day=today - timedelta(days=40), token=self.solo_key, last_request_at=timezone.now()
        )
        make_request(self.solo_key, timezone.now() - timedelta(days=3))

        aggregate_daily_usage()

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
                    self.assertIn("aggregation", errors[0].hint)

    def test_is_registered(self):
        with override_settings(REQUEST_RETENTION_DAYS=2), self.assertRaises(SystemCheckError):
            call_command("check")


@override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)
class AggregationAdminTests(RoleWorld):
    def test_superusers_can_view_but_not_edit_the_aggregation(self):
        make_request(self.solo_key, at(DAY))
        aggregate_usage(NOW)
        self.client.force_login(User.objects.create_superuser("root", "root@example.com"))
        for name, obj in (
            ("dailyusage", DailyUsage.objects.get()),
            ("aggregatedday", AggregatedDay.objects.get()),
        ):
            with self.subTest(model=name):
                change_url = reverse(f"admin:management_{name}_change", args=[obj.pk])
                listing = self.client.get(reverse(f"admin:management_{name}_changelist"))
                self.assertContains(listing, change_url)
                self.assertNotContains(self.client.get(change_url), 'name="_save"')
                add = self.client.get(reverse(f"admin:management_{name}_add"))
                self.assertEqual(add.status_code, 403)
