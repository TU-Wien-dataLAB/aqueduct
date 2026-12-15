"""The Usage page, its CSV export, the key pages and the org page read old days from the daily
usage aggregate, and show a key's last use from it once its raw rows are gone."""

import csv
import io
from datetime import UTC, date, datetime, timedelta
from unittest import mock

from django.db import connection
from django.test import override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse

from management.models import DailyUsage, Org, Request, RolledUpDay, ServiceAccount, TokenKind
from management.tests.helpers import RoleWorld, make_token, make_user
from management.usage_data import Period, Scope, usage_rows
from management.usage_rollup import day_start, roll_up_day, roll_up_usage

NOW = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
TODAY = NOW.date()


def ago(days: int) -> date:
    return TODAY - timedelta(days=days)


def at(day: date, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)


class AggregateWorld(RoleWorld):
    """RoleWorld at a fixed time, NOW, with helpers to build history."""

    now = NOW

    def setUp(self):
        super().setUp()
        patcher = mock.patch("django.utils.timezone.now", return_value=self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, key, when: datetime, model: str = "gpt-4.1-nano", **fields) -> Request:
        fields.setdefault("status_code", 200)
        return Request.objects.create(token=key, model=model, timestamp=when, **fields)

    def roll_up_and_forget(self, keep_days: int = 3) -> None:
        """Roll up every finished day, then delete the raw rows of the days before the last
        `keep_days`, as the retention does."""
        roll_up_usage(self.now)
        kept_since = day_start(self.now.date()) - timedelta(days=keep_days)
        Request.objects.filter(timestamp__lt=kept_since).delete()

    def page(self, user, **params):
        response = self.as_user(user).get(reverse("usage"), params)
        self.assertEqual(response.status_code, 200)
        return response

    def totals(self, user, **params) -> dict:
        return self.page(user, **params).context["totals"]


class AggregateReadTests(AggregateWorld):
    def test_a_30_day_view_reads_old_days_from_the_aggregate(self):
        self.request(self.solo_key, at(ago(20)), input_tokens=100, output_tokens=1)
        self.request(self.solo_key, at(ago(10)), input_tokens=200, status_code=500)
        self.request(self.solo_key, at(ago(1)), input_tokens=5)
        self.request(self.solo_key, at(TODAY, 9), input_tokens=7)
        self.roll_up_and_forget()
        self.assertEqual(Request.objects.count(), 2)

        context = self.page(self.solo, span="1m").context
        totals = context["totals"]
        self.assertEqual((totals["requests"], totals["input"], totals["output"]), (4, 312, 1))
        self.assertEqual((totals["ok"], totals["failed"], totals["server_error"]), (3, 1, 1))
        (row,) = context["per_model"]
        self.assertEqual((row["model"], row["requests"], row["input"]), ("gpt-4.1-nano", 4, 312))
        (top,) = context["top_items"]
        self.assertEqual((top["name"], top["requests"]), ("solo-laptop", 4))
        (bars,) = [b for name, *_, b in context["charts"]["metrics"] if name == "requests"]
        counted = {bar["heading"]: bar["text"] for bar in bars if bar["height"]}
        self.assertEqual(
            counted,
            {
                "25 Nov": "1 request",
                "5 Dec": "1 request",
                "14 Dec": "1 request",
                "15 Dec": "1 request",
            },
        )

    def test_the_last_three_days_read_raw_rows_even_when_rolled_up(self):
        for days in (1, 2, 3):
            self.request(self.solo_key, at(ago(days), 6))
        roll_up_usage(self.now)
        # Requests that reach the raw rows after the rollup show which source a day reads.
        for days in (1, 2, 3):
            self.request(self.solo_key, at(ago(days), 7))
        by_day = {
            day: self.totals(self.solo, start=f"{day}T00:00", end=f"{day + timedelta(1)}T00:00")
            for day in (ago(1), ago(2))
        }
        # One-day custom ranges chart hours and read raw rows.
        self.assertEqual([totals["requests"] for totals in by_day.values()], [2, 2])
        # In a day-bucket range the day before yesterday still reads raw, and the day
        # before reads the aggregate only: nothing is counted twice.
        self.assertEqual(self.totals(self.solo, span="1w")["requests"], 2 + 2 + 2 - 1)

    def test_an_unmarked_day_between_rolled_up_days_reads_raw(self):
        for days in (12, 11, 10):
            self.request(self.solo_key, at(ago(days)), input_tokens=days)
        roll_up_usage(self.now)
        # The rollup of the middle day failed: no rows, no mark.
        DailyUsage.objects.filter(day=ago(11)).delete()
        RolledUpDay.objects.filter(day=ago(11)).delete()
        Request.objects.exclude(timestamp__date=ago(11)).delete()

        totals = self.totals(self.solo, span="1m")
        self.assertEqual((totals["requests"], totals["input"]), (3, 33))

    def test_reads_each_source_in_one_grouped_pass(self):
        for days in (12, 11, 0):
            self.request(self.member_key, at(ago(days), 8))
            self.request(self.pipeline_key, at(ago(days), 8), user_id="alice")
        roll_up_usage(self.now)
        for params in (
            {"span": "1m"},
            {"span": "1m", "org": "all"},
            {"span": "1m", "token": self.pipeline_key.id},
            {"span": "this-year"},
        ):
            with self.subTest(**params), CaptureQueriesContext(connection) as queries:
                self.page(self.admin, **params)
            sql = [query["sql"] for query in queries]
            self.assertEqual(len([s for s in sql if 'SUM("management_request"."input' in s]), 1)
            self.assertEqual(len([s for s in sql if 'SUM("management_dailyusage"."input' in s]), 1)

    def test_hour_and_minute_ranges_never_read_the_aggregate(self):
        self.request(self.solo_key, at(ago(10)))
        roll_up_usage(self.now)
        with CaptureQueriesContext(connection) as queries:
            self.page(self.solo, start=f"{ago(10)}T00:00", end=f"{ago(9)}T00:00")
        self.assertFalse([q for q in queries if "management_dailyusage" in q["sql"]])
        self.assertFalse([q for q in queries if "management_rolledupday" in q["sql"]])

    def test_response_time_averages_over_both_sources(self):
        self.request(self.solo_key, at(ago(10)), response_time_ms=100)
        self.request(self.solo_key, at(ago(10)), response_time_ms=300)
        self.request(self.solo_key, at(ago(10)), response_time_ms=None, status_code=None)
        self.request(self.solo_key, at(TODAY, 8), response_time_ms=900)
        self.roll_up_and_forget()
        (row,) = self.page(self.solo, span="1m").context["per_model"]
        self.assertEqual((row["requests"], row["avg_ms"]), (4, 1300 / 3))

    def test_key_and_model_filters_apply_to_aggregate_days(self):
        self.request(self.member_key, at(ago(10)), input_tokens=1)
        self.request(self.pipeline_key, at(ago(10)), input_tokens=2)
        self.request(self.pipeline_key, at(ago(10)), model="whisper-1", input_tokens=4)
        # A model the router no longer has is on no part of the page.
        self.request(self.pipeline_key, at(ago(10)), model="not-on-this-gateway", input_tokens=8)
        self.roll_up_and_forget()
        for params, expected in (
            ({}, 7),
            ({"token": self.pipeline_key.id}, 6),
            ({"model": "whisper-1"}, 4),
            ({"token": self.member_key.id, "model": "whisper-1"}, 0),
        ):
            with self.subTest(**params):
                self.assertEqual(self.totals(self.member, span="1m", **params)["input"], expected)

    def test_the_key_menu_offers_keys_used_only_on_aggregate_days(self):
        self.request(self.member_key, at(TODAY, 8))
        self.request(self.pipeline_key, at(ago(10)))
        self.request(self.solo_key, at(ago(10)), model="not-on-this-gateway")
        self.roll_up_and_forget()
        for params, names in (
            ({"span": "1m"}, ["member-laptop", "pipeline"]),
            ({"span": "1w"}, ["member-laptop"]),
        ):
            with self.subTest(**params):
                keys = self.page(self.org_admin, **params).context["keys"]
                self.assertEqual([key.name for key in keys], names)


class AggregateScopeTests(AggregateWorld):
    def setUp(self):
        super().setUp()
        for tokens, key in enumerate(
            (self.solo_key, self.member_key, self.pipeline_key, self.foreign_key)
        ):
            self.request(key, at(ago(10)), input_tokens=10**tokens)
        self.roll_up_and_forget()
        # A row whose org is unknown: its key belonged to no org when it was rolled up.
        DailyUsage.objects.create(
            day=ago(9),
            model="gpt-4.1-nano",
            requests=1,
            ok=1,
            input_tokens=10_000,
            last_request_at=at(ago(9)),
            token_name="orphan",
            token_kind=TokenKind.PERSONAL,
        )

    def test_each_role_sees_its_rows_of_the_aggregate(self):
        for user, params, expected in (
            (self.solo, {}, 1),
            (self.member, {}, 10 + 100),
            (self.team_admin, {}, 100),
            (self.org_admin, {}, 1 + 10 + 100),
            (self.other_org_admin, {}, 1000),
            (self.foreigner, {}, 1000),
            (self.admin, {}, 111),
            (self.admin, {"org": self.other_org.id}, 1000),
            (self.admin, {"org": "all"}, 11111),
        ):
            with self.subTest(user=user.username, **params):
                self.assertEqual(self.totals(user, span="1m", **params)["input"], expected)

    def test_a_team_member_no_longer_sees_a_team_they_left(self):
        self.member.profile.teammembership_set.all().delete()
        self.assertEqual(self.totals(self.member, span="1m")["input"], 10)

    def test_a_service_account_key_counts_for_its_team_not_its_creator(self):
        """The aggregate scopes a service-account key by its team; that the creator's personal
        keys are theirs does not make it theirs."""
        self.team_admin.profile.teammembership_set.all().delete()
        self.assertEqual(self.totals(self.team_admin, span="1m")["input"], 0)


class UserIdLimitationTests(AggregateWorld):
    def test_requests_sent_with_the_viewers_email_count_on_raw_days_only(self):
        for when in (at(ago(10)), at(TODAY, 8)):
            self.request(self.member_key, when, user_id=self.solo.email, input_tokens=5)
        self.roll_up_and_forget()
        self.assertEqual(self.totals(self.solo, span="1m")["input"], 5)

    def test_a_picked_key_shows_aggregate_days_as_one_row(self):
        self.request(self.pipeline_key, at(ago(10)), user_id="alice", input_tokens=3)
        self.request(self.pipeline_key, at(ago(10)), user_id="bob", input_tokens=4)
        self.request(self.pipeline_key, at(TODAY, 8), user_id="alice", input_tokens=5)
        self.roll_up_and_forget()
        page = self.page(self.member, span="1m", token=self.pipeline_key.id)
        rows = page.context["top_items"]
        self.assertEqual(
            [(row.get("user_id"), bool(row.get("not_split")), row["input"]) for row in rows],
            [(None, True, 7), ("alice", False, 5)],
        )
        self.assertEqual(sum(row["requests"] for row in rows), page.context["totals"]["requests"])
        self.assertContains(page, "Older than 2 days, not split by user ID")


class SnappingTests(AggregateWorld):
    def test_day_bucket_spans_start_at_utc_midnight(self):
        self.request(self.solo_key, at(ago(7), 1), input_tokens=1)
        self.request(self.solo_key, at(ago(8), 23, 59), input_tokens=2)
        self.request(self.solo_key, at(ago(30), 0), input_tokens=4)
        self.request(self.solo_key, at(ago(31), 23, 59), input_tokens=8)
        self.assertEqual(self.totals(self.solo, span="1w")["input"], 1)
        self.assertEqual(self.totals(self.solo, span="1m")["input"], 1 + 2 + 4)
        # 24 hours stays a rolling span of hours.
        self.request(self.solo_key, at(ago(1), 9), input_tokens=16)
        self.request(self.solo_key, at(ago(1), 11), input_tokens=32)
        self.assertEqual(self.totals(self.solo, span="1d")["input"], 32)

    def test_a_custom_day_range_widens_to_whole_utc_days(self):
        self.request(self.solo_key, at(ago(5), 1), input_tokens=1)
        self.request(self.solo_key, at(ago(2), 20), input_tokens=2)
        self.request(self.solo_key, at(ago(6), 23), input_tokens=4)
        self.request(self.solo_key, at(ago(1), 0), input_tokens=8)
        page = self.page(self.solo, start=f"{ago(5)}T15:00", end=f"{ago(2)}T09:00")
        context = page.context
        self.assertEqual(context["totals"]["input"], 1 + 2)
        self.assertEqual(
            (context["range_start"], context["range_end"]), (at(ago(5), 0), at(ago(1), 0))
        )
        self.assertTrue(context["range_widened"])
        self.assertContains(page, "10 Dec 2026 to 13 Dec 2026, widened to whole UTC days")
        # The custom inputs keep what was typed.
        self.assertEqual(context["custom_start"], f"{ago(5)}T15:00")

    def test_a_custom_day_range_ending_today_ends_now(self):
        self.request(self.solo_key, at(TODAY, 9, 30), input_tokens=1)
        context = self.page(self.solo, start=f"{ago(5)}T00:00", end=f"{TODAY}T09:00").context
        self.assertEqual((context["range_end"], context["totals"]["input"]), (NOW, 1))

    def test_a_custom_range_on_whole_days_is_not_called_widened(self):
        page = self.page(self.solo, start=f"{ago(5)}T00:00", end=f"{ago(2)}T00:00")
        self.assertFalse(page.context["range_widened"])
        self.assertContains(page, "10 Dec 2026 to 12 Dec 2026")
        self.assertNotContains(page, "widened")

    def test_hour_bucket_custom_ranges_are_not_snapped(self):
        self.request(self.solo_key, at(ago(1), 14), input_tokens=1)
        self.request(self.solo_key, at(ago(1), 15, 30), input_tokens=2)
        self.request(self.solo_key, at(TODAY, 9, 30), input_tokens=4)
        page = self.page(self.solo, start=f"{ago(1)}T15:00", end=f"{TODAY}T09:00")
        context = page.context
        self.assertEqual(context["totals"]["input"], 2)
        self.assertEqual(
            (context["range_start"], context["range_end"]), (at(ago(1), 15), at(TODAY, 9))
        )
        self.assertFalse(context["range_widened"])
        self.assertEqual(context["charts"]["columns"], 18)


class CalendarPresetTests(AggregateWorld):
    def bounds(self, span: str) -> tuple[datetime, datetime]:
        context = self.page(self.solo, span=span).context
        self.assertEqual(context["selected_span"], span)
        return context["range_start"], context["range_end"]

    def test_month_and_year_presets(self):
        self.assertEqual(self.bounds("this-month"), (datetime(2026, 12, 1, tzinfo=UTC), NOW))
        self.assertEqual(
            self.bounds("last-month"),
            (datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)),
        )
        self.assertEqual(self.bounds("this-year"), (datetime(2026, 1, 1, tzinfo=UTC), NOW))
        self.assertEqual(
            self.bounds("last-year"),
            (datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
        )

    def test_presets_count_whole_months(self):
        for when, tokens in (
            (datetime(2026, 10, 31, 23, 59, tzinfo=UTC), 1),
            (datetime(2026, 11, 1, 0, 0, tzinfo=UTC), 2),
            (datetime(2026, 11, 30, 23, 59, tzinfo=UTC), 4),
            (datetime(2026, 12, 1, 0, 0, tzinfo=UTC), 8),
        ):
            self.request(self.solo_key, when, input_tokens=tokens)
        roll_up_usage(self.now)
        Request.objects.filter(timestamp__lt=datetime(2026, 11, 30, tzinfo=UTC)).delete()
        self.assertEqual(self.totals(self.solo, span="last-month")["input"], 2 + 4)
        self.assertEqual(self.totals(self.solo, span="this-month")["input"], 8)
        self.assertEqual(self.totals(self.solo, span="this-year")["input"], 15)
        page = self.page(self.solo, span="last-month")
        self.assertEqual(page.context["charts"]["columns"], 30)
        self.assertContains(page, "1 Nov 2026 to 30 Nov 2026")

    def test_year_ranges_chart_months(self):
        self.request(self.solo_key, datetime(2026, 3, 5, tzinfo=UTC), input_tokens=1)
        self.request(self.solo_key, datetime(2026, 3, 31, 23, tzinfo=UTC), input_tokens=1)
        self.request(self.solo_key, at(TODAY, 8), input_tokens=1)
        self.roll_up_and_forget()
        context = self.page(self.solo, span="this-year").context
        charts = context["charts"]
        self.assertEqual(charts["columns"], 12)
        (bars,) = [b for name, *_, b in charts["metrics"] if name == "requests"]
        self.assertEqual(
            [(bar["heading"], bar["text"]) for bar in bars if bar["height"]],
            [("Mar", "2 requests"), ("Dec", "1 request")],
        )
        self.assertEqual(charts["metrics"][0][1], "Tokens per month")
        self.assertEqual(self.page(self.solo, span="last-year").context["charts"]["columns"], 12)

    def test_presets_link_to_the_log_without_a_span(self):
        page = self.page(self.solo, span="last-month")
        self.assertNotIn("span", page.context["log_url"])
        self.assertContains(page, "?span=last-month")


class CalendarPresetsInJanuaryTests(AggregateWorld):
    now = datetime(2027, 1, 10, 10, 0, tzinfo=UTC)

    def test_last_month_and_last_year_reach_into_the_previous_year(self):
        page = self.page(self.solo, span="last-month")
        self.assertEqual(
            (page.context["range_start"], page.context["range_end"]),
            (datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)),
        )
        page = self.page(self.solo, span="last-year")
        self.assertEqual(
            (page.context["range_start"], page.context["range_end"]),
            (datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)),
        )
        page = self.page(self.solo, span="this-year")
        self.assertEqual(page.context["charts"]["columns"], 1)


class DeletedOwnerTests(AggregateWorld):
    def test_deleted_keys_keep_their_names_and_stay_apart(self):
        old = make_token(self.solo, "old-laptop")
        older = make_token(self.solo, "older-laptop")
        self.request(old, at(ago(10)), input_tokens=5)
        self.request(older, at(ago(10)), input_tokens=3)
        self.request(self.solo_key, at(ago(10)), input_tokens=1)
        self.roll_up_and_forget()
        old.delete()
        older.delete()
        page = self.page(self.org_admin, span="1m")
        rows = page.context["top_items"]
        self.assertEqual(
            [(row["name"], bool(row.get("deleted")), row.get("token_id")) for row in rows],
            [
                ("old-laptop", True, None),
                ("older-laptop", True, None),
                ("solo-laptop", False, self.solo_key.id),
            ],
        )
        self.assertEqual(rows[0]["user_email"], self.solo.email)
        self.assertContains(page, "Deleted key")

    def test_a_deleted_org_keeps_its_name_in_all_organizations(self):
        gone_org = Org.objects.create(name="gone-org")
        gone_user = make_user("gone", gone_org)
        self.request(make_token(gone_user, "gone-laptop"), at(ago(10)), input_tokens=5)
        self.request(self.solo_key, at(ago(10)), input_tokens=1)
        self.roll_up_and_forget()
        gone_user.delete()
        gone_org.delete()
        rows = self.page(self.admin, span="1m", org="all").context["top_items"]
        self.assertEqual(
            [(row["name"], bool(row.get("deleted")), row.get("org_id")) for row in rows],
            [("gone-org", True, None), ("lab-org", False, self.org.id)],
        )

    def test_a_service_account_key_counts_for_its_teams_org_in_both_sources(self):
        """A lab-org admin's key of other-org's team counts for other-org, raw or rolled up."""
        account = ServiceAccount.objects.create(name="robot", team=self.foreign_team)
        key = make_token(self.admin, "robot", service_account=account)
        self.request(key, at(ago(10)), input_tokens=1)
        self.request(key, at(TODAY, 8), input_tokens=2)
        self.roll_up_and_forget()
        rows = self.page(self.admin, span="1m", org="all").context["top_items"]
        self.assertEqual([(row["name"], row["input"]) for row in rows], [("other-org", 3)])


class RetentionWarningTests(AggregateWorld):
    def warning(self, **params):
        page = self.page(self.solo, **params)
        return page.context["retention_warning"], page

    @override_settings(REQUEST_RETENTION_DAYS=7, USAGE_AGGREGATE_RETENTION_DAYS=None)
    def test_day_bucket_ranges_warn_only_past_the_aggregate_retention(self):
        for params in ({"span": "1m"}, {"span": "last-year"}, {"span": "1d"}):
            with self.subTest(**params):
                self.assertIsNone(self.warning(**params)[0])

    @override_settings(REQUEST_RETENTION_DAYS=7, USAGE_AGGREGATE_RETENTION_DAYS=20)
    def test_warns_past_the_aggregate_retention(self):
        kind, page = self.warning(span="1m")
        self.assertEqual(kind, "usage")
        self.assertContains(page, "20 days")
        self.assertIsNone(self.warning(span="1w")[0])

    @override_settings(REQUEST_RETENTION_DAYS=7, USAGE_AGGREGATE_RETENTION_DAYS=None)
    def test_hour_bucket_ranges_warn_past_the_request_retention(self):
        kind, page = self.warning(start=f"{ago(10)}T00:00", end=f"{ago(9)}T00:00")
        self.assertEqual(kind, "requests")
        self.assertContains(page, "7 days")
        self.assertIsNone(self.warning(start=f"{ago(3)}T00:00", end=f"{ago(2)}T00:00")[0])


class UsageExportTests(AggregateWorld):
    def export(self, user, **params):
        response = self.as_user(user).get(reverse("usage_export"), params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/csv; charset=utf-8")
        return response, list(csv.DictReader(io.StringIO(response.content.decode())))

    def test_one_row_per_key_and_model_across_both_sources(self):
        self.request(self.pipeline_key, at(ago(10)), input_tokens=1, response_time_ms=100)
        self.request(self.pipeline_key, at(ago(10)), status_code=429, input_tokens=2)
        self.request(
            self.pipeline_key, at(TODAY, 8), status_code=503, input_tokens=4, response_time_ms=400
        )
        self.request(self.pipeline_key, at(TODAY, 8), model="whisper-1", status_code=404)
        self.request(self.member_key, at(TODAY, 8), cached_input_tokens=3, reasoning_tokens=2)
        self.roll_up_and_forget()
        response, rows = self.export(self.member, span="1m")
        self.assertEqual(
            list(rows[0]),
            [
                "org",
                "team",
                "user",
                "key",
                "key_kind",
                "model",
                "requests",
                "ok",
                "rate_limited",
                "client_error",
                "server_error",
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "avg_response_time_ms",
            ],
        )
        self.assertEqual(
            [tuple(row.values()) for row in rows],
            [
                (
                    "lab-org", "", "member@example.com", "member-laptop", "personal",
                    "gpt-4.1-nano", "1", "1", "0", "0", "0", "0", "3", "0", "2", "",
                ),
                (
                    "lab-org", "NLP Lab", "team-admin@example.com", "pipeline",
                    "service_account", "gpt-4.1-nano", "3", "1", "1", "0", "1", "7", "0", "0",
                    "0", "250",
                ),
                (
                    "lab-org", "NLP Lab", "team-admin@example.com", "pipeline",
                    "service_account", "whisper-1", "1", "0", "0", "1", "0", "0", "0", "0", "0",
                    "",
                ),
            ],
        )  # fmt: skip
        self.assertEqual(
            response["Content-Disposition"],
            'attachment; filename="usage-2026-11-15-to-2026-12-15.csv"',
        )

    def test_follows_the_scope_and_filters_of_the_page(self):
        for key in (self.solo_key, self.member_key, self.pipeline_key, self.foreign_key):
            self.request(key, at(ago(10)))
            self.request(key, at(TODAY, 8), model="whisper-1")
        self.roll_up_and_forget()

        def keys(user, **params):
            return sorted({row["key"] for row in self.export(user, span="1m", **params)[1]})

        self.assertEqual(keys(self.solo), ["solo-laptop"])
        self.assertEqual(keys(self.member), ["member-laptop", "pipeline"])
        self.assertEqual(keys(self.org_admin), ["member-laptop", "pipeline", "solo-laptop"])
        self.assertEqual(len(keys(self.admin, org="all")), 4)
        self.assertEqual(keys(self.member, token=self.pipeline_key.id), ["pipeline"])
        rows = self.export(self.member, span="1m", model="whisper-1")[1]
        self.assertEqual({row["model"] for row in rows}, {"whisper-1"})
        # A key the viewer may not see counts as not picked, as on the page.
        self.assertEqual(keys(self.solo, token=self.pipeline_key.id), ["solo-laptop"])

    def test_deleted_keys_come_out_under_their_copied_names(self):
        old = make_token(self.solo, "old-laptop")
        self.request(old, at(ago(10)), input_tokens=5)
        self.roll_up_and_forget()
        old.delete()
        (row,) = self.export(self.org_admin, span="1m")[1]
        self.assertEqual(
            (row["org"], row["user"], row["key"], row["key_kind"], row["input_tokens"]),
            ("lab-org", "solo@example.com", "old-laptop", "personal", "5"),
        )

    def test_minute_ranges_and_their_filename(self):
        self.request(self.solo_key, at(TODAY, 9, 30))
        response, rows = self.export(self.solo, span="1h")
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            response["Content-Disposition"],
            'attachment; filename="usage-2026-12-15T0900-to-2026-12-15T1000.csv"',
        )
        response, _ = self.export(self.solo, span="last-month")
        self.assertIn(
            'filename="usage-2026-11-01-to-2026-11-30.csv"', response["Content-Disposition"]
        )

    def test_guards_against_formula_injection(self):
        for name in ("=SUM(A1)", "+1", "-1", "@cmd", "\tx", "\rx", "plain"):
            self.request(make_token(self.solo, name), at(TODAY, 8))
        rows = self.export(self.solo, span="1d")[1]
        self.assertEqual(
            sorted(row["key"] for row in rows),
            sorted(["'=SUM(A1)", "'+1", "'-1", "'@cmd", "'\tx", "'\rx", "plain"]),
        )

    def test_the_page_links_to_the_export_with_its_filters(self):
        page = self.page(self.solo, span="1w", model="whisper-1")
        self.assertContains(page, f'href="{reverse("usage_export")}?span=1w&amp;model=whisper-1"')

    def test_needs_a_login(self):
        response = self.client.get(reverse("usage_export"))
        self.assertEqual(response.status_code, 302)


class UsageDataTests(AggregateWorld):
    """The read layer's calls for one key's week, a list of keys' days and an org's teams."""

    def setUp(self):
        super().setUp()
        for days in (6, 5, 0):
            self.request(self.solo_key, at(ago(days), 8), input_tokens=1)
            self.request(self.pipeline_key, at(ago(days), 8), input_tokens=10, model="whisper-1")
        self.roll_up_and_forget()
        self.week = Period.of(day_start(ago(6)), NOW, NOW)

    def test_one_keys_days_and_models(self):
        rows = usage_rows(Scope.keys(self.solo_key), self.week, "day")
        self.assertEqual(
            sorted((row["period"].date(), row["model"], row["requests"]) for row in rows),
            [(ago(days), "gpt-4.1-nano", 1) for days in (6, 5, 0)],
        )

    def test_requests_per_day_of_a_list_of_keys(self):
        keys = [self.solo_key.id, self.pipeline_key.id, self.member_key.id]
        rows = usage_rows(Scope.keys(keys), self.week, "day", "key")
        per_key: dict = {}
        for row in rows:
            per_key[row["item"]] = per_key.get(row["item"], 0) + row["requests"]
        self.assertEqual(per_key, {self.solo_key.id: 3, self.pipeline_key.id: 3})

    def test_requests_and_tokens_per_team_of_an_org(self):
        rows = usage_rows(Scope.org(self.org), self.week, None, "team")
        per_team: dict = {}
        for row in rows:
            requests, tokens = per_team.get(row["item"], (0, 0))
            per_team[row["item"]] = (requests + row["requests"], tokens + row["input"])
        self.assertEqual(per_team, {self.team.id: (3, 30), None: (3, 3)})

    def test_minute_and_hour_reports_cannot_read_the_aggregate(self):
        with self.assertRaises(ValueError):
            usage_rows(Scope.everything(), self.week, "hour")


def counts(bars: list[dict]) -> list[int]:
    """The request counts of a spark's bars, from their texts like "2 requests"."""
    return [int(bar["text"].split()[0].replace(",", "")) for bar in bars]


class KeyListAggregateTests(AggregateWorld):
    """The keys lists' requests per day of the last 7 UTC days read old days from the
    aggregate."""

    def weeks(self, user, url: str) -> dict[str, list[int]]:
        context = self.as_user(user).get(reverse(url)).context
        if url == "tokens":
            keys = [*context["tokens"], *(sa.token for sa in context["service_accounts"])]
        else:
            keys = list(context["keys"])
        return {key.name: counts(key.week) for key in keys}

    def check_week(self, key_name: str, expected: list[int]) -> None:
        for user, url in ((self.member, "tokens"), (self.org_admin, "all_keys")):
            with self.subTest(url=url):
                self.assertEqual(self.weeks(user, url)[key_name], expected)

    def test_old_days_come_from_the_aggregate(self):
        self.request(self.member_key, at(ago(7), 23, 59))
        self.request(self.member_key, at(ago(6), 0, 5))
        self.request(self.member_key, at(ago(6), 23))
        self.request(self.member_key, at(ago(4)), model="whisper-1")
        self.request(self.member_key, at(ago(1)))
        self.request(self.member_key, at(TODAY, 9))
        self.request(self.pipeline_key, at(ago(5)))
        self.roll_up_and_forget()
        self.assertEqual(Request.objects.count(), 2)
        self.check_week("member-laptop", [2, 0, 1, 0, 0, 1, 1])
        self.check_week("pipeline", [0, 1, 0, 0, 0, 0, 0])

    def test_the_last_three_days_read_raw_rows_even_when_rolled_up(self):
        for days in (1, 2, 3):
            self.request(self.member_key, at(ago(days), 6))
        roll_up_usage(self.now)
        # Requests that reach the raw rows after the rollup show which source a day reads.
        for days in (1, 2, 3):
            self.request(self.member_key, at(ago(days), 7))
        self.check_week("member-laptop", [0, 0, 0, 1, 2, 2, 0])

    def test_an_unmarked_old_day_reads_raw(self):
        for days in (5, 4):
            self.request(self.member_key, at(ago(days)))
        roll_up_usage(self.now)
        # The rollup of the older day failed: no rows, no mark.
        DailyUsage.objects.filter(day=ago(5)).delete()
        RolledUpDay.objects.filter(day=ago(5)).delete()
        Request.objects.filter(timestamp__date=ago(4)).delete()
        self.check_week("member-laptop", [0, 1, 1, 0, 0, 0, 0])

    def test_the_lists_do_not_query_per_key(self):
        self.request(self.member_key, at(ago(5)))
        self.request(self.member_key, at(TODAY, 8))
        roll_up_usage(self.now)
        queries = {}
        for user, url in ((self.member, "tokens"), (self.org_admin, "all_keys")):
            self.as_user(user).get(reverse(url))  # Warm the session and caches.
            with CaptureQueriesContext(connection) as captured:
                self.client.get(reverse(url))
            queries[url] = len(captured)
            bars = [q for q in captured if 'SUM("management_dailyusage"."requests")' in q["sql"]]
            self.assertEqual(len(bars), 1, url)
        desktop = make_token(self.member, "member-desktop")
        pipeline2 = ServiceAccount.objects.create(name="pipeline2", team=self.team)
        pipeline2_key = make_token(self.team_admin, "pipeline2", service_account=pipeline2)
        for key in (desktop, pipeline2_key):
            self.request(key, at(ago(5)))
            self.request(key, at(TODAY, 8))
        RolledUpDay.objects.filter(day=ago(5)).delete()
        roll_up_day(ago(5))
        for user, url in ((self.member, "tokens"), (self.org_admin, "all_keys")):
            self.as_user(user).get(reverse(url))
            with self.subTest(url=url), self.assertNumQueries(queries[url]):
                self.client.get(reverse(url))
        self.assertEqual(self.weeks(self.member, "tokens")["pipeline2"], [0, 1, 0, 0, 0, 0, 1])


class KeyPageAggregateTests(AggregateWorld):
    """A key's page reads the old days of its last 7 UTC days from the aggregate."""

    def week(self, key) -> tuple[list[tuple], dict[str, int]]:
        context = self.as_user(self.org_admin).get(reverse("token_detail", args=[key.id])).context
        per_model = [(row["model"], row["requests"], row["input"]) for row in context["per_model"]]
        (bars,) = [b for name, *_, b in context["charts"]["metrics"] if name == "requests"]
        self.assertEqual(bars[0]["heading"], "8 Dec")
        self.assertEqual(len(bars), 8)
        return per_model, {
            bar["heading"]: n for bar, n in zip(bars, counts(bars), strict=True) if n
        }

    def test_old_days_come_from_the_aggregate(self):
        self.request(self.solo_key, at(ago(8), 23, 59), input_tokens=1)
        self.request(self.solo_key, at(ago(7), 0, 30), input_tokens=2)
        self.request(self.solo_key, at(ago(5)), model="whisper-1", input_tokens=4)
        self.request(self.solo_key, at(ago(1)), input_tokens=8)
        self.request(self.solo_key, at(TODAY, 9), input_tokens=16)
        self.request(self.member_key, at(ago(5)), input_tokens=32)
        self.roll_up_and_forget()
        per_model, by_day = self.week(self.solo_key)
        self.assertEqual(per_model, [("gpt-4.1-nano", 3, 26), ("whisper-1", 1, 4)])
        self.assertEqual(by_day, {"8 Dec": 1, "10 Dec": 1, "14 Dec": 1, "15 Dec": 1})

    def test_the_last_three_days_read_raw_rows_even_when_rolled_up(self):
        for days in (1, 2, 3):
            self.request(self.solo_key, at(ago(days), 6))
        roll_up_usage(self.now)
        for days in (1, 2, 3):
            self.request(self.solo_key, at(ago(days), 7))
        per_model, by_day = self.week(self.solo_key)
        self.assertEqual(per_model, [("gpt-4.1-nano", 5, 0)])
        self.assertEqual(by_day, {"12 Dec": 1, "13 Dec": 2, "14 Dec": 2})

    def test_an_unmarked_old_day_reads_raw(self):
        for days in (5, 4):
            self.request(self.solo_key, at(ago(days)))
        roll_up_usage(self.now)
        DailyUsage.objects.filter(day=ago(5)).delete()
        RolledUpDay.objects.filter(day=ago(5)).delete()
        Request.objects.filter(timestamp__date=ago(4)).delete()
        self.assertEqual(self.week(self.solo_key)[1], {"10 Dec": 1, "11 Dec": 1})


class OrgTeamsAggregateTests(AggregateWorld):
    """The org page's 7 days of requests and tokens per team read old days from the
    aggregate."""

    def weeks(self, user) -> dict:
        page = self.as_user(user).get(reverse("org"))
        return {team.name: team.week for team in page.context["teams"]}

    def test_old_days_come_from_the_aggregate(self):
        self.request(self.pipeline_key, at(ago(8), 23, 59), input_tokens=1)
        self.request(self.pipeline_key, at(ago(7), 0, 30), input_tokens=2)
        self.request(self.pipeline_key, at(ago(5)), input_tokens=4, output_tokens=1)
        self.request(self.pipeline_key, at(ago(1)), input_tokens=8)
        self.request(self.pipeline_key, at(TODAY, 9), input_tokens=16)
        self.request(self.member_key, at(ago(5)), input_tokens=1000)
        self.roll_up_and_forget()
        for user in (self.org_admin, self.member):
            with self.subTest(user=user.username):
                weeks = self.weeks(user)
                self.assertEqual(weeks["NLP Lab"], {"requests": 4, "tokens": 31})
                self.assertIsNone(weeks.get("Robotics"))

    def test_the_last_three_days_read_raw_rows_even_when_rolled_up(self):
        for days in (1, 2, 3):
            self.request(self.pipeline_key, at(ago(days), 6), input_tokens=1)
        roll_up_usage(self.now)
        for days in (1, 2, 3):
            self.request(self.pipeline_key, at(ago(days), 7), input_tokens=1)
        self.assertEqual(self.weeks(self.org_admin)["NLP Lab"], {"requests": 5, "tokens": 5})

    def test_an_unmarked_old_day_reads_raw(self):
        self.request(self.pipeline_key, at(ago(5)), input_tokens=1)
        self.request(self.pipeline_key, at(ago(4)), input_tokens=10)
        roll_up_usage(self.now)
        DailyUsage.objects.filter(day=ago(5)).delete()
        RolledUpDay.objects.filter(day=ago(5)).delete()
        Request.objects.filter(timestamp__date=ago(4)).delete()
        self.assertEqual(self.weeks(self.org_admin)["NLP Lab"], {"requests": 2, "tokens": 11})

    def test_each_viewer_counts_only_the_teams_listed_for_them(self):
        foreign = ServiceAccount.objects.create(name="foreign-sa", team=self.foreign_team)
        self.request(make_token(self.foreigner, "foreign-sa", service_account=foreign), at(ago(5)))
        self.request(self.pipeline_key, at(ago(5)))
        self.roll_up_and_forget()
        self.assertEqual(set(self.weeks(self.org_admin)), {"NLP Lab", "Robotics"})
        self.assertEqual(self.weeks(self.org_admin)["NLP Lab"], {"requests": 1, "tokens": 0})
        self.assertEqual(self.weeks(self.other_org_admin)["Foreign"], {"requests": 1, "tokens": 0})


class LastUsedTests(AggregateWorld):
    """A key's last use is its newest raw row, or the aggregate's once the raw rows are gone."""

    def last_used(self) -> dict[str, dict]:
        """Each key's last use per page that shows it."""
        tokens = self.as_user(self.member).get(reverse("tokens")).context
        all_keys = self.as_user(self.org_admin).get(reverse("all_keys")).context
        found: dict[str, dict] = {}
        for key in (self.solo_key, self.member_key, self.pipeline_key):
            detail = self.as_user(self.org_admin).get(reverse("token_detail", args=[key.id]))
            found[key.name] = {"detail": detail.context["last_used"]}
        found["member-laptop"]["tokens"] = tokens["tokens"][0].last_used
        found["pipeline"]["tokens"] = tokens["service_accounts"][0].last_used
        for key in all_keys["keys"]:
            found[key.name]["all_keys"] = key.last_used
        return found

    def test_the_newest_raw_row_while_there_are_any(self):
        self.request(self.member_key, at(ago(10), 15))
        self.request(self.member_key, at(ago(1), 9))
        self.request(self.pipeline_key, at(ago(10), 15))
        self.roll_up_and_forget()
        self.request(self.member_key, at(TODAY, 8))
        found = self.last_used()
        self.assertEqual(
            found["member-laptop"], dict.fromkeys(found["member-laptop"], at(TODAY, 8))
        )
        self.assertEqual(len(found["member-laptop"]), 3)

    def test_the_aggregate_once_the_raw_rows_are_gone(self):
        self.request(self.member_key, at(ago(12), 20))
        self.request(self.member_key, at(ago(10), 12), model="whisper-1")
        self.request(self.member_key, at(ago(10), 15))
        self.request(self.member_key, at(ago(10), 13), model="dall-e-2")
        self.request(self.pipeline_key, at(ago(20), 9))
        self.roll_up_and_forget()
        self.assertFalse(Request.objects.exists())
        found = self.last_used()
        self.assertEqual(
            found["member-laptop"], dict.fromkeys(found["member-laptop"], at(ago(10), 15))
        )
        self.assertEqual(found["pipeline"], dict.fromkeys(found["pipeline"], at(ago(20), 9)))
        self.assertEqual(len(found["pipeline"]), 3)

    def test_nothing_without_any_use(self):
        self.request(self.member_key, at(ago(10)))
        self.roll_up_and_forget()
        self.assertEqual(self.last_used()["solo-laptop"], {"detail": None, "all_keys": None})
        page = self.as_user(self.solo).get(reverse("token_detail", args=[self.solo_key.id]))
        self.assertContains(page, "Never used")
