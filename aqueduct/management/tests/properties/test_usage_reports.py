"""Property tests: reports read requests and the daily usage as one source.

1. A report reads a UTC day from the daily usage only if the day is rolled up, lies wholly
   inside the report's range and is at least 3 days (RAW_DAYS) before today. Everything
   else, and every minute or hour report, is read from the requests.
2. A report counts every request exactly once, whichever source its day is read from. This
   holds per time bucket, model, key, team and org, for every viewer's scope and in any
   time zone. (A request added after its day was rolled up is not in the daily usage, so a
   report that reads that day there does not count it.)
3. Once days are rolled up, deleting old requests changes no report over whole UTC days.
4. A key's chart of the last week counts every request once, and its "last used" is the
   time of the newest request ever sent with it, also after old requests are deleted.
5. The Usage page widens the time frame asked for to whole UTC days, and the figures in its
   CSV export add up to the totals on the page.
"""

import csv
import io
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, time, timedelta
from unittest import mock

from django.test import override_settings, tag
from django.urls import reverse
from hypothesis import assume, example, given
from hypothesis import strategies as st

from aqueduct.celery import delete_old_requests
from gateway.tests.properties.strategies import utc_moments
from management.models import Token
from management.tests.properties.usage_world import (
    DAYS_BACK,
    KEYS,
    UsageWorld,
    a_request,
    grouped,
    moment,
    points,
    reads_aggregate,
    requests_sent,
    some_days,
    time_zones,
    utc_day,
)
from management.usage_data import RAW_DAYS, Period, Scope, usage_rows, utc_midnight
from management.usage_rollup import day_start, roll_up_usage
from management.views.requests import SPANS
from management.views.tokens import add_week, last_used
from management.views.usage import CSV_FIGURES, bucket_starts, usage_series

DAY = timedelta(days=1)
SCOPES = ["everything", "one key", "two keys", "teams", "org", "other org", "member", "creator"]
# How long requests are kept: REQUEST_RETENTION_DAYS, which the system check keeps at
# RAW_DAYS or more.
retentions = st.integers(min_value=RAW_DAYS, max_value=DAYS_BACK + 1) | st.floats(
    min_value=RAW_DAYS, max_value=DAYS_BACK + 1
)
CSV_COLUMNS = {
    "input": "input_tokens",
    "cached": "cached_input_tokens",
    "output": "output_tokens",
    "reasoning": "reasoning_tokens",
}


def summed(rows: list[dict]) -> dict:
    """The figures of `usage_rows` per time bucket, model and item."""
    figures: dict = {}
    for row in rows:
        group = figures.setdefault((row.get("period"), row["model"], row.get("item")), {})
        for name, value in row.items():
            if name not in ("period", "model", "item"):
                group[name] = group.get(name, 0) + value
    return figures


def bucket(step: str | None, when: datetime) -> datetime | None:
    """The start of the `step` long UTC time bucket of `when`."""
    if step is None:
        return None
    if step == "month":
        return day_start(utc_day(when).replace(day=1))
    if step == "day":
        return day_start(utc_day(when))
    return when.replace(second=0, microsecond=0, **({"minute": 0} if step == "hour" else {}))


class ReportWorld(UsageWorld):
    def item(self, by: str | None, token: Token) -> int | None:
        """What a report split `by` key, team or org counts `token` for."""
        account = token.service_account
        if by == "key":
            return token.id
        if by == "team":
            return account.team_id if account else None
        if by == "org":
            return account.team.org_id if account else token.user.profile.org_id
        return None

    def report(self, requests: Iterable[dict], step: str | None, by: str | None) -> dict:
        """The figures of `requests` per time bucket, model and item, as `summed` has them."""
        return grouped(
            requests,
            lambda request: (
                bucket(step, request["timestamp"]),
                request["model"],
                self.item(by, request["token"]),
            ),
        )

    def scope(self, name: str) -> tuple[Scope, set[Token]]:
        """A scope and the keys whose requests it counts. A service-account key is its team's
        and the team's org's, not its creator's."""
        lab_org = {self.solo_key, self.member_key, self.pipeline_key}
        other_org = {self.foreign_key, self.robot_key}
        return {
            "everything": (Scope.everything(), lab_org | other_org),
            "one key": (Scope.keys(self.pipeline_key), {self.pipeline_key}),
            "two keys": (
                Scope.keys([self.solo_key.id, self.robot_key.id]),
                {self.solo_key, self.robot_key},
            ),
            "teams": (Scope.teams([self.team, self.side_team]), {self.pipeline_key}),
            "org": (Scope.org(self.org), lab_org),
            "other org": (Scope.org(self.other_org), other_org),
            "member": (
                Scope.member(self.member.profile, self.member.profile.member_teams()),
                {self.member_key, self.pipeline_key},
            ),
            "creator": (Scope.member(self.admin.profile, self.admin.profile.member_teams()), set()),
        }[name]

    def retain(self, now: datetime, days: float) -> None:
        """Delete old requests as the retention task does at `now`."""
        with (
            override_settings(REQUEST_RETENTION_DAYS=days),
            mock.patch("django.utils.timezone.now", return_value=now),
            self.assertLogs("aqueduct", "INFO"),
        ):
            delete_old_requests()


@tag("property")
class PeriodProperties(ReportWorld):
    @given(utc_moments, some_days, points, points)
    def test_reads_the_aggregate_for_exactly_the_old_marked_days_wholly_inside(
        self, now, marked_days_ago, start_point, end_point
    ):
        today = utc_day(now)
        start, end = sorted(moment(today, point) for point in (start_point, end_point))
        assume(start < end)
        marked = {today - timedelta(days=n) for n in marked_days_ago}
        self.mark(marked)

        period = Period.of(start, end, now)

        read = [
            first + timedelta(days=n)
            for first, last in period.daily_runs
            for n in range((last - first).days + 1)
        ]
        days = [today - timedelta(days=n) for n in range(DAYS_BACK + 3, -3, -1)]
        self.assertEqual(
            read, [day for day in days if reads_aggregate(day, marked, start, end, now)]
        )
        self.assertEqual(Period.of(start, end, now, daily=False).daily_runs, ())


@tag("property")
class SourceProperties(ReportWorld):
    @given(
        utc_moments,
        requests_sent,
        some_days,
        requests_sent,
        points,
        points,
        st.sampled_from(SCOPES),
        st.sampled_from([None, "day", "month"]),
        st.sampled_from([None, "key", "team", "org"]),
        time_zones,
    )
    # Found by Hypothesis: raw rows counted a service-account key for its creator and the
    # creator's org as well, the aggregate only for its team and the team's org.
    @example(
        now=datetime(2024, 1, 10, 12, tzinfo=UTC),
        requests=[a_request("robot_key", days_ago=1)],
        rolled_up_days_ago=set(),
        late_requests=[],
        start_point=(2, time.min),
        end_point=(0, time.min),
        scope_name="org",
        step=None,
        by=None,
        time_zone="UTC",
    )
    @example(
        now=datetime(2024, 1, 10, 12, tzinfo=UTC),
        requests=[a_request("robot_key", days_ago=1)],
        rolled_up_days_ago=set(),
        late_requests=[],
        start_point=(2, time.min),
        end_point=(0, time.min),
        scope_name="creator",
        step=None,
        by=None,
        time_zone="UTC",
    )
    def test_a_report_counts_each_request_once_from_the_source_of_its_day(
        self,
        now,
        requests,
        rolled_up_days_ago,
        late_requests,
        start_point,
        end_point,
        scope_name,
        step,
        by,
        time_zone,
    ):
        today = utc_day(now)
        start, end = sorted(moment(today, point) for point in (start_point, end_point))
        assume(start < end)
        rolled_up = {today - timedelta(days=n) for n in rolled_up_days_ago}
        scope, keys = self.scope(scope_name)
        in_time = self.send(today, requests)
        self.roll_up(rolled_up)
        # Requests that reach the raw rows after the rollup show which source a day reads.
        late = self.send(today, late_requests)

        with override_settings(TIME_ZONE=time_zone):
            rows = usage_rows(scope, Period.of(start, end, now), step, by)

        counted = [
            request
            for request in in_time + late
            if request["token"] in keys
            and start <= request["timestamp"] < end
            and (
                request in in_time
                or not reads_aggregate(utc_day(request["timestamp"]), rolled_up, start, end, now)
            )
        ]
        self.assertEqual(summed(rows), self.report(counted, step, by))
        if step:
            series = usage_series(rows, step, start, end)
            self.assertEqual(len(series), len(bucket_starts(step, start, end)))
            self.assertEqual(sum(bar["requests"] for bar in series), len(counted))

    @given(
        utc_moments,
        requests_sent,
        some_days,
        requests_sent,
        points,
        points,
        st.sampled_from(["minute", "hour"]),
        st.sampled_from([None, "key", "team", "org"]),
    )
    def test_minute_and_hour_reports_read_the_requests(
        self, now, requests, rolled_up_days_ago, late_requests, start_point, end_point, step, by
    ):
        today = utc_day(now)
        start, end = sorted(moment(today, point) for point in (start_point, end_point))
        assume(start < end)
        sent = self.send(today, requests)
        self.roll_up(today - timedelta(days=n) for n in rolled_up_days_ago)
        sent += self.send(today, late_requests)

        rows = usage_rows(Scope.everything(), Period.of(start, end, now, daily=False), step, by)

        counted = [request for request in sent if start <= request["timestamp"] < end]
        self.assertEqual(summed(rows), self.report(counted, step, by))
        buckets = bucket_starts(step, start, end)
        for row in rows:
            self.assertTrue(buckets[0] <= row["period"] <= buckets[-1], row["period"])

    @given(
        utc_moments,
        requests_sent,
        st.timedeltas(min_value=timedelta(0), max_value=3 * DAY),
        some_days,
        retentions,
        st.integers(min_value=0, max_value=DAYS_BACK + 2),
        st.integers(min_value=1, max_value=DAYS_BACK + 3),
        st.sampled_from(SCOPES),
        st.sampled_from([None, "day", "month"]),
        st.sampled_from([None, "key", "team", "org"]),
    )
    def test_deleting_old_requests_changes_no_report_in_whole_days(
        self,
        now,
        requests,
        since_rollup,
        failed_days_ago,
        retention_days,
        first_day_ago,
        days,
        scope_name,
        step,
        by,
    ):
        today = utc_day(now)
        # From a UTC midnight to a later one, or to now when that is earlier.
        start = day_start(today - timedelta(days=first_day_ago))
        end = min(start + days * DAY, now)
        assume(start < end)
        scope, keys = self.scope(scope_name)
        sent = self.send(today, requests)
        # The last rollup ran a while ago, and some days failed: no rows, no mark.
        roll_up_usage(now - since_rollup)
        self.unmark(today - timedelta(days=n) for n in failed_days_ago)

        before = summed(usage_rows(scope, Period.of(start, end, now), step, by))
        self.retain(now, retention_days)
        after = summed(usage_rows(scope, Period.of(start, end, now), step, by))

        expected = self.report(
            (
                request
                for request in sent
                if request["token"] in keys and start <= request["timestamp"] < end
            ),
            step,
            by,
        )
        self.assertEqual(before, expected)
        self.assertEqual(after, expected)


def counts(bars: list[dict]) -> list[int]:
    """The request counts of a spark's bars, from their texts like "2 requests"."""
    return [int(bar["text"].split()[0].replace(",", "")) for bar in bars]


@tag("property")
class KeyProperties(ReportWorld):
    @given(utc_moments, requests_sent, some_days, requests_sent)
    def test_a_keys_week_counts_each_request_once(
        self, now, requests, rolled_up_days_ago, late_requests
    ):
        today = utc_day(now)
        rolled_up = {today - timedelta(days=n) for n in rolled_up_days_ago}
        in_time = self.send(today, requests)
        self.roll_up(rolled_up)
        late = self.send(today, late_requests)
        tokens = [getattr(self, key) for key in KEYS]

        with mock.patch("django.utils.timezone.now", return_value=now):
            add_week(tokens)

        week = [today - timedelta(days=n) for n in range(6, -1, -1)]
        start, end = day_start(week[0]), day_start(today + DAY)
        for token in tokens:
            expected = [
                sum(
                    request["token"] == token and utc_day(request["timestamp"]) == day
                    for request in (
                        in_time
                        if reads_aggregate(day, rolled_up, start, end, now)
                        else in_time + late
                    )
                )
                for day in week
            ]
            self.assertEqual(counts(token.week), expected, token.name)

    @given(utc_moments, requests_sent, some_days, st.floats(min_value=0, max_value=DAYS_BACK + 1))
    # Found by Hypothesis: the rollup of a day failed, so its requests outlived those of the
    # day after it, and the older request was shown as the last use.
    @example(
        now=datetime(2024, 1, 10, 12, tzinfo=UTC),
        requests=[a_request("member_key", days_ago=5), a_request("member_key", days_ago=4)],
        rolled_up_days_ago={4},
        retention_days=3.0,
    )
    def test_last_used_is_the_newest_request_ever_sent(
        self, now, requests, rolled_up_days_ago, retention_days
    ):
        today = utc_day(now)
        sent = self.send(today, requests)
        self.roll_up(today - timedelta(days=n) for n in rolled_up_days_ago)
        self.retain(now, retention_days)

        found = dict(Token.objects.annotate(last_used=last_used()).values_list("id", "last_used"))

        for key in KEYS:
            token = getattr(self, key)
            times = [request["timestamp"] for request in sent if request["token"] == token]
            self.assertEqual(found[token.id], max(times, default=None), key)


VIEWERS = [
    ("admin", {"org": "all"}),
    ("admin", {}),
    ("org_admin", {}),
    ("member", {}),
    ("solo", {}),
    ("foreigner", {}),
]
TIME_FRAMES = ["1h", "1d", "1w", "1m", "this-month", "last-month", "this-year", "last-year"]


@tag("property")
class UsagePageProperties(ReportWorld):
    @contextmanager
    def browsing(self, user: str, now: datetime) -> Iterator:
        """A client logged in as `user` at `now`."""
        with mock.patch("django.utils.timezone.now", return_value=now), warnings.catch_warnings():
            # Each example has a new client, whose first request sets up WhiteNoise.
            warnings.filterwarnings("ignore", "No directory at")
            yield self.as_user(getattr(self, user))

    @given(
        utc_moments,
        requests_sent,
        st.timedeltas(min_value=timedelta(0), max_value=3 * DAY),
        retentions,
        st.sampled_from(VIEWERS),
        st.sampled_from(TIME_FRAMES),
        st.none() | st.sampled_from(KEYS),
        st.sampled_from(["", "gpt-4.1-nano", "whisper-1"]),
    )
    def test_the_export_adds_up_to_the_totals_of_the_page(
        self, now, requests, since_rollup, retention_days, viewer, span, key, model
    ):
        self.send(utc_day(now), requests)
        roll_up_usage(now - since_rollup)
        self.retain(now, retention_days)
        user, params = viewer
        params = {**params, "span": span, "model": model}
        if key:
            params["token"] = getattr(self, key).id

        with self.browsing(user, now) as client:
            totals = client.get(reverse("usage"), params).context["totals"]
            export = client.get(reverse("usage_export"), params).content.decode()

        rows = list(csv.DictReader(io.StringIO(export)))
        self.assertEqual(
            {
                name: sum(int(row[CSV_COLUMNS.get(name, name)]) for row in rows)
                for name in CSV_FIGURES
            },
            {name: totals[name] for name in CSV_FIGURES},
        )

    @given(
        utc_moments,
        st.integers(min_value=0, max_value=5 * 24 * 60),
        st.integers(min_value=1, max_value=12 * 24 * 60)
        | st.integers(min_value=1, max_value=12).map(lambda days: days * 24 * 60),
    )
    def test_a_custom_range_of_days_shows_the_whole_utc_days_that_cover_it(
        self, now, minutes_ago, minutes
    ):
        end = now.replace(second=0, microsecond=0) - timedelta(minutes=minutes_ago)
        start = end - timedelta(minutes=minutes)
        params = {"start": f"{start:%Y-%m-%dT%H:%M}", "end": f"{end:%Y-%m-%dT%H:%M}"}

        with self.browsing("solo", now) as client:
            context = client.get(reverse("usage"), params).context

        self.assertIsNone(context["custom_error"])
        shown = context["range_start"], context["range_end"]
        self.assertEqual(context["range_widened"], shown != (start, end))
        if end - start <= 2 * DAY:  # Charted in minutes or hours, as asked for.
            self.assertEqual(shown, (start, end))
            return
        shown_start, shown_end = shown
        self.assertEqual(shown_start.astimezone(UTC).time(), time.min)
        self.assertTrue(shown_start <= start < shown_start + DAY, (shown_start, start))
        self.assertTrue(end <= shown_end <= now, (end, shown_end, now))
        if shown_end != now:
            self.assertEqual(shown_end.astimezone(UTC).time(), time.min)
            self.assertLess(shown_end - end, DAY)

    @given(utc_moments, st.sampled_from(["1w", "1m"]))
    def test_a_time_frame_in_days_starts_at_the_utc_midnight_before_it(self, now, span):
        with self.browsing("solo", now) as client:
            context = client.get(reverse("usage"), {"span": span}).context

        start, asked = context["range_start"], now - SPANS[span]
        self.assertEqual((start, context["range_end"]), (utc_midnight(asked), now))
