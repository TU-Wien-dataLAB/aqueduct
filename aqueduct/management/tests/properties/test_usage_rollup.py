"""Property tests: rolling requests up into the daily usage, and deleting old requests.

1. A rollup marks exactly the days that ended at least GRACE before it ran, from the day of
   the oldest request on, and returns the ones it marked.
2. A day it rolled up has one row per key and model with requests on that day, cut at UTC
   midnight in any time zone, with the figures of those requests. A request without a status
   counts only in `requests`; the four status counts add up to the requests with a status.
3. A marked day is never rolled up again: a second run changes nothing, and neither does a
   later one after requests were added or deleted.
4. The retention deletes exactly the requests older than REQUEST_RETENTION_DAYS whose UTC
   day is marked as rolled up, in any time zone.
"""

from datetime import timedelta
from unittest import mock

from django.test import override_settings, tag
from hypothesis import given
from hypothesis import strategies as st

from aqueduct.celery import delete_old_requests
from gateway.tests.properties.strategies import utc_moments
from management.models import DailyUsage, Request, RolledUpDay
from management.tests.properties.usage_world import (
    DAYS_BACK,
    UsageWorld,
    figures,
    requests_sent,
    some_days,
    time_zones,
    utc_day,
)
from management.usage_rollup import GRACE, day_start, roll_up_usage


def stored_figures() -> dict:
    """The figures of each `DailyUsage` row, named as `usage_world.figures` names them, and
    its last request's time."""
    return {
        (row.day, row.token_id, row.model): (
            {
                "requests": row.requests,
                "ok": row.ok,
                "rate_limited": row.rate_limited,
                "failed": row.client_error + row.server_error,
                "client_error": row.client_error,
                "server_error": row.server_error,
                "input": row.input_tokens,
                "cached": row.cached_input_tokens,
                "output": row.output_tokens,
                "reasoning": row.reasoning_tokens,
                "response_ms": row.response_time_ms_sum,
                "responses": row.response_time_ms_count,
            },
            row.last_request_at,
        )
        for row in DailyUsage.objects.all()
    }


def marked_days() -> set:
    return set(RolledUpDay.objects.values_list("day", flat=True))


@tag("property")
class RollupProperties(UsageWorld):
    @given(utc_moments, requests_sent, some_days, time_zones)
    def test_a_rollup_stores_the_figures_of_each_finished_day(
        self, now, requests, marked_days_ago, time_zone
    ):
        today = utc_day(now)
        already_marked = {today - timedelta(days=n) for n in marked_days_ago}
        self.mark(already_marked)
        sent = self.send(today, requests)

        with override_settings(TIME_ZONE=time_zone):
            rolled_up = roll_up_usage(now)

        days = {utc_day(request["timestamp"]) for request in sent}
        since_first = (min(days) + timedelta(days=n) for n in range(DAYS_BACK + 2)) if days else ()
        finished = {day for day in since_first if day_start(day + timedelta(days=1)) + GRACE <= now}
        self.assertEqual(rolled_up, sorted(finished - already_marked))
        self.assertEqual(marked_days(), already_marked | finished)

        groups: dict = {}
        for request in sent:
            day = utc_day(request["timestamp"])
            if day in rolled_up:
                group = groups.setdefault((day, request["token"].id, request["model"]), [])
                group.append(request)
        stored = stored_figures()
        self.assertEqual(
            stored,
            {
                group: (figures(requests), max(request["timestamp"] for request in requests))
                for group, requests in groups.items()
            },
        )
        for group, (row, _) in stored.items():
            self.assertEqual(
                row["ok"] + row["rate_limited"] + row["client_error"] + row["server_error"],
                sum(request["status_code"] is not None for request in groups[group]),
            )

    @given(
        utc_moments,
        requests_sent,
        st.sets(st.integers(min_value=0, max_value=9)),
        requests_sent,
        st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=3)),
    )
    def test_a_rolled_up_day_is_never_rolled_up_again(
        self, now, requests, deleted, more_requests, later
    ):
        today = utc_day(now)
        sent = self.send(today, requests)
        first_run = roll_up_usage(now)
        rows, marked = stored_figures(), marked_days()

        self.assertEqual(roll_up_usage(now), [])
        self.assertEqual((stored_figures(), marked_days()), (rows, marked))

        # Requests arrive late or go, also on the days already rolled up.
        gone = [request["id"] for index, request in enumerate(sent) if index in deleted]
        Request.objects.filter(id__in=gone).delete()
        self.send(today, more_requests)
        second_run = roll_up_usage(now + later)

        self.assertFalse(set(first_run) & set(second_run))
        self.assertEqual(marked_days(), marked | set(second_run))
        self.assertEqual(
            {group: row for group, row in stored_figures().items() if group[0] in marked}, rows
        )


@tag("property")
class RequestRetentionProperties(UsageWorld):
    @given(
        utc_moments,
        requests_sent,
        some_days,
        st.integers(min_value=0, max_value=DAYS_BACK + 1)
        | st.floats(min_value=0, max_value=DAYS_BACK + 1),
        time_zones,
    )
    def test_deletes_exactly_the_old_requests_of_rolled_up_days(
        self, now, requests, marked_days_ago, retention_days, time_zone
    ):
        today = utc_day(now)
        marked = {today - timedelta(days=n) for n in marked_days_ago}
        self.mark(marked)
        sent = self.send(today, requests)

        with (
            override_settings(REQUEST_RETENTION_DAYS=retention_days, TIME_ZONE=time_zone),
            mock.patch("django.utils.timezone.now", return_value=now),
            self.assertLogs("aqueduct", "INFO"),
        ):
            delete_old_requests()

        cutoff = now - timedelta(days=retention_days)
        kept = {
            request["id"]
            for request in sent
            if not (request["timestamp"] < cutoff and utc_day(request["timestamp"]) in marked)
        }
        self.assertEqual(set(Request.objects.values_list("id", flat=True)), kept)
