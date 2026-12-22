"""Property tests: rolling requests up into the daily usage, and deleting old requests.

1. A run aggregates every finished day, from the first aggregated day or the day of the
   oldest request on, whichever is earlier, and returns those days. A day is finished 2 hours
   (GRACE) after it ends.
2. Each aggregated day gets one row per key and model, with the totals of that day's
   requests. Days are UTC days, whatever the server's time zone. A request without a status
   code counts as a request, but not in any status count.
3. A day is aggregated only once. Later runs leave it alone, even if its requests changed.
4. The cleanup deletes every request older than REQUEST_RETENTION_DAYS whose day is rolled
   up, and nothing else.
"""

from datetime import timedelta
from unittest import mock

from django.test import override_settings, tag
from hypothesis import given
from hypothesis import strategies as st

from aqueduct.celery import delete_old_requests
from gateway.tests.properties.strategies import utc_moments
from management.models import AggregatedDay, DailyUsage, Request
from management.tests.properties.usage_world import (
    DAYS_BACK,
    UsageWorld,
    figures,
    requests_sent,
    some_days,
    time_zones,
    utc_day,
)
from management.usage_aggregation import GRACE, aggregate_usage, day_start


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
    return set(AggregatedDay.objects.values_list("day", flat=True))


@tag("property")
class AggregationProperties(UsageWorld):
    @given(utc_moments, requests_sent, some_days, time_zones)
    def test_a_aggregation_stores_the_figures_of_each_finished_day(
        self, now, requests, marked_days_ago, time_zone
    ):
        today = utc_day(now)
        already_marked = {today - timedelta(days=n) for n in marked_days_ago}
        self.mark(already_marked)
        sent = self.send(today, requests)

        with override_settings(TIME_ZONE=time_zone):
            aggregated = aggregate_usage(now)

        days = {utc_day(request["timestamp"]) for request in sent} | already_marked
        since_first = (min(days) + timedelta(days=n) for n in range(DAYS_BACK + 3)) if days else ()
        finished = {day for day in since_first if day_start(day + timedelta(days=1)) + GRACE <= now}
        self.assertEqual(aggregated, sorted(finished - already_marked))
        self.assertEqual(marked_days(), already_marked | finished)

        groups: dict = {}
        for request in sent:
            day = utc_day(request["timestamp"])
            if day in aggregated:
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
    def test_a_aggregated_day_is_never_aggregated_again(
        self, now, requests, deleted, more_requests, later
    ):
        today = utc_day(now)
        sent = self.send(today, requests)
        first_run = aggregate_usage(now)
        rows, marked = stored_figures(), marked_days()

        self.assertEqual(aggregate_usage(now), [])
        self.assertEqual((stored_figures(), marked_days()), (rows, marked))

        # Requests arrive late or go, also on the days already aggregated.
        gone = [request["id"] for index, request in enumerate(sent) if index in deleted]
        Request.objects.filter(id__in=gone).delete()
        self.send(today, more_requests)
        second_run = aggregate_usage(now + later)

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
    def test_deletes_exactly_the_old_requests_of_aggregated_days(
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
