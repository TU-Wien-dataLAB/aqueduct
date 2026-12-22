"""The world the usage property tests run in, and what they compare the code against.

`UsageWorld` is `RoleWorld` for Hypothesis: every generated example runs in a transaction
of its own, which is rolled back, so examples do not see each other's rows. The functions
compute the expected figures from the generated requests in plain Python, without the
database.
"""

from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from hypothesis import strategies as st
from hypothesis.extra.django import TestCase as HypothesisTestCase

from gateway.tests.properties.strategies import sent_requests, times_of_day
from management.models import AggregatedDay, DailyUsage, Request, ServiceAccount
from management.tests.helpers import RoleWorld, approve_configured_resources, make_token
from management.usage_aggregation import aggregate_day, day_start

KEYS = ["solo_key", "member_key", "pipeline_key", "foreign_key", "robot_key"]
"""RoleWorld's keys, three personal ones in two orgs and a team's service-account key, and
`UsageWorld`'s service-account key of a team whose org is not its creator's."""
MODELS = ["gpt-4.1-nano", "whisper-1", "not-on-this-gateway", ""]
"""Two models of the test router config, one it does not have, and no model."""
DAYS_BACK = 9
"""Requests are sent on today and the days before, to here."""

requests_sent = st.lists(sent_requests(KEYS, MODELS, DAYS_BACK), max_size=10)
# Days as a number of days before today. -1 is tomorrow.
some_days = st.sets(st.integers(min_value=-1, max_value=DAYS_BACK + 1))
# A moment as a number of days before today and a time of day, often midnight.
points = st.tuples(
    st.integers(min_value=-1, max_value=DAYS_BACK + 2), st.just(time.min) | times_of_day
)
time_zones = st.sampled_from(["UTC", "Europe/Vienna", "America/Los_Angeles", "Pacific/Kiritimati"])


def a_request(key: str, days_ago: int, at: time = time(12)) -> dict[str, Any]:
    """A request as `requests_sent` generates them, for an `@example`."""
    return {
        "key": key,
        "model": MODELS[0],
        "days_ago": days_ago,
        "at": at,
        "status_code": 200,
        "input_tokens": 1,
        "cached_input_tokens": 0,
        "output_tokens": 1,
        "reasoning_tokens": 0,
        "response_time_ms": 100,
    }


def figures(requests: Iterable[dict[str, Any]]) -> dict[str, int]:
    """The figures of `requests`, named as `usage_data.FIGURES` names them."""
    requests = list(requests)
    codes = [r["status_code"] for r in requests if r["status_code"] is not None]
    times = [r["response_time_ms"] for r in requests if r["response_time_ms"] is not None]
    client_errors = sum(400 <= code < 500 and code != 429 for code in codes)  # noqa: PLR2004
    server_errors = sum(code >= 500 for code in codes)  # noqa: PLR2004
    return {
        "requests": len(requests),
        "ok": sum(code < 400 for code in codes),  # noqa: PLR2004
        "rate_limited": codes.count(429),
        "failed": client_errors + server_errors,
        "client_error": client_errors,
        "server_error": server_errors,
        "input": sum(r["input_tokens"] for r in requests),
        "cached": sum(r["cached_input_tokens"] for r in requests),
        "output": sum(r["output_tokens"] for r in requests),
        "reasoning": sum(r["reasoning_tokens"] for r in requests),
        "response_ms": sum(times),
        "responses": len(times),
    }


def grouped(
    requests: Iterable[dict[str, Any]], group: Callable[[dict[str, Any]], Any]
) -> dict[Any, dict[str, int]]:
    """The figures of the requests of each `group(request)`."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for request in requests:
        groups.setdefault(group(request), []).append(request)
    return {key: figures(group) for key, group in groups.items()}


def utc_day(moment: datetime) -> date:
    return moment.astimezone(UTC).date()


def moment(today: date, point: tuple[int, time]) -> datetime:
    days_ago, at = point
    return datetime.combine(today - timedelta(days=days_ago), at, tzinfo=UTC)


def reads_aggregate(
    day: date, marked: set[date], start: datetime, end: datetime, now: datetime
) -> bool:
    """Whether a report from `start` to `end` at `now` reads `day` from the aggregate: the day
    is marked as aggregated, wholly in the range, and at least 3 days before today."""
    return (
        day in marked
        and start <= day_start(day)
        and day_start(day + timedelta(days=1)) <= end
        and day <= utc_day(now) - timedelta(days=3)
    )


class UsageWorld(HypothesisTestCase, RoleWorld):
    @classmethod
    def setUpTestData(cls):
        super().setUpTestData()
        approve_configured_resources()
        # A platform admin of lab-org made a key for a team of other-org.
        robot = ServiceAccount.objects.create(name="robot", team=cls.foreign_team)
        cls.robot_key = make_token(cls.admin, "robot", service_account=robot)

    def send(self, today: date, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Store the generated `requests`, sent on the days before `today`, and return them
        with their `token`, `timestamp` and row id."""
        sent = [
            {
                **request,
                "token": getattr(self, request["key"]),
                "timestamp": datetime.combine(
                    today - timedelta(days=request["days_ago"]), request["at"], tzinfo=UTC
                ),
            }
            for request in requests
        ]
        skip = ("key", "days_ago", "at")
        rows = Request.objects.bulk_create(
            Request(**{name: value for name, value in request.items() if name not in skip})
            for request in sent
        )
        return [{**request, "id": row.id} for request, row in zip(sent, rows, strict=True)]

    def aggregate(self, days: Iterable[date]) -> None:
        """Aggregate each of `days`, finished or not, as an aggregation that got to them would."""
        for day in days:
            aggregate_day(day)

    def mark(self, days: Iterable[date]) -> None:
        """Mark `days` as aggregated, without rows: days without requests."""
        AggregatedDay.objects.bulk_create(AggregatedDay(day=day) for day in days)

    def unmark(self, days: Iterable[date]) -> None:
        """Leave `days` as a failed aggregation leaves them: no rows, no mark."""
        days = list(days)
        DailyUsage.objects.filter(day__in=days).delete()
        AggregatedDay.objects.filter(day__in=days).delete()
