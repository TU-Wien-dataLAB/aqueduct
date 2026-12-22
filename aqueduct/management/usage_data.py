"""Usage figures read from raw `Request` rows and the `DailyUsage` aggregate together.

A report covers a `Period` and counts what a `Scope` lets it see. Day-or-coarser reports read
each UTC day that is aggregated and older than `RAW_DAYS` from the aggregate, and every other
moment from the raw rows, so a day is never counted twice and a failed aggregation leaves no gap.
`usage_rows` returns the rows of both in one shape, one grouped query per source.
"""

import datetime as dt
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Final, NamedTuple

from django.db.models import Count, Exists, F, OuterRef, Q, QuerySet, Sum
from django.db.models.expressions import Combinable
from django.db.models.functions import Coalesce, TruncDay, TruncHour, TruncMinute, TruncMonth

from management.models import AggregatedDay, DailyUsage, Org, Request, Token
from management.models.request import STATUSES
from management.models.user_profile import UserProfile
from management.usage_aggregation import day_start

TOTALS = {
    "requests": Count("id"),
    **{name: Count("id", filter=q) for name, q in STATUSES.items()},
    "input": Sum("input_tokens", default=0),
    "cached": Sum("cached_input_tokens", default=0),
    "output": Sum("output_tokens", default=0),
    "reasoning": Sum("reasoning_tokens", default=0),
}
"""The figures of a group of requests: counts per status and token sums."""
FIGURES = {
    **TOTALS,
    "response_ms": Sum("response_time_ms", default=0),
    "responses": Count("response_time_ms"),
}
"""TOTALS, and the sum and number of response times that an average over groups needs."""
DAILY_FIELDS = {
    "requests": "requests",
    **{name: name for name in DailyUsage.STATUS_FIELDS},
    "input": "input_tokens",
    "cached": "cached_input_tokens",
    "output": "output_tokens",
    "reasoning": "reasoning_tokens",
    "response_ms": "response_time_ms_sum",
    "responses": "response_time_ms_count",
}
"""The `DailyUsage` field of each of the FIGURES but `failed`, the client and server errors."""

TRUNCS = {"minute": TruncMinute, "hour": TruncHour, "day": TruncDay, "month": TruncMonth}
"""The database function that cuts timestamps into each step's UTC time buckets."""
DAILY_STEPS = ("day", "month")
"""The steps whose buckets are whole UTC days, which the aggregate can fill."""
RAW_DAYS = 3
"""Today, yesterday and the day before always read raw rows: their aggregation may be missing, and
the raw rows are kept for at least this long (see `management.checks`)."""


class DeletedKey(NamedTuple):
    """The labels a deleted key's aggregate rows copied, which stand in for its id."""

    name: str
    kind: str
    user_email: str
    team_name: str
    org_name: str


class DeletedOrg(NamedTuple):
    """The copied name of a deleted org, which stands in for its id."""

    name: str


NOT_SPLIT: Final = object()
"""The `user_id` item of aggregate rows, which do not record the caller's user ID."""


class Group(NamedTuple):
    """What a report's `item` is: an expression on `Request`, the `DailyUsage` fields to group
    by, and how those make the same item."""

    raw: Combinable
    daily: tuple[str, ...]
    item: Callable[[dict[str, Any]], Any]


GROUPS = {
    # A service-account key counts for its team's org, a personal key for its user's.
    "org": Group(
        Coalesce("token__service_account__team__org_id", "token__user__profile__org_id"),
        ("org_id", "org_name"),
        lambda row: (
            row["org_id"]
            if row["org_id"] is not None or not row["org_name"]
            else DeletedOrg(row["org_name"])
        ),
    ),
    "team": Group(F("token__service_account__team_id"), ("team_id",), lambda row: row["team_id"]),
    "key": Group(
        F("token_id"),
        ("token_id", "token_name", "token_kind", "user_email", "team_name", "org_name"),
        lambda row: (
            row["token_id"]
            if row["token_id"] is not None
            else DeletedKey(
                row["token_name"],
                row["token_kind"],
                row["user_email"],
                row["team_name"],
                row["org_name"],
            )
        ),
    ),
    "user_id": Group(F("user_id"), (), lambda row: NOT_SPLIT),
}
"""The items a report can split by. A deleted key or org is a `DeletedKey` or `DeletedOrg`."""


def utc_midnight(moment: dt.datetime) -> dt.datetime:
    """The UTC midnight that starts the day of `moment`."""
    return dt.datetime.combine(moment.astimezone(dt.UTC).date(), dt.time.min, tzinfo=dt.UTC)


@dataclass(frozen=True)
class Scope:
    """What a report may count: a filter on `Request` rows and the same on `DailyUsage` rows.
    The aggregate's rows carry their own owner, so its filter never joins through a key, which
    may be deleted. `scope & q` adds a filter on `token` or `model`, which both rows have."""

    requests: Q
    daily: Q

    def __and__(self, other: Q) -> "Scope":
        return Scope(self.requests & other, self.daily & other)

    def of_models(self, names: Iterable[str]) -> "Scope":
        """This scope without the requests whose model is no model's name: on raw rows the
        names not in `names` (see `usage_aggregation.model_names`), on the aggregate the rows
        that found no model's record when their day was aggregated. A model that is renamed or
        removed from the router config later keeps its aggregated days."""
        return Scope(self.requests & Q(model__in=names), self.daily & Q(resource__isnull=False))

    @classmethod
    def everything(cls) -> "Scope":
        """A platform admin's: every row, also those of no org."""
        return cls(Q(), Q())

    @classmethod
    def org(cls, org: Org) -> "Scope":
        """An org admin's: the org's keys, its people's personal keys and its teams' keys."""
        return cls(
            Q(token__service_account__isnull=True, token__user__profile__org=org)
            | Q(token__service_account__team__org=org),
            Q(org=org),
        )

    @classmethod
    def member(cls, profile: UserProfile, teams: QuerySet) -> "Scope":
        """Anyone else's: their personal keys, their `teams`' keys, and on raw rows also the
        requests of their org's keys sent with their email as `user_id`, which the aggregate
        does not record."""
        user = profile.user
        return cls(
            Q(token__user=user, token__service_account__isnull=True)
            | Q(token__service_account__team__in=teams)
            | (Q(user_id=user.email) & Q(token__user__profile__org=profile.org)),
            Q(user=user, token_kind=Token.Kind.USER) | Q(team__in=teams),
        )

    @classmethod
    def teams(cls, teams: Any) -> "Scope":
        """The service-account keys of `teams`, a list or queryset of teams; on the aggregate,
        of the team each key had when its day was aggregated."""
        return cls(Q(token__service_account__team__in=teams), Q(team__in=teams))

    @classmethod
    def keys(cls, tokens: Any) -> "Scope":
        """The rows of `tokens`, a key, a list of keys or ids, or a queryset of keys."""
        if isinstance(tokens, Token | int):
            return cls(Q(token=tokens), Q(token=tokens))
        return cls(Q(token__in=tokens), Q(token__in=tokens))


@dataclass(frozen=True)
class Period:
    """The time from `start` to `end`, and the runs of UTC days (first, last) in it that read
    the aggregate."""

    start: dt.datetime
    end: dt.datetime
    daily_runs: tuple[tuple[dt.date, dt.date], ...] = ()

    @classmethod
    def of(
        cls, start: dt.datetime, end: dt.datetime, now: dt.datetime, *, daily: bool = True
    ) -> "Period":
        """From `start` to `end`. With `daily`, for reports in whole UTC days, each day wholly
        in it that is aggregated and older than `RAW_DAYS` before `now` reads the aggregate;
        that takes a query."""
        if not daily:
            return cls(start, end)
        first = start.astimezone(dt.UTC).date()
        if start > utc_midnight(start):
            first += dt.timedelta(days=1)
        last = min(
            end.astimezone(dt.UTC).date() - dt.timedelta(days=1),
            now.astimezone(dt.UTC).date() - dt.timedelta(days=RAW_DAYS),
        )
        if first > last:
            return cls(start, end)
        days = AggregatedDay.objects.filter(day__range=(first, last)).order_by("day")
        runs: list[tuple[dt.date, dt.date]] = []
        for day in days.values_list("day", flat=True):
            if runs and runs[-1][1] == day - dt.timedelta(days=1):
                runs[-1] = (runs[-1][0], day)
            else:
                runs.append((day, day))
        return cls(start, end, tuple(runs))

    @property
    def raw(self) -> Q:
        """The `Request` rows of the period's time that no aggregate day covers."""
        q = Q(timestamp__gte=self.start, timestamp__lt=self.end)
        for first, last in self.daily_runs:
            after = day_start(last + dt.timedelta(days=1))
            q &= ~Q(timestamp__gte=day_start(first), timestamp__lt=after)
        return q

    @property
    def daily(self) -> Q:
        """The `DailyUsage` rows of the days that read the aggregate."""
        q = Q(pk__in=[])
        for first, last in self.daily_runs:
            q |= Q(day__range=(first, last))
        return q

    def used(self, scope: Scope) -> Q:
        """A filter on keys: those with usage in the period within `scope`. On raw rows each
        key looks for one request of its own in all of the period, a step into the (token,
        timestamp) index; on the aggregate, for a row on the days that read it."""
        key = OuterRef("pk")
        sent = Request.objects.filter(
            scope.requests, token=key, timestamp__gte=self.start, timestamp__lt=self.end
        )
        used = Q(Exists(sent))
        if self.daily_runs:
            used |= Q(Exists(DailyUsage.objects.filter(scope.daily, self.daily, token=key)))
        return used


def request_rows(
    requests: QuerySet[Request], step: str | None, item: Combinable | None = None
) -> list[dict[str, Any]]:
    """The FIGURES of `requests` per `step` long UTC time bucket (`period`), model, and `item`,
    in one grouped pass."""
    groups: dict[str, Any] = {}
    if step:
        groups["period"] = TRUNCS[step]("timestamp", tzinfo=dt.UTC)
    if item is not None:
        groups["item"] = item
    return list(requests.annotate(**groups).values("model", *groups).annotate(**FIGURES).order_by())


def daily_rows(
    usage: QuerySet[DailyUsage], step: str | None, by: str | None = None
) -> list[dict[str, Any]]:
    """`request_rows` of the requests that `usage` aggregated, from the aggregate's rows, in
    one grouped pass."""
    groups: dict[str, Any] = {}
    if step == "day":
        groups["period"] = F("day")
    elif step == "month":
        groups["period"] = TruncMonth("day")
    elif step:
        raise ValueError(f"The aggregate has no {step} buckets")
    group = GROUPS[by] if by else None
    fields = group.daily if group else ()
    sums = {f"sum_{name}": Sum(field, default=0) for name, field in DAILY_FIELDS.items()}
    rows = []
    found_rows = usage.annotate(**groups).values("model", *groups, *fields).annotate(**sums)
    for found in found_rows.order_by():
        row = {name: found[f"sum_{name}"] for name in DAILY_FIELDS}
        row["failed"] = row["client_error"] + row["server_error"]
        row["model"] = found["model"]
        if step:
            row["period"] = day_start(found["period"])
        if group:
            row["item"] = group.item(found)
        rows.append(row)
    return rows


def usage_rows(
    scope: Scope, period: Period, step: str | None, by: str | None = None
) -> list[dict[str, Any]]:
    """The FIGURES of the usage in `scope` and `period` per `step` long UTC time bucket
    (`period`, none without a step), model, and item of `GROUPS[by]` (`item`), from the raw rows
    and the aggregate. Several rows may share a bucket, model and item; sum them."""
    requests = Request.objects.filter(scope.requests, period.raw)
    rows = request_rows(requests, step, GROUPS[by].raw if by else None)
    if period.daily_runs:
        rows += daily_rows(DailyUsage.objects.filter(scope.daily, period.daily), step, by)
    return rows


def key_labels(items: Any) -> dict[Any, dict[str, Any]]:
    """The names of each key item of `usage_rows(..., by="key")`: `name`, `kind`, `owner_id`,
    `user_email`, `service_account_name`, `team_name` and `org_name`, and `token_id` for a key
    that exists; a deleted key has its copied labels and `deleted`."""
    ids = [item for item in items if isinstance(item, int)]
    labels: dict[Any, dict[str, Any]] = {
        key["token_id"]: key
        for key in Token.objects.filter(pk__in=ids).values(
            "name",
            "kind",
            token_id=F("id"),
            owner_id=F("user_id"),
            user_email=F("user__email"),
            service_account_name=F("service_account__name"),
            team_name=F("service_account__team__name"),
            org_name=Coalesce("service_account__team__org__name", "user__profile__org__name"),
        )
    }
    for item in items:
        if isinstance(item, DeletedKey):
            account = item.kind == Token.Kind.WORKSPACE
            labels[item] = {
                "name": item.name,
                "kind": item.kind,
                "user_email": item.user_email,
                "service_account_name": item.name if account else None,
                "team_name": item.team_name or None,
                "org_name": item.org_name or None,
                "deleted": True,
            }
    return labels
