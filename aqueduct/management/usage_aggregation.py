"""Rolls finished UTC days of `Request` rows up into `DailyUsage`, which outlives them."""

import logging
from datetime import UTC, date, datetime, time, timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import Count, Max, Min, Sum
from django.utils import timezone

from gateway.config import get_router_config
from management.models import (
    AggregatedDay,
    DailyUsage,
    Org,
    Request,
    Resource,
    ResourceKind,
    Team,
    Token,
)
from management.models.request import STATUSES

logger = logging.getLogger("aqueduct")

GRACE = timedelta(hours=2)
"""How long after its end a day counts as finished. The gateway inserts a request's row when
the request starts and fills in its status and tokens when it ends."""

FIGURES = {
    "n_requests": Count("id"),
    **{f"n_{name}": Count("id", filter=STATUSES[name]) for name in DailyUsage.STATUS_FIELDS},
    "sum_input_tokens": Sum("input_tokens", default=0),
    "sum_cached_input_tokens": Sum("cached_input_tokens", default=0),
    "sum_output_tokens": Sum("output_tokens", default=0),
    "sum_reasoning_tokens": Sum("reasoning_tokens", default=0),
    "sum_response_time_ms": Sum("response_time_ms", default=0),
    "n_response_times": Count("response_time_ms"),
    "last_timestamp": Max("timestamp"),
}
"""The figures of a day's requests of one key and model. The aliases differ from the
`Request` fields because an annotation may not shadow a field."""


def day_start(day: date) -> datetime:
    """The UTC midnight that starts `day`."""
    return datetime.combine(day, time.min, tzinfo=UTC)


def last_finished_day(now: datetime) -> date:
    """The latest UTC day that ended at least GRACE before `now`."""
    return (now - GRACE).astimezone(UTC).date() - timedelta(days=1)


def model_names() -> list[str]:
    """The names of the gateway's models: the router config's, then those of the models removed
    from it, whose records the startup sync keeps. A request's model may be any name a client
    sent; these are the names of models."""
    names = [model["model_name"] for model in get_router_config().get("model_list", [])]
    removed = Resource.objects.filter(kind=ResourceKind.MODEL, in_config=False)
    return list(dict.fromkeys([*names, *removed.values_list("name", flat=True)]))


def model_records() -> dict[str, int]:
    """The id of the record of each model name. Of two models of one name, the one in the
    router config counts, then the newer record."""
    records = Resource.objects.filter(kind=ResourceKind.MODEL).order_by("in_config", "pk")
    return dict(records.values_list("name", "pk"))


def aggregate_usage(now: datetime | None = None) -> list[date]:
    """Aggregate every finished UTC day that is not aggregated yet, from the first aggregated
    day or the day of the oldest request on, whichever is earlier, and return the days
    aggregated. Days without requests are marked as aggregated too, also when no request is
    left at all, so that no day stays unmarked after a time without requests. A day that fails
    is logged and left for the next run."""
    now = now or timezone.now()
    first_request = Request.objects.aggregate(first=Min("timestamp"))["first"]
    first_marked = AggregatedDay.objects.aggregate(first=Min("day"))["first"]
    starts = [first_marked] if first_marked else []
    if first_request:
        starts.append(first_request.astimezone(UTC).date())
    if not starts:
        return []
    start, end = min(starts), last_finished_day(now)
    done = set(AggregatedDay.objects.filter(day__range=(start, end)).values_list("day", flat=True))
    aggregated = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        if day in done:
            continue
        try:
            rows = aggregate_day(day)
        except Exception:
            logger.exception("Failed to aggregate the usage of %s", day)
            continue
        logger.info("Aggregated the usage of %s into %s rows", day, rows)
        aggregated.append(day)
    return aggregated


def aggregate_day(day: date) -> int:
    """Replace the `DailyUsage` rows of `day` with its requests' figures per key and model,
    mark the day as aggregated, and return the number of rows. Each row copies its owner's
    labels as they are now, and points to the record of the model that has its name now."""
    start = day_start(day)
    groups = list(
        Request.objects.filter(timestamp__gte=start, timestamp__lt=start + timedelta(days=1))
        .values("token_id", "model")
        .annotate(**FIGURES)
        .order_by()
    )
    tokens = Token.objects.select_related("user__profile__org", "service_account__team__org")
    owners = tokens.in_bulk({group["token_id"] for group in groups})
    records = model_records()
    rows = [
        DailyUsage(
            day=day,
            model=group["model"],
            resource_id=records.get(group["model"]),
            requests=group["n_requests"],
            **{name: group[f"n_{name}"] for name in DailyUsage.STATUS_FIELDS},
            input_tokens=group["sum_input_tokens"],
            cached_input_tokens=group["sum_cached_input_tokens"],
            output_tokens=group["sum_output_tokens"],
            reasoning_tokens=group["sum_reasoning_tokens"],
            response_time_ms_sum=group["sum_response_time_ms"],
            response_time_ms_count=group["n_response_times"],
            last_request_at=group["last_timestamp"],
            **ownership(owners[group["token_id"]]),
        )
        for group in groups
    ]
    with transaction.atomic():
        DailyUsage.objects.filter(day=day).delete()
        DailyUsage.objects.bulk_create(rows)
        AggregatedDay.objects.create(day=day)
    return len(rows)


def ownership(token: Token) -> dict[str, object]:
    """The owner fields of `token`'s rows: a service-account key belongs to its team and the
    team's org, a personal key to its user and the user's org (as in
    `Token._get_obj_hierarchy`). Both record the key's user, who created a service-account
    key."""
    user, account = token.user, token.service_account
    team: Team | None
    org: Org | None
    if account is not None:
        team, org = account.team, account.team.org
    else:
        profile = getattr(user, "profile", None)
        team, org = None, profile.org if profile else None
    return {
        "token": token,
        "user": user,
        "team": team,
        "org": org,
        "token_name": token.name,
        "token_kind": token.kind,
        "user_email": user.email,
        "team_name": team.name if team else "",
        "org_name": org.name if org else "",
    }


def delete_old_daily_usage(now: datetime | None = None) -> int:
    """Delete the `DailyUsage` rows of days more than USAGE_AGGREGATE_RETENTION_DAYS before
    `now`, if that is set, and return their number. The days stay marked as aggregated."""
    days = settings.USAGE_AGGREGATE_RETENTION_DAYS
    if days is None:
        return 0
    now = now or timezone.now()
    cutoff = now.astimezone(UTC).date() - timedelta(days=days)
    deleted, _ = DailyUsage.objects.filter(day__lt=cutoff).delete()
    logger.info("Deleted %s daily usage rows older than %s days (before %s)", deleted, days, cutoff)
    return deleted
