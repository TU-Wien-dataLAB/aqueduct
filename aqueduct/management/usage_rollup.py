"""Rolls finished UTC days of `Request` rows up into `DailyUsage`, which outlives them."""

import logging
from datetime import UTC, date, datetime, time, timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import Count, Max, Min, Sum
from django.utils import timezone

from management.models import DailyUsage, Org, Request, RolledUpDay, Team, Token, TokenKind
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


def roll_up_usage(now: datetime | None = None) -> list[date]:
    """Roll up every finished UTC day that is not rolled up yet, from the day of the oldest
    request on, and return the days rolled up. Days without requests are marked as rolled up
    too. A day that fails is logged and left for the next run."""
    now = now or timezone.now()
    first = Request.objects.aggregate(first=Min("timestamp"))["first"]
    if first is None:
        return []
    start, end = first.astimezone(UTC).date(), last_finished_day(now)
    done = set(RolledUpDay.objects.filter(day__range=(start, end)).values_list("day", flat=True))
    rolled_up = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        if day in done:
            continue
        try:
            rows = roll_up_day(day)
        except Exception:
            logger.exception("Failed to roll up the usage of %s", day)
            continue
        logger.info("Rolled up the usage of %s into %s rows", day, rows)
        rolled_up.append(day)
    return rolled_up


def roll_up_day(day: date) -> int:
    """Replace the `DailyUsage` rows of `day` with its requests' figures per key and model,
    mark the day as rolled up, and return the number of rows."""
    start = day_start(day)
    groups = list(
        Request.objects.filter(timestamp__gte=start, timestamp__lt=start + timedelta(days=1))
        .values("token_id", "model")
        .annotate(**FIGURES)
        .order_by()
    )
    tokens = Token.objects.select_related("user__profile__org", "service_account__team__org")
    owners = tokens.in_bulk({group["token_id"] for group in groups})
    rows = [
        DailyUsage(
            day=day,
            model=group["model"],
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
        RolledUpDay.objects.create(day=day)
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
        team, org, kind = account.team, account.team.org, TokenKind.SERVICE_ACCOUNT
    else:
        profile = getattr(user, "profile", None)
        team, org, kind = None, profile.org if profile else None, TokenKind.PERSONAL
    return {
        "token": token,
        "user": user,
        "team": team,
        "org": org,
        "token_name": token.name,
        "token_kind": kind,
        "user_email": user.email,
        "team_name": team.name if team else "",
        "org_name": org.name if org else "",
    }


def delete_old_daily_usage(now: datetime | None = None) -> int:
    """Delete the `DailyUsage` rows of days more than USAGE_AGGREGATE_RETENTION_DAYS before
    `now`, if that is set, and return their number. The days stay marked as rolled up."""
    days = settings.USAGE_AGGREGATE_RETENTION_DAYS
    if days is None:
        return 0
    now = now or timezone.now()
    cutoff = now.astimezone(UTC).date() - timedelta(days=days)
    deleted, _ = DailyUsage.objects.filter(day__lt=cutoff).delete()
    logger.info("Deleted %s daily usage rows older than %s days (before %s)", deleted, days, cutoff)
    return deleted
