from typing import ClassVar

from django.conf import settings
from django.db import models
from django.utils import timezone

from management.models.org import Org
from management.models.resource import Resource
from management.models.team import Team
from management.models.token import Token


class DailyUsage(models.Model):
    """The requests of one key and model on one UTC day, aggregated from `Request` rows (see
    `management.usage_aggregation`), which outlives them. The owner's labels are copied when
    the day is aggregated, so that a row keeps its meaning after its key, user, team or org is
    deleted. A row also points to its model's record, so that it still counts as a model's
    after the model is renamed or removed from the router config; a record with usage cannot
    be deleted."""

    STATUS_FIELDS = ("ok", "rate_limited", "client_error", "server_error")
    """The status counts, each of the requests that the `STATUSES` filter of its name matches.
    A request without a status code counts only in `requests`."""

    day = models.DateField(help_text="The UTC day of the requests")
    model = models.CharField(
        max_length=255, blank=True, default="", help_text="Model used in the requests"
    )
    resource = models.ForeignKey(
        Resource,
        null=True,
        on_delete=models.PROTECT,
        related_name="daily_usage",
        help_text="The record of the model that had this name when the day was aggregated; "
        "empty if the name was no model's",
    )

    requests = models.PositiveIntegerField(default=0, help_text="All requests")
    ok = models.PositiveIntegerField(default=0, help_text="Requests with a status below 400")
    rate_limited = models.PositiveIntegerField(default=0, help_text="Requests with status 429")
    client_error = models.PositiveIntegerField(
        default=0, help_text="Requests with a 4xx status other than 429"
    )
    server_error = models.PositiveIntegerField(default=0, help_text="Requests with a 5xx status")

    input_tokens = models.PositiveBigIntegerField(default=0)
    cached_input_tokens = models.PositiveBigIntegerField(default=0)
    output_tokens = models.PositiveBigIntegerField(default=0)
    reasoning_tokens = models.PositiveBigIntegerField(default=0)

    response_time_ms_sum = models.PositiveBigIntegerField(
        default=0, help_text="Sum of the response times that were recorded"
    )
    response_time_ms_count = models.PositiveIntegerField(
        default=0, help_text="Number of requests with a recorded response time"
    )
    last_request_at = models.DateTimeField(help_text="Timestamp of the latest request")

    # Indexed together with the day below.
    token = models.ForeignKey(
        Token, null=True, on_delete=models.SET_NULL, related_name="daily_usage", db_index=False
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        on_delete=models.SET_NULL,
        related_name="daily_usage",
        db_index=False,
        help_text="The key's user; for a service-account key, its creator",
    )
    team = models.ForeignKey(
        Team,
        null=True,
        on_delete=models.SET_NULL,
        related_name="daily_usage",
        db_index=False,
        help_text="The team of a service-account key",
    )
    org = models.ForeignKey(
        Org, null=True, on_delete=models.SET_NULL, related_name="daily_usage", db_index=False
    )

    token_name = models.CharField(max_length=255, blank=True, default="")
    token_kind = models.CharField(max_length=16, choices=Token.Kind.choices)
    user_email = models.CharField(max_length=254, blank=True, default="")
    team_name = models.CharField(max_length=255, blank=True, default="")
    org_name = models.CharField(max_length=255, blank=True, default="")

    class Meta:
        verbose_name_plural = "daily usage"
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["day", "token", "model"], name="daily_usage_unique")
        ]
        indexes: ClassVar[list[models.Index]] = [
            models.Index(fields=["token", "day"], name="daily_usage_token_day"),
            models.Index(fields=["user", "day"], name="daily_usage_user_day"),
            models.Index(fields=["team", "day"], name="daily_usage_team_day"),
            models.Index(fields=["org", "day"], name="daily_usage_org_day"),
        ]

    def __str__(self) -> str:
        return f"{self.day} {self.token_name} {self.model}"


class AggregatedDay(models.Model):
    """A UTC day whose requests are aggregated into `DailyUsage`; it is never aggregated again.

    `DailyUsage` rows cannot mark the day themselves: a day without requests has none, and
    USAGE_AGGREGATE_RETENTION_DAYS deletes them while the day stays aggregated."""

    day = models.DateField(unique=True)
    aggregated_at = models.DateTimeField(default=timezone.now)

    def __str__(self) -> str:
        return str(self.day)
