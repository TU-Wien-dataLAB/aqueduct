import dataclasses
from typing import TYPE_CHECKING

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import BooleanField, JSONField

if TYPE_CHECKING:
    from collections.abc import Iterable

# Physical maxima used to validate the hourly/daily limit multipliers: an hour has
# 60 minutes and a day has 1440 minutes (24 hours). A larger-window limit above
# these is unreachable because the per-minute cap already bounds usage.
MINUTES_PER_HOUR = 60
HOURS_PER_DAY = 24
MINUTES_PER_DAY = HOURS_PER_DAY * MINUTES_PER_HOUR


LIMIT_FIELDS = (
    "requests_per_minute",
    "input_tokens_per_minute",
    "output_tokens_per_minute",
    "hourly_limit_multiplier",
    "daily_limit_multiplier",
    "concurrent_requests_limit",
)
WINDOW_MULTIPLIERS = {"hour": "hourly_limit_multiplier", "day": "daily_limit_multiplier"}
METRICS = (  # (usage key, per-minute field) per metric, as the gateway counts them.
    ("req", "requests_per_minute"),
    ("in", "input_tokens_per_minute"),
    ("out", "output_tokens_per_minute"),
)


@dataclasses.dataclass(frozen=True)
class LimitSet:
    """Represents a resolved set of rate and concurrency limits.

    The per-minute limits are the primary caps. The hourly/daily limits are
    derived from the per-minute limits via ``hourly_limit_multiplier`` /
    ``daily_limit_multiplier`` ("how many minutes-worth of the per-minute rate
    the larger window allows"). A ``None`` per-minute limit implies a ``None``
    derived limit for that metric in every larger window.
    """

    concurrent_requests_limit: int = dataclasses.field(
        default_factory=lambda: settings.AQUEDUCT_DEFAULT_TOKEN_CONCURRENT_REQUESTS_LIMIT
    )
    requests_per_minute: int | None = None
    input_tokens_per_minute: int | None = None
    output_tokens_per_minute: int | None = None
    hourly_limit_multiplier: int | None = None
    daily_limit_multiplier: int | None = None

    # Add future limit fields here with default None

    sources: "dict[str, LimitMixin]" = dataclasses.field(
        default_factory=dict, compare=False, hash=False, repr=False
    )
    """The object that supplied each field; a field missing here has the system default."""

    @classmethod
    def from_objects(
        cls, specific_limiter: "LimitMixin", fallback_limiters: "Iterable[LimitMixin] | None" = None
    ) -> "LimitSet":
        """
        Creates a LimitSet by resolving limits from a specific limiter (like
        Token, Team or UserProfile) and the fallback limiter objects.

        The fallback objects should be related to the specific limiter, e.g. for
        a Token, the fallbacks can be [Team, Org] or [UserProfile, Org].
        Each field is resolved independently through the hierarchy
        (specific -> fallback -> next fallback -> ... -> default).

        Args:
            specific_limiter: The object with the primary limits (e.g., Token,
                Team, UserProfile).
            fallback_limiters: An ordered iterable of objects with the fallback
                limits (e.g. [Team, Org]).

        Returns:
            A LimitSet instance with the effectively resolved limits.
        """
        values: dict[str, int] = {}
        sources: dict[str, LimitMixin] = {}
        for field in LIMIT_FIELDS:
            for limiter in (specific_limiter, *(fallback_limiters or ())):
                value = getattr(limiter, field, None)
                if value is not None:
                    values[field], sources[field] = value, limiter
                    break
        # Note: the concurrency limit does not default to None!
        if not values.get("concurrent_requests_limit"):
            values["concurrent_requests_limit"] = (
                settings.AQUEDUCT_DEFAULT_TOKEN_CONCURRENT_REQUESTS_LIMIT
            )
            sources.pop("concurrent_requests_limit", None)
        return cls(**values, sources=sources)

    def _hourly_mult(self) -> int:
        return (
            settings.AQUEDUCT_HOURLY_LIMIT_MULTIPLIER
            if self.hourly_limit_multiplier is None
            else self.hourly_limit_multiplier
        )

    def _daily_mult(self) -> int:
        return (
            settings.AQUEDUCT_DAILY_LIMIT_MULTIPLIER
            if self.daily_limit_multiplier is None
            else self.daily_limit_multiplier
        )

    @staticmethod
    def _scaled(base: int | None, mult: int) -> int | None:
        return None if base is None else base * mult

    def windows(self) -> list[tuple[str, int, int | None, int | None, int | None]]:
        """Effective per-window rate limits.

        Returns a list of ``(name, window_seconds, rpm, input_tokens, output_tokens)``,
        finest window first (``min``, ``hour``, ``day``). Hour/day limits are derived
        from the per-minute limits via the resolved multipliers; a ``None`` per-minute
        limit yields a ``None`` derived limit for that metric.
        """
        h, d = self._hourly_mult(), self._daily_mult()
        return [
            (
                "min",
                60,
                self.requests_per_minute,
                self.input_tokens_per_minute,
                self.output_tokens_per_minute,
            ),
            (
                "hour",
                3600,
                self._scaled(self.requests_per_minute, h),
                self._scaled(self.input_tokens_per_minute, h),
                self._scaled(self.output_tokens_per_minute, h),
            ),
            (
                "day",
                86400,
                self._scaled(self.requests_per_minute, d),
                self._scaled(self.input_tokens_per_minute, d),
                self._scaled(self.output_tokens_per_minute, d),
            ),
        ]

    def source(self, *fields: str) -> list[dict[str, str | None]]:
        """Where a value made of ``fields`` comes from, most important first.

        Each source is ``{"kind": "token" | "team" | "userprofile" | "org" | "default",
        "name": ...}``. The first field is the value's own; a later field (a window
        multiplier) only adds its source when an object set it and it differs.
        """
        first, *rest = fields
        limiters = [self.sources.get(first)]
        limiters += [s for s in map(self.sources.get, rest) if s is not None]
        unique = [s for i, s in enumerate(limiters) if s not in limiters[:i]]
        return [
            {"kind": s._meta.model_name, "name": getattr(s, "name", "")}
            if s is not None
            else {"kind": "default", "name": ""}
            for s in unique
        ]

    def rows(
        self, usage: dict[str, dict[str, float]] | None = None, own: str | None = None
    ) -> list[dict[str, object]]:
        """The limits as the pages show them: a row per window, then concurrency.

        Each window row has ``window`` ("min"/"hour"/"day") and ``cells`` for
        requests, input tokens and output tokens, each ``{"limit", "source", "used"}``.
        The hour and day limits are the ones ``windows()`` derives, as the gateway
        enforces them, so their source adds the multiplier's when an object set it.
        ``source`` leaves out the kind ``own`` (the object the page is about) and is
        empty without a limit. ``used`` comes from ``usage``, as returned by
        ``gateway.rate_limiting.get_per_token_usage(...)[token_id]``, and is ``None``
        without it. The last row has ``window`` "concurrent" and a single cell; it is
        left out when the gateway doesn't enforce the token concurrency limit
        (``AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED`` off).
        """

        def cell(limit: int | None, fields: list[str], used: float | None) -> dict[str, object]:
            source = self.source(*fields) if limit is not None else []
            return {"limit": limit, "source": [s for s in source if s["kind"] != own], "used": used}

        rows: list[dict[str, object]] = []
        for name, _seconds, *limits in self.windows():
            extra = [WINDOW_MULTIPLIERS[name]] if name in WINDOW_MULTIPLIERS else []
            cells = [
                cell(limit, [field, *extra], usage[name][key] if usage else None)
                for (key, field), limit in zip(METRICS, limits, strict=True)
            ]
            rows.append({"window": name, "cells": cells})
        if settings.AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED:
            concurrent = cell(self.concurrent_requests_limit, ["concurrent_requests_limit"], None)
            rows.append({"window": "concurrent", "cells": [concurrent]})
        return rows

    def has_any_rate_limit(self) -> bool:
        """Returns True if any window has any non-None rate limit."""
        return any(
            rpm is not None or itpm is not None or otpm is not None
            for _name, _secs, rpm, itpm, otpm in self.windows()
        )


class LimitMixin(models.Model):
    """
    An abstract base model providing common usage limit fields.
    Set fields to `None` to indicate no specific limit at this level (use fallback).
    """

    requests_per_minute = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Maximum requests allowed per minute. Null means use fallback or no limit.",
    )
    input_tokens_per_minute = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Maximum input tokens allowed per minute. Null means use fallback or no limit.",
    )
    output_tokens_per_minute = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Maximum output tokens allowed per minute. Null means use fallback or no limit.",
    )
    hourly_limit_multiplier = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Hourly limit = per-minute limit x this. Null = fallback (default 60). "
        "Valid range 1-60 (an hour has 60 minutes). Lower = stricter sustained cap.",
    )
    daily_limit_multiplier = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Daily limit = per-minute limit x this. Null = fallback (default 1440). "
        "Valid range 1-1440 (a day has 1440 minutes). Lower = stricter sustained cap.",
    )
    concurrent_requests_limit = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Maximum parallel requests allowed. Null means use fallback or configured "
        "default.",
    )

    class Meta:
        abstract = True  # Important: Makes this a mixin, no DB table created

    def clean(self) -> None:
        """Validate the hourly/daily limit multipliers.

        Because the per-minute window is the tightest, the most a token can do in
        one hour is ``per_minute x 60`` and in one day ``per_minute x 1440``. A
        larger-window limit above that is unreachable and therefore meaningless, so
        the multipliers are bounded by the number of minutes in the window. The
        lower bound ``1`` rejects ``0`` (which would make the derived limit ``0`` and
        block every request).
        """
        super().clean()
        errors: dict[str, str] = {}
        if self.hourly_limit_multiplier is not None and not (
            1 <= self.hourly_limit_multiplier <= MINUTES_PER_HOUR
        ):
            errors["hourly_limit_multiplier"] = "Must be between 1 and 60 (an hour has 60 minutes)."
        if self.daily_limit_multiplier is not None and not (
            1 <= self.daily_limit_multiplier <= MINUTES_PER_DAY
        ):
            errors["daily_limit_multiplier"] = (
                "Must be between 1 and 1440 (a day has 1440 minutes)."
            )
        if (
            self.hourly_limit_multiplier is not None
            and self.daily_limit_multiplier is not None
            and self.daily_limit_multiplier > HOURS_PER_DAY * self.hourly_limit_multiplier
        ):
            errors["daily_limit_multiplier"] = (
                "Cannot exceed 24 x hourly_limit_multiplier (a day has 24 hours)."
            )
        if errors:
            raise ValidationError(errors)


class ModelExclusionMixin(models.Model):
    """
    An abstract base model providing a model exclusion list.
    Add Model names to the list to indicate which models should be excluded for the specific object.
    """

    excluded_models = JSONField(default=list, help_text="Models to exclude from the config.")

    merge_exclusion_lists = BooleanField(
        default=True,
        null=False,
        help_text="When enabled, this object's exclusion list will be combined with the exclusion "
        "list from its parent in the hierarchy (such as combining a User's and an Org's lists). "
        "Disable to use only this object's exclusions.",
    )

    class Meta:
        abstract = True  # Important: Makes this a mixin, no DB table created

    def add_excluded_model(self, model_name: str) -> None:
        if model_name not in self.excluded_models:
            self.excluded_models.append(model_name)
            self.save(update_fields=["excluded_models"])

    def remove_excluded_model(self, model_name: str) -> None:
        if model_name in self.excluded_models:
            self.excluded_models.remove(model_name)
            self.save(update_fields=["excluded_models"])


class MCPServerExclusionMixin(models.Model):
    """
    An abstract base model providing an MCP server exclusion list.
    Add MCP server names to the list to indicate which servers should be excluded.
    """

    excluded_mcp_servers = JSONField(
        default=list, help_text="MCP servers to exclude from the config."
    )

    merge_mcp_server_exclusion_lists = BooleanField(
        default=True,
        null=False,
        help_text="When enabled, this object's MCP server exclusion list will be combined "
        "with the exclusion list from its parent in the hierarchy "
        "(such as combining a User's and an Org's lists). "
        "Disable to use only this object's exclusions.",
    )

    class Meta:
        abstract = True  # Important: Makes this a mixin, no DB table created

    def add_excluded_mcp_server(self, server_name: str) -> None:
        if server_name not in self.excluded_mcp_servers:
            self.excluded_mcp_servers.append(server_name)
            self.save(update_fields=["excluded_mcp_servers"])

    def remove_excluded_mcp_server(self, server_name: str) -> None:
        if server_name in self.excluded_mcp_servers:
            self.excluded_mcp_servers.remove(server_name)
            self.save(update_fields=["excluded_mcp_servers"])
