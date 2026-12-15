import csv
import datetime as dt
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from django.conf import settings
from django.contrib.humanize.templatetags.humanize import intcomma
from django.db.models import F, Q, QuerySet
from django.http import HttpRequest, HttpResponse
from django.urls import reverse
from django.utils import timezone
from django.utils.formats import date_format
from django.utils.http import urlencode
from django.utils.translation import gettext, ngettext
from django.utils.translation import gettext_lazy as _
from django.views.generic import TemplateView

from gateway.config import get_router_config
from management import usage_data
from management.models import Org, Request, Token
from management.templatetags.ui import compact, percent
from management.usage_data import (
    DAILY_STEPS,
    FIGURES,
    NOT_SPLIT,
    TOTALS,
    DeletedOrg,
    Period,
    Scope,
    key_labels,
    request_rows,
    utc_midnight,
)
from management.views.base import BaseAqueductView
from management.views.requests import SPANS

STEPS: dict[str, tuple[timedelta | None, str, str, str]] = {
    "minute": (timedelta(minutes=1), "H:i", _("Tokens per minute"), _("Requests per minute")),
    "hour": (timedelta(hours=1), "H:00", _("Tokens per hour"), _("Requests per hour")),
    "day": (timedelta(days=1), "j M", _("Tokens per day"), _("Requests per day")),
    # Months differ in length.
    "month": (None, "M", _("Tokens per month"), _("Requests per month")),
}
"""Each time bucket's length, its label format and the chart titles."""
SPAN_STEPS = {"1h": "minute", "1d": "hour", "1w": "day", "1m": "day"}
"""The time bucket of each time frame; the Requests log's SPANS give the time frames' lengths.
Time frames in days start at UTC midnight."""
CALENDAR_SPANS = {
    "this-month": _("This month"),
    "last-month": _("Last month"),
    "this-year": _("This year"),
    "last-year": _("Last year"),
}
"""The calendar time frames, in UTC, which the Requests log does not know."""
CSV_COLUMNS = (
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
)
"""The columns of the usage export, a row per key and model."""
CSV_FIGURES = (
    "requests",
    "ok",
    "rate_limited",
    "client_error",
    "server_error",
    "input",
    "cached",
    "output",
    "reasoning",
)
"""The FIGURES in the export's columns, before the average response time."""
STATUS_ROWS = (
    ("ok", _("OK"), "2xx, 3xx", "ok", "st-ok"),
    ("rate_limited", _("Rate-limited"), "429", "warning", "st-warn"),
    ("client_error", _("Client error"), "4xx", "off", "st-off"),
    ("server_error", _("Server error"), "5xx", "failed", "st-err"),
)
AXIS_LABELS, SPARK_BARS, TOP_ROWS, FAILED_ALERT_PERCENT = 8, 12, 10, 2


def _is_id(value: str) -> bool:
    """ASCII digits only: `str.isdigit()` also accepts characters like "²" that `int()` rejects."""
    return value.isascii() and value.isdigit()


def _with_shares(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add each row's tokens, new input, and whether its failures deserve a red flag."""
    for row in rows:
        row["tokens"] = row["input"] + row["output"]
        row["new_input"] = max(row["input"] - row["cached"], 0)
        row["failing"] = 100 * row["failed"] > FAILED_ALERT_PERCENT * row["requests"]
    return rows


def show_tokens(count: float) -> str:
    return ngettext("%(count)s token", "%(count)s tokens", count) % {"count": compact(count)}


def show_requests(count: float) -> str:
    return ngettext("%(count)s request", "%(count)s requests", count) % {"count": intcomma(count)}


def _bars(
    groups: list[tuple[str, Any]],
    parts_of: Callable[[Any], tuple[tuple[str, str, float], ...]],
    show: Callable[[float], str],
) -> tuple[list[dict[str, Any]], float]:
    """A bar per labelled group of figures, stacked from its (CSS class, name, amount) parts,
    scaled to the tallest bar; and the tallest bar's amount."""
    parts = [parts_of(figures) for _, figures in groups]
    sums = [sum(amount for *_, amount in each) for each in parts]
    top = max(sums, default=0)
    bars = [
        {
            "heading": heading,
            "text": show(total),
            "height": round(100 * total / top) if top else 0,
            "segments": [(css, round(100 * n / top)) for css, _, n in each if n],
            "parts": [(css, name, intcomma(n)) for css, name, n in each] if total else [],
        }
        for (heading, _), each, total in zip(groups, parts, sums, strict=True)
    ]
    return bars, top


def spark(points: list[tuple[str, float]], show: Callable[[float], str]) -> list[dict[str, Any]]:
    """A small bar chart for _spark.html: a bar per (heading, amount), scaled to the largest."""
    return _bars(points, lambda amount: (("i", "", amount),), show)[0]


def usage_rows(reqs: QuerySet[Request], step: str, by: str | None = None) -> list[dict[str, Any]]:
    """The FIGURES of the requests per `step` long time bucket (`period`), model, and the
    request field `by` (`item`), in one pass, from raw rows only. The Usage page reads the
    daily aggregate too, with `usage_data.usage_rows`, which returns rows of this shape."""
    return request_rows(reqs, step, F(by) if by else None)


def _grouped(rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], Any]) -> dict[Any, list]:
    """The rows per `key(row)`, in the order the keys first appear."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return groups


def _sum(rows: list[dict[str, Any]], names: Iterable[str] = TOTALS) -> dict[str, Any]:
    """The figures `names` of all `rows` together."""
    return {name: sum(row[name] for row in rows) for name in names}


def usage_series(
    rows: list[dict[str, Any]], step: str, start: dt.datetime, end: dt.datetime
) -> list[dict[str, Any]]:
    """The figures of each `step` long time bucket from `start` to `end`, summed from
    `usage_rows` of the same step and labelled for the charts. Buckets start at whole minutes,
    hours, days or months in UTC, as the database cuts them."""
    found = {
        bucket: _sum(group)
        for bucket, group in _grouped(rows, lambda row: int(row["period"].timestamp())).items()
    }
    return _with_shares(
        [
            {
                **found.get(int(bucket.timestamp()), dict.fromkeys(TOTALS, 0)),
                "label": date_format(timezone.localtime(bucket), STEPS[step][1]),
            }
            for bucket in bucket_starts(step, start, end)
        ]
    )


def bucket_starts(step: str, start: dt.datetime, end: dt.datetime) -> list[dt.datetime]:
    """The starts of the `step` long UTC time buckets from the one of `start` to the one of
    the last moment before `end`."""
    last = end - timedelta(microseconds=1)
    length = STEPS[step][0]
    if length is None:  # months
        month = utc_midnight(start).replace(day=1)
        starts = []
        while month <= last:
            starts.append(month)
            month = (month + timedelta(days=31)).replace(day=1)
        return starts
    seconds = int(length.total_seconds())
    first, final = (int(moment.timestamp()) // seconds * seconds for moment in (start, last))
    return [
        dt.datetime.fromtimestamp(bucket, dt.UTC) for bucket in range(first, final + 1, seconds)
    ]


def usage_charts(rows: list[dict[str, Any]], step: str) -> dict[str, Any]:
    """The tokens and the requests chart, a stacked column per time bucket, and their axis."""
    groups = [(row["label"], row) for row in rows]
    tokens, most_tokens = _bars(
        groups,
        lambda row: (
            ("c", gettext("From cache"), row["cached"]),
            ("n", gettext("New input"), row["new_input"]),
            ("o", gettext("Output"), row["output"]),
        ),
        show_tokens,
    )
    requests, most_requests = _bars(
        groups,
        lambda row: (
            ("i", gettext("OK"), row["ok"]),
            ("r", gettext("Rate-limited"), row["rate_limited"]),
            ("f", gettext("Failed"), row["failed"]),
        ),
        show_requests,
    )
    every = math.ceil(len(rows) / AXIS_LABELS) or 1
    return {
        "empty": not most_requests,
        "columns": len(rows),
        "axis": [
            {"label": row["label"], "column": index + 1, "span": min(every, len(rows) - index)}
            for index, row in enumerate(rows)
            if index % every == 0
        ],
        "metrics": [
            ("tokens", STEPS[step][2], show_tokens(most_tokens), tokens),
            ("requests", STEPS[step][3], show_requests(most_requests), requests),
        ],
    }


def model_rows(usage: list[dict[str, Any]], link: Callable[[str], str]) -> list[dict[str, Any]]:
    """Each model's figures of `usage_rows`, most tokens first, with its type, share of tokens,
    average response time and log link."""
    # LiteLLM treats a model without a mode as chat.
    modes = {
        m["model_name"]: (m.get("model_info") or {}).get("mode") or "chat"
        for m in get_router_config().get("model_list", [])
    }
    rows = []
    for model, group in _grouped(usage, lambda row: row["model"]).items():
        figures = _sum(group, FIGURES)
        response_ms, responses = figures.pop("response_ms"), figures.pop("responses")
        average = response_ms / responses if responses else None
        rows.append({"model": model, **figures, "avg_ms": average})
    rows = _with_shares(rows)
    tokens = sum(row["tokens"] for row in rows)
    for row in rows:
        row["mode"], row["log_url"] = modes.get(row["model"]), link(row["model"])
        row["share"] = percent(row["tokens"], tokens) if row["tokens"] else "—"
    return sorted(rows, key=lambda row: (-row["tokens"], -row["requests"], row["model"]))


def calendar_range(span: str, now: dt.datetime) -> tuple[dt.datetime, dt.datetime, str]:
    """The start, end and time bucket of the calendar time frame `span` at `now`, in UTC: this
    month or year until now, or the whole last one."""
    month = utc_midnight(now).replace(day=1)
    year = month.replace(month=1)
    if span == "this-month":
        return month, now, "day"
    if span == "last-month":
        return (month - timedelta(days=1)).replace(day=1), month, "day"
    if span == "this-year":
        return year, now, "month"
    return year.replace(year=year.year - 1), year, "month"


def _csv_text(value: str) -> str:
    """`value` safe in a spreadsheet: a leading quote keeps it from being read as a formula."""
    return f"'{value}" if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


@dataclass(frozen=True)
class UsageSelection:
    """What the Usage page and its export show: the usage in `scope` (the viewer's, of the
    router's models) and `period`, in `step` long time buckets, of the selected key and model
    if any."""

    now: dt.datetime
    selected_org: Org | None
    selected_token: Token | None
    selected_model: str
    allowed_models: list[str]
    selected_span: str
    step: str
    period: Period
    widened: bool
    scope: Scope
    custom_start: str
    custom_end: str
    custom_error: str | None


class UsageDashboardView(BaseAqueductView, TemplateView):
    """
    Usage dashboard page: switch between all orgs (global) and per-org token usage.
    """

    template_name = "management/usage.html"

    def select(self) -> UsageSelection:
        """The org, scope, time frame and filters that the query parameters select."""
        profile = self.profile
        selected_org = self._get_selected_org(profile.is_admin())

        # Global admins see all usage; org admins see all for the selected org; standard
        # users see only their own keys or the service accounts of teams they belong to.
        if selected_org is None:
            scope = Scope.everything()
        elif profile.is_org_admin(selected_org):
            scope = Scope.org(selected_org)
        else:
            scope = Scope.member(profile, self.get_teams_for_user())

        # Only include requests for models configured in the router
        router_models = get_router_config().get("model_list", [])
        allowed_models = [m["model_name"] for m in router_models]
        scope &= Q(model__in=allowed_models)

        # Time frame selection: a rolling or calendar time frame, or a custom range. Time
        # frames in days start at UTC midnight, so their first day counts in full.
        now = timezone.now()
        custom_start_str = self.request.GET.get("start", "")
        custom_end_str = self.request.GET.get("end", "")
        custom_start, custom_end, custom_error = self._parse_custom_range(
            custom_start_str, custom_end_str, now
        )
        selected_span = self.request.GET.get("span", "")
        widened = False
        if custom_start and custom_end:
            selected_span, start_time, end_time = "custom", custom_start, custom_end
            length = end_time - start_time
            step = (
                "minute"
                if length <= timedelta(hours=2)
                else "hour"
                if length <= timedelta(days=2)
                else "day"
            )
            if step == "day":
                # Whole UTC days: an end within a day covers the day, up to now.
                start_time = utc_midnight(start_time)
                if end_time > utc_midnight(end_time):
                    end_time = min(utc_midnight(end_time) + timedelta(days=1), now)
                widened = (start_time, end_time) != (custom_start, custom_end)
        elif selected_span in CALENDAR_SPANS:
            start_time, end_time, step = calendar_range(selected_span, now)
        else:
            selected_span = selected_span if selected_span in SPAN_STEPS else "1d"
            start_time, end_time = now - SPANS[selected_span], now
            step = SPAN_STEPS[selected_span]
            if step == "day":
                start_time = utc_midnight(start_time)

        # Optional token and model selection: filter to a single token or model if provided
        selected_token = self._get_selected_token(selected_org)
        selected_model = self.request.GET.get("model", "")
        if selected_model not in allowed_models:
            selected_model = ""
        return UsageSelection(
            now=now,
            selected_org=selected_org,
            selected_token=selected_token,
            selected_model=selected_model,
            allowed_models=allowed_models,
            selected_span=selected_span,
            step=step,
            period=Period.of(start_time, end_time, now, daily=step in DAILY_STEPS),
            widened=widened,
            scope=scope,
            custom_start=custom_start_str,
            custom_end=custom_end_str,
            custom_error=custom_error,
        )

    @staticmethod
    def filtered(selection: UsageSelection) -> Scope:
        """The selection's scope under its key and model filters."""
        scope = selection.scope
        if selection.selected_token is not None:
            scope &= Q(token=selection.selected_token)
        if selection.selected_model:
            scope &= Q(model=selection.selected_model)
        return scope

    def get_context_data(self, **kwargs) -> dict[str, object]:
        context = super().get_context_data(**kwargs)
        profile = self.profile
        is_global_admin = profile.is_admin() if profile else False

        # Organization selection: 'all' for global, or org id
        orgs = Org.objects.all() if is_global_admin else Org.objects.filter(pk=profile.org_id)

        selection = self.select()
        selected_org, selected_token = selection.selected_org, selection.selected_token
        selected_span, step, period = selection.selected_span, selection.step, selection.period
        now, start_time, end_time = selection.now, period.start, period.end

        # The keys to pick from: those of the org the viewer may open that sent requests. Every
        # request of such a key is in scope, so each key looks for one request of its own in
        # the (token, timestamp) index, where a join to the requests in scope reads them all.
        keys = (
            profile.visible_tokens(selected_org)
            .filter(period.used(Scope.everything() & Q(model__in=selection.allowed_models)))
            .order_by("name")
            if selected_org is not None
            else Token.objects.none()
        )

        # One pass over each source, per time bucket, model, and what the top table lists:
        # orgs for all orgs, else keys, or a picked key's user IDs
        by = "org" if selected_org is None else "key" if selected_token is None else "user_id"
        rows = usage_data.usage_rows(self.filtered(selection), period, step, by)
        totals = _with_shares([_sum(rows)])[0]
        series = usage_series(rows, step, start_time, end_time)
        limit = 100 if self.request.GET.get("rows") == "all" else TOP_ROWS
        top_items = _with_shares(self._top_items(rows, selected_org, selected_token)[: limit + 1])
        openable = set(
            profile.visible_tokens()
            .filter(pk__in=[item["token_id"] for item in top_items if "token_id" in item])
            .values_list("pk", flat=True)
        )

        # Links into the Requests log under the same filters
        log_filters = {
            "span": selected_span if selected_span in SPANS else None,
            "key": selected_token.pk if selected_token else None,
            "model": selection.selected_model,
        }

        def log_url(**params: str) -> str:
            query = {name: v for name, v in {**log_filters, **params}.items() if v}
            return f"{reverse('requests')}?{urlencode(query)}"

        # Retention warning: time frames in days read old days from the daily aggregate, which
        # is kept for USAGE_AGGREGATE_RETENTION_DAYS if that is set; minutes and hours read the
        # requests, which are kept for REQUEST_RETENTION_DAYS.
        if step in DAILY_STEPS:
            retention_days = settings.USAGE_AGGREGATE_RETENTION_DAYS
            kept_since = now.astimezone(dt.UTC).date() - timedelta(days=retention_days or 0)
            first_day = start_time.astimezone(dt.UTC).date()
            past_retention = retention_days is not None and first_day < kept_since
            retention_warning = "usage" if past_retention else None
        else:
            retention_days = getattr(settings, "REQUEST_RETENTION_DAYS", 7)
            retention_warning = "requests" if (now - start_time).days > retention_days else None

        context.update(
            {
                "title": "Usage",
                "is_global_admin": is_global_admin,
                "orgs": orgs,
                "selected_org": selected_org,
                "selected_token": selected_token,
                "selected_model": selection.selected_model,
                "keys": keys,
                "model_names": selection.allowed_models,
                "spans": [
                    ("1h", _("1 hour")),
                    ("1d", _("24 hours")),
                    ("1w", _("7 days")),
                    ("1m", _("30 days")),
                ],
                "calendar_spans": list(CALENDAR_SPANS.items()),
                "selected_calendar": CALENDAR_SPANS.get(selected_span),
                "selected_span": selected_span,
                "range_start": start_time,
                "range_end": end_time,
                "range_label": self._range_label(selection),
                "range_widened": selection.widened,
                "totals": totals,
                "total_requests": totals["requests"],
                "kpis": self._kpis(series, totals),
                "charts": usage_charts(series, step),
                "statuses": [
                    {
                        "label": label,
                        "codes": codes,
                        "icon": icon,
                        "tone": tone,
                        "count": totals[value],
                        "share": percent(totals[value], totals["requests"]),
                        "url": log_url(status=value),
                    }
                    for value, label, codes, icon, tone in STATUS_ROWS
                ],
                "log_url": log_url(),
                "per_model": model_rows(rows, lambda model: log_url(model=model)),
                "top_items": top_items[:limit],
                "more_items": len(top_items) > limit,
                "items_busiest": max((item["tokens"] for item in top_items), default=0),
                "openable": openable,
                "retention_warning": retention_warning,
                "retention_days": int(retention_days or 0),
                "custom_start": selection.custom_start,
                "custom_end": selection.custom_end,
                "custom_error": selection.custom_error,
                "now_utc_iso": now.strftime("%Y-%m-%dT%H:%M"),
            }
        )
        return context

    @staticmethod
    def _range_label(selection: UsageSelection) -> str:
        """The dates a time frame in days covers, or the times of a custom range in minutes or
        hours, in UTC; nothing for the rolling hour and 24 hours."""
        start, end = selection.period.start, selection.period.end
        if selection.step in DAILY_STEPS:
            last = end - timedelta(microseconds=1)
            first, final = (date_format(m.astimezone(dt.UTC), "j M Y") for m in (start, last))
        elif selection.selected_span == "custom":
            first, final = (date_format(m.astimezone(dt.UTC), "j M Y H:i") for m in (start, end))
        else:
            return ""
        return gettext("%(start)s to %(end)s") % {"start": first, "end": final}

    def _get_selected_org(self, is_global_admin: bool) -> Org | None:
        """Optional org selection based on the query param and user permissions"""
        sel = self.request.GET.get("org")
        if sel == "all" and is_global_admin:
            selected_org = None
        else:
            try:
                selected_org = (
                    Org.objects.get(pk=int(sel))
                    if sel and _is_id(sel) and is_global_admin
                    else self.org
                )
            except Org.DoesNotExist:
                selected_org = self.org
        return selected_org

    @staticmethod
    def _validate_custom_range(
        start: dt.datetime | None, end: dt.datetime | None, now: dt.datetime
    ) -> str | None:
        """Return the first validation error for a custom range, or ``None``."""
        if not (start and end):
            return None
        if end > now:
            return "End time is in the future."
        if start >= end:
            return "Start must be before end."
        if (end - start) < timedelta(minutes=1):
            return "Range must be at least 1 minute."
        return None

    def _parse_custom_range(
        self, start_str: str, end_str: str, now: dt.datetime
    ) -> tuple[dt.datetime | None, dt.datetime | None, str | None]:
        """Parse and validate the optional custom start/end query params.

        Returns ``(start, end, error)``:
            - ``start`` / ``end`` are timezone-aware datetimes in UTC, or ``None``
              if missing or invalid.
            - ``error`` is a human-readable message describing the first
              validation problem found, or ``None`` when the range is valid.
        """
        if not start_str and not end_str:
            return None, None, None
        try:
            start = dt.datetime.fromisoformat(start_str) if start_str else None
            end = dt.datetime.fromisoformat(end_str) if end_str else None
        except (ValueError, TypeError):
            return None, None, "Invalid date format."
        if start is not None and timezone.is_naive(start):
            start = timezone.make_aware(start, dt.UTC)
        if end is not None and timezone.is_naive(end):
            end = timezone.make_aware(end, dt.UTC)
        return start, end, self._validate_custom_range(start, end, now)

    def _get_selected_token(self, selected_org: Org | None) -> Token | None:
        """Optional token selection based on the query param and user permissions"""
        token_param = self.request.GET.get("token")
        if not (token_param and _is_id(token_param)):
            return None
        # A key the viewer may not see counts as not selected.
        return self.profile.visible_tokens(selected_org).filter(pk=int(token_param)).first()

    @staticmethod
    def _kpis(rows: list[dict[str, Any]], totals: dict[str, Any]) -> list[dict[str, Any]]:
        """The four stat cards, each with a bar chart of at most `SPARK_BARS` bars."""
        size = math.ceil(len(rows) / SPARK_BARS) or 1
        slots = []
        for start in range(0, len(rows), size):
            group = rows[start : start + size]
            first, last = group[0]["label"], group[-1]["label"]
            between = gettext("%(first)s to %(last)s") % {"first": first, "last": last}
            figures = {name: sum(row[name] for row in group) for name in TOTALS}
            figures["failed_share"] = (
                100 * figures["failed"] / figures["requests"] if figures["requests"] else 0
            )
            slots.append((first if first == last else between, figures))

        def card(
            label: str, value: str, note: str, field: str, show: Callable[[float], str]
        ) -> dict[str, Any]:
            bars = spark([(heading, figures[field]) for heading, figures in slots], show)
            return {"label": label, "value": value, "note": note, "spark": bars}

        share = percent(totals["cached"], totals["input"])
        return [
            card(gettext("Requests"), intcomma(totals["requests"]), "", "requests", show_requests),
            card(
                gettext("Input tokens"),
                compact(totals["input"]),
                gettext("%(share)s from cache") % {"share": share} if totals["input"] else "",
                "input",
                show_tokens,
            ),
            card(
                gettext("Output tokens"),
                compact(totals["output"]),
                gettext("%(count)s reasoning") % {"count": compact(totals["reasoning"])}
                if totals["reasoning"]
                else "",
                "output",
                show_tokens,
            ),
            card(
                gettext("Failed"),
                percent(totals["failed"], totals["requests"]),
                ngettext("%(count)s rate-limited", "%(count)s rate-limited", totals["rate_limited"])
                % {"count": intcomma(totals["rate_limited"])},
                "failed_share",
                lambda v: gettext("%(share)s failed") % {"share": f"{round(v)}%"},
            ),
        ]

    @staticmethod
    def _top_items(
        rows: list[dict[str, Any]], selected_org: Org | None, selected_token: Token | None
    ) -> list[dict[str, Any]]:
        """The figures of each `item` of `usage_rows`, most tokens first, with its names."""
        items = _grouped(rows, lambda row: row["item"])
        labels: dict[Any, dict[str, Any]]
        if selected_org is None:
            # Top orgs, for global admins. A service account key counts for its team's org.
            # The aggregate keeps the name of a deleted org.
            ids = [item for item in items if isinstance(item, int)]
            names = dict(Org.objects.filter(pk__in=ids).values_list("pk", "name"))
            labels = {
                item: {"name": item.name, "deleted": True}
                if isinstance(item, DeletedOrg)
                else {"name": names.get(item), "org_id": item}
                for item in items
            }
        elif selected_token is None:
            # Top keys of the selected org, also deleted ones, under their copied names
            labels = key_labels(items)
        else:
            # Top user IDs of the selected key; the aggregate does not split by them.
            labels = {
                user_id: {"name": selected_token.name, "not_split": True}
                if user_id is NOT_SPLIT
                else {"name": selected_token.name, "user_id": user_id}
                for user_id in items
            }
        top = []
        for item, group in items.items():
            figures = _sum(group)
            top.append(
                # A key deleted since the pass has no labels.
                {
                    **labels.get(item, {}),
                    **figures,
                    "total_sum": figures["input"] + figures["output"],
                }
            )
        return sorted(top, key=lambda row: (-row["total_sum"], -row["requests"]))


class UsageExportView(UsageDashboardView):
    """The Usage page's usage as CSV, a row per key and model, under the page's org, time
    frame, key and model selection and permissions."""

    def get(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        selection = self.select()
        rows = usage_data.usage_rows(self.filtered(selection), selection.period, None, "key")
        groups = _grouped(rows, lambda row: (row["item"], row["model"]))
        labels = key_labels({item for item, _ in groups})
        records = []
        for (item, model), group in groups.items():
            figures = _sum(group, FIGURES)
            key = labels.get(item, {})  # A key deleted since the pass has no labels.
            names = [
                key.get(name) or ""
                for name in ("org_name", "team_name", "user_email", "name", "kind")
            ]
            average = (
                figures["response_ms"] / figures["responses"] if figures["responses"] else None
            )
            records.append(
                [
                    *(_csv_text(str(name)) for name in names),
                    _csv_text(model),
                    *(figures[name] for name in CSV_FIGURES),
                    "" if average is None else round(average),
                ]
            )
        records.sort(key=lambda record: record[:6])

        period = selection.period
        if selection.step in DAILY_STEPS:
            last = period.end - timedelta(microseconds=1)
            bounds = (
                moment.astimezone(dt.UTC).strftime("%Y-%m-%d") for moment in (period.start, last)
            )
        else:
            bounds = (
                moment.astimezone(dt.UTC).strftime("%Y-%m-%dT%H%M")
                for moment in (period.start, period.end)
            )
        response = HttpResponse(content_type="text/csv; charset=utf-8")
        response["Content-Disposition"] = 'attachment; filename="usage-{}-to-{}.csv"'.format(
            *bounds
        )
        writer = csv.writer(response)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(records)
        return response
