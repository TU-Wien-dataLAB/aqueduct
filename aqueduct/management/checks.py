from collections.abc import Sequence
from typing import Any

from django.apps import AppConfig
from django.conf import settings
from django.core.checks import CheckMessage, Error

MIN_REQUEST_RETENTION_DAYS = 3


def check_request_retention(
    app_configs: Sequence[AppConfig] | None, **kwargs: Any
) -> list[CheckMessage]:
    """Requests must outlive the days that reports read from them and the daily aggregation."""
    days = settings.REQUEST_RETENTION_DAYS
    if days >= MIN_REQUEST_RETENTION_DAYS:
        return []
    return [
        Error(
            f"REQUEST_RETENTION_DAYS is {days:g}, but must be at least "
            f"{MIN_REQUEST_RETENTION_DAYS}.",
            hint="Reports read the raw requests of the last 2 days, and the daily usage "
            "aggregation needs time to catch up on days it missed before their requests are "
            "deleted.",
            id="management.E001",
        )
    ]
