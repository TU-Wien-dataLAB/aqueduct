"""Property tests: how limits are inherited, derived per window and validated.

1. Each limit comes from the first object in the chain (token -> team or user -> org)
   that sets it, else the default; the recorded source is that object. A concurrency
   limit of 0 or None becomes the server default.
2. Hour limit = minute limit x hourly multiplier, day limit = minute limit x daily
   multiplier; no minute limit means no limit in any window.
3. Validation of one object accepts exactly the multipliers whose windows are
   consistent: 1 <= hourly <= 60, 1 <= daily <= 1440, hourly <= daily <= 24 x hourly.
"""

from django.conf import settings
from django.core.exceptions import ValidationError
from django.test import SimpleTestCase, tag
from hypothesis import example, given
from hypothesis import strategies as st

from gateway.tests.properties.strategies import limiters, per_minute_limits
from management.models import LimitSet, Org
from management.models.mixins import LIMIT_FIELDS

PER_MINUTE_FIELDS = ("requests_per_minute", "input_tokens_per_minute", "output_tokens_per_minute")


@tag("property")
class LimitResolutionProperties(SimpleTestCase):
    @given(st.lists(limiters(), min_size=1, max_size=4))
    def test_each_field_comes_from_the_first_object_that_sets_it(self, chain):
        specific, *fallbacks = chain
        limits = LimitSet.from_objects(specific, fallbacks)
        for field in LIMIT_FIELDS:
            supplier = next((o for o in chain if getattr(o, field) is not None), None)
            if field == "concurrent_requests_limit" and not getattr(supplier, field, None):
                self.assertEqual(
                    limits.concurrent_requests_limit,
                    settings.AQUEDUCT_DEFAULT_TOKEN_CONCURRENT_REQUESTS_LIMIT,
                )
                self.assertNotIn(field, limits.sources)
            elif supplier is None:
                self.assertIsNone(getattr(limits, field), field)
                self.assertNotIn(field, limits.sources)
            else:
                self.assertEqual(getattr(limits, field), getattr(supplier, field), field)
                self.assertIs(limits.sources[field], supplier, field)


@tag("property")
class LimitWindowProperties(SimpleTestCase):
    @given(limiters())
    def test_windows_scale_the_minute_limits(self, limiter):
        limits = LimitSet.from_objects(limiter)
        hourly = limiter.hourly_limit_multiplier or settings.AQUEDUCT_HOURLY_LIMIT_MULTIPLIER
        daily = limiter.daily_limit_multiplier or settings.AQUEDUCT_DAILY_LIMIT_MULTIPLIER
        (m, m_secs, *minute), (h, h_secs, *hour), (d, d_secs, *day) = limits.windows()

        self.assertEqual((m, m_secs, h, h_secs, d, d_secs), ("min", 60, "hour", 3600, "day", 86400))
        per_minute = [getattr(limiter, f) for f in PER_MINUTE_FIELDS]
        self.assertEqual(minute, per_minute)
        self.assertEqual(hour, [None if v is None else v * hourly for v in per_minute])
        self.assertEqual(day, [None if v is None else v * daily for v in per_minute])


@tag("property")
class LimitValidationProperties(SimpleTestCase):
    @given(
        st.none() | st.integers(min_value=-5, max_value=100),
        st.none() | st.integers(min_value=-5, max_value=2000),
        per_minute_limits.filter(lambda v: v is not None),
    )
    # Found by Hypothesis: a daily multiplier below the hourly one was accepted.
    @example(hourly=2, daily=1, per_minute=1)
    def test_accepted_multipliers_give_consistent_windows(self, hourly, daily, per_minute):
        org = Org(name="org", hourly_limit_multiplier=hourly, daily_limit_multiplier=daily)
        try:
            org.clean()
            accepted = True
        except ValidationError:
            accepted = False

        # The limits these multipliers give for a given per-minute limit; None = unset.
        hour = None if hourly is None else per_minute * hourly
        day = None if daily is None else per_minute * daily
        consistent = (
            (hour is None or per_minute <= hour <= 60 * per_minute)
            and (day is None or per_minute <= day <= 1440 * per_minute)
            and (hour is None or day is None or hour <= day <= 24 * hour)
        )
        self.assertEqual(accepted, consistent, (hourly, daily))
