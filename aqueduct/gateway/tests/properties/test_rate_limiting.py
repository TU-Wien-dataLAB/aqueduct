"""Property tests: the cache-backed rate limiter.

1. A request is denied if and only if some window's bucket is at or over its limit.
   There is at most one message per metric, always for the finest window exceeded, and
   its retry-after time is between 1 second and the window's length.
2. With a request limit of N per minute and a model multiplier m, exactly ceil(N x m)
   requests get through in one minute (the tightest window wins, if a coarser window
   allows fewer). A denied request changes nothing, and recorded token usage adds up.
"""

import math
from datetime import UTC, datetime
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

from django.core.cache import cache
from django.test import SimpleTestCase, tag
from hypothesis import example, given
from hypothesis import strategies as st

from gateway.rate_limiting import (
    _evaluate,
    check_and_reserve,
    get_per_token_usage,
    record_token_usage,
)
from gateway.tests.properties.strategies import limiters, usages
from management.models import LimitSet, Usage

# Unit (singular) and window name as a 429 message words them: "6 requests per minute".
LABELS = {"req": "request", "in": "input token", "out": "output token"}
WINDOW_WORDS = {"minute": "min", "hour": "hour", "day": "day"}
# Hypothesis takes naive bounds and attaches the time zone to each generated value.
moments = st.datetimes(
    min_value=datetime(2000, 1, 1),  # noqa: DTZ001
    max_value=datetime(2100, 1, 1),  # noqa: DTZ001
    timezones=st.just(UTC),
)
# Request limit multipliers as written in the router config's model_info.
multipliers = st.decimals(min_value="0.05", max_value="10", places=2).map(float)


@st.composite
def buckets_for(draw, windows):
    """Bucket contents for each window, around the window's limits."""

    def around(limit):
        top = 2 * limit if limit is not None else 1000
        return draw(st.integers(0, top))

    return {
        name: {"req": draw(st.floats(0, 2 * (rpm or 500))), "in": around(itpm), "out": around(otpm)}
        for name, _secs, rpm, itpm, otpm in windows
    }


@tag("property")
class EvaluateProperties(SimpleTestCase):
    @given(limiters(), st.data(), multipliers, moments)
    def test_reports_the_finest_exceeded_window_per_metric(self, limiter, data, multiplier, now):
        windows = LimitSet.from_objects(limiter).windows()
        buckets = data.draw(buckets_for(windows))
        keys = [name for name, *_ in windows]

        exceeded = _evaluate(windows, buckets, keys, multiplier, now)

        # For each metric, the windows over their limit, finest first.
        over = {
            metric: [
                (name, secs)
                for name, secs, *limits in windows
                if (limit := dict(zip(LABELS, limits, strict=True))[metric]) is not None
                and buckets[name][metric] >= limit
            ]
            for metric in LABELS
        }
        expected = {LABELS[m]: windows_over[0] for m, windows_over in over.items() if windows_over}
        reported = {}
        for message, seconds_left in exceeded:
            _number, *unit, per, window = message.split()
            self.assertEqual(per, "per", message)
            reported[" ".join(unit).removesuffix("s")] = (WINDOW_WORDS[window], seconds_left)
        self.assertEqual(len(reported), len(exceeded), "more than one message for a metric")
        self.assertEqual(reported.keys(), expected.keys())
        for label, (name, seconds_left) in reported.items():
            finest, secs = expected[label]
            self.assertEqual(name, finest, label)
            self.assertTrue(1 <= seconds_left <= secs, (label, seconds_left))


@tag("property")
class CheckAndReserveProperties(SimpleTestCase):
    token_id = 1

    def _requests_through(self, limits, multiplier, now, at_most):
        allowed = 0
        with (
            patch(
                "gateway.rate_limiting.get_model_request_limit_multiplier", return_value=multiplier
            ),
            patch("gateway.rate_limiting.timezone.now", return_value=now),
        ):
            while allowed <= at_most:
                ok, _exceeded = check_and_reserve(limits, self.token_id, "model")
                if not ok:
                    break
                allowed += 1
            snapshot = get_per_token_usage([self.token_id])
            denied_again, _ = check_and_reserve(limits, self.token_id, "model")
            self.assertFalse(denied_again)
            self.assertEqual(get_per_token_usage([self.token_id]), snapshot, "a denial changed")
        return allowed

    @given(
        st.integers(min_value=1, max_value=10),
        limiters("token"),
        limiters("org"),
        multipliers,
        moments,
    )
    # Found by Hypothesis: in floats, 10 x 1/10 < 1, so an 11th request got through.
    @example(
        per_minute=1,
        token=SimpleNamespace(name="token"),
        org=SimpleNamespace(name="org"),
        multiplier=10.0,
        now=datetime(2000, 1, 1, tzinfo=UTC),
    )
    def test_exactly_the_quota_gets_through(self, per_minute, token, org, multiplier, now):
        cache.clear()
        token = SimpleNamespace(**{**vars(token), "requests_per_minute": per_minute})
        limits = LimitSet.from_objects(token, [org])
        tightest = min(rpm for _name, _secs, rpm, _itpm, _otpm in limits.windows())
        # The multiplier as written in the config, so 0.1 means exactly 1/10.
        quota = math.ceil(tightest * Fraction(str(multiplier)))

        allowed = self._requests_through(limits, multiplier, now, at_most=quota + 1)

        self.assertEqual(allowed, quota, (tightest, multiplier))

    @given(st.lists(usages, max_size=10), moments)
    def test_recorded_tokens_add_up_in_every_window(self, recorded, now):
        cache.clear()
        with patch("gateway.rate_limiting.timezone.now", return_value=now):
            for usage in recorded:
                record_token_usage(self.token_id, usage)
            buckets = get_per_token_usage([self.token_id])[self.token_id]
        total = sum(recorded, Usage())
        for window, bucket in buckets.items():
            self.assertEqual(
                (bucket["in"], bucket["out"]), (total.input_tokens, total.output_tokens), window
            )
