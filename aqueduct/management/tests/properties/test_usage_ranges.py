"""Property tests: the times that the usage rollup and reports cut usage at, and the export's
text cells.

1. `utc_midnight` is the UTC midnight at or less than a day before a moment.
2. The last finished day at `now` is the one day whose end is at least GRACE, and less than
   GRACE and a day, before `now`.
3. The time buckets of a range are whole UTC minutes, hours, days or months, follow each
   other without a gap, and the first holds the start, the last the last moment before the
   end of the range.
4. Calendar time frames start at the first UTC midnight of a month or year. "This" one ends
   now; the "last" one ends where "this" one starts and is one whole month or year, also
   across years and in leap years.
5. No text cell of the export starts with a character that makes a spreadsheet read it as a
   formula, and text without one stays as it is.
"""

import calendar
import itertools
from datetime import UTC, datetime, timedelta, timezone

from django.test import SimpleTestCase, tag
from hypothesis import given
from hypothesis import strategies as st

from gateway.tests.properties.strategies import calendar_days, times_of_day
from management.usage_data import utc_midnight
from management.usage_rollup import GRACE, day_start, last_finished_day
from management.views.usage import _csv_text, bucket_starts, calendar_range

DAY = timedelta(days=1)
# The time zones that reach this code: UTC, and the fixed offset of a typed custom range.
offsets = st.integers(min_value=-14 * 60, max_value=14 * 60).map(
    lambda minutes: timezone(timedelta(minutes=minutes))
)
moments = st.builds(
    lambda day, at, zone: datetime.combine(day, at, tzinfo=UTC).astimezone(zone),
    calendar_days,
    times_of_day,
    st.just(UTC) | offsets,
)
# The longest range of each time bucket, a few times what the pages show, as a number of
# the units that ranges are often whole numbers of.
LONGEST = {
    "minute": (360, timedelta(minutes=1)),
    "hour": (240, timedelta(hours=1)),
    "day": (800, DAY),
    "month": (3000, DAY),
}
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def next_month(month: datetime) -> datetime:
    return (month + timedelta(days=31)).replace(day=1)


@st.composite
def ranges(draw: st.DrawFn) -> tuple[str, datetime, datetime]:
    """A time bucket and a range that is not empty, often of whole buckets."""
    step = draw(st.sampled_from(sorted(LONGEST)))
    start = draw(moments)
    most, unit = LONGEST[step]
    length = draw(
        st.timedeltas(min_value=timedelta(microseconds=1), max_value=most * unit)
        | st.integers(min_value=1, max_value=most).map(lambda units: units * unit)
    )
    return step, start, start + length


@tag("property")
class DayProperties(SimpleTestCase):
    @given(moments)
    def test_utc_midnight_starts_the_utc_day_of_a_moment(self, moment):
        midnight = utc_midnight(moment)
        self.assertEqual(midnight.utcoffset(), timedelta(0))
        self.assertEqual(midnight, day_start(midnight.date()))
        self.assertTrue(midnight <= moment < midnight + DAY, (midnight, moment))

    @given(moments)
    def test_the_last_finished_day_ended_at_least_the_grace_before(self, now):
        end = day_start(last_finished_day(now) + DAY)
        self.assertTrue(end + GRACE <= now < end + DAY + GRACE, (end, now))


@tag("property")
class BucketProperties(SimpleTestCase):
    @given(ranges())
    def test_buckets_cover_a_range_without_gaps(self, time_range):
        step, start, end = time_range
        lengths = {"minute": timedelta(minutes=1), "hour": timedelta(hours=1), "day": DAY}

        starts = bucket_starts(step, start, end)

        def end_of(bucket: datetime) -> datetime:
            return next_month(bucket) if step == "month" else bucket + lengths[step]

        for bucket in starts:
            self.assertEqual(bucket.utcoffset(), timedelta(0))
            if step == "month":
                self.assertEqual(bucket, day_start(bucket.date().replace(day=1)))
            else:
                since_midnight = bucket - utc_midnight(bucket)
                self.assertEqual(since_midnight % lengths[step], timedelta(0), bucket)
        for bucket, following in itertools.pairwise(starts):
            self.assertEqual(end_of(bucket), following)
        self.assertTrue(starts[0] <= start < end_of(starts[0]), (starts[0], start))
        self.assertTrue(starts[-1] < end <= end_of(starts[-1]), (starts[-1], end))


@tag("property")
class CalendarRangeProperties(SimpleTestCase):
    @given(moments)
    def test_this_month_and_year_run_from_their_first_midnight_to_now(self, now):
        today = now.astimezone(UTC).date()
        self.assertEqual(
            calendar_range("this-month", now), (day_start(today.replace(day=1)), now, "day")
        )
        self.assertEqual(
            calendar_range("this-year", now),
            (day_start(today.replace(month=1, day=1)), now, "month"),
        )

    @given(moments)
    def test_last_month_is_the_whole_month_before_this_one(self, now):
        this_month, _, _ = calendar_range("this-month", now)
        start, end, step = calendar_range("last-month", now)
        self.assertEqual((end, step), (this_month, "day"))
        self.assertEqual((start, next_month(start)), (day_start(start.date().replace(day=1)), end))
        days = bucket_starts(step, start, end)
        self.assertEqual(len(days), calendar.monthrange(start.year, start.month)[1])
        self.assertEqual({(day.year, day.month) for day in days}, {(start.year, start.month)})

    @given(moments)
    def test_last_year_is_the_whole_year_before_this_one(self, now):
        this_year, _, _ = calendar_range("this-year", now)
        start, end, step = calendar_range("last-year", now)
        self.assertEqual((end, step), (this_year, "month"))
        self.assertEqual(start, datetime(this_year.year - 1, 1, 1, tzinfo=UTC))
        months = bucket_starts(step, start, end)
        self.assertEqual([(month.year, month.month) for month in months], [
            (start.year, month) for month in range(1, 13)
        ])  # fmt: skip


@tag("property")
class CsvTextProperties(SimpleTestCase):
    @given(st.text(alphabet=st.sampled_from(FORMULA_STARTS) | st.characters(), max_size=8))
    def test_no_cell_starts_a_formula(self, text):
        cell = _csv_text(text)
        self.assertFalse(cell.startswith(FORMULA_STARTS), cell)
        self.assertEqual(cell, f"'{text}" if text.startswith(FORMULA_STARTS) else text)
