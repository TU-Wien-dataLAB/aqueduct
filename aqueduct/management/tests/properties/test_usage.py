"""Property tests: token counts as Aqueduct stores and adds them up.

The daily aggregate (#264) sums `Request` rows and costs (#265) price them, so:
1. A stored row keeps input and output as given, with 0 <= cached <= input and
   0 <= reasoning <= output.
2. Summing `Usage` does not depend on order or grouping.
"""

import itertools

from django.test import SimpleTestCase, tag
from hypothesis import given
from hypothesis import strategies as st

from gateway.tests.properties.strategies import usages
from management.models import Request, Usage


@tag("property")
class StoredUsageProperties(SimpleTestCase):
    @given(usages)
    def test_stored_counts_are_consistent(self, usage):
        request = Request()
        request.token_usage = usage
        self.assertEqual(request.input_tokens, usage.input_tokens)
        self.assertEqual(request.output_tokens, usage.output_tokens)
        self.assertTrue(0 <= request.cached_input_tokens <= request.input_tokens)
        self.assertTrue(0 <= request.reasoning_tokens <= request.output_tokens)

    @given(usages)
    def test_consistent_counts_are_stored_unchanged(self, usage):
        consistent = Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=min(usage.cached_input_tokens, usage.input_tokens),
            reasoning_tokens=min(usage.reasoning_tokens, usage.output_tokens),
        )
        request = Request()
        request.token_usage = consistent
        self.assertEqual(request.token_usage, consistent)


@tag("property")
class UsageArithmeticProperties(SimpleTestCase):
    @given(usages, usages, usages)
    def test_addition_is_associative(self, a, b, c):
        self.assertEqual((a + b) + c, a + (b + c))

    @given(usages, usages)
    def test_addition_is_commutative(self, a, b):
        self.assertEqual(a + b, b + a)

    @given(usages)
    def test_empty_usage_adds_nothing(self, a):
        self.assertEqual(a + Usage(), a)

    @given(usages, usages)
    def test_subtraction_undoes_addition(self, a, b):
        self.assertEqual((a + b) - b, a)

    @given(usages)
    def test_total_is_input_plus_output(self, a):
        self.assertEqual(a.total_tokens, a.input_tokens + a.output_tokens)

    @given(st.lists(usages, max_size=20), st.data())
    def test_any_grouping_gives_the_same_sum(self, rows, data):
        """What a rollup does: sum per group (say per day), then sum the groups."""
        total = sum(rows, Usage())
        cuts = sorted(data.draw(st.sets(st.integers(0, len(rows)))))
        bounds = [0, *cuts, len(rows)]
        groups = [rows[i:j] for i, j in itertools.pairwise(bounds)]
        self.assertEqual(sum((sum(g, Usage()) for g in groups), Usage()), total)
