"""Check integer allocation and budget validation."""
import unittest

import numpy as np

from mpqc_measurement.allocation import integer_range_allocation


class AllocationTests(unittest.TestCase):
    def test_largest_remainder_is_exact_and_minimum_one(self):
        allocation = integer_range_allocation([1.0, 2.0, 1.0], 10)
        np.testing.assert_array_equal(allocation, [3, 4, 3])
        self.assertEqual(int(np.sum(allocation)), 10)
        self.assertTrue(np.all(allocation >= 1))

    def test_infeasible_budget_fails(self):
        with self.assertRaises(ValueError):
            integer_range_allocation([1.0, 1.0, 1.0], 2)

    def test_every_strictly_positive_range_is_active(self):
        allocation = integer_range_allocation([1.0e-30, 1.0], 2)
        np.testing.assert_array_equal(allocation, [1, 1])

    def test_shot_budget_requires_a_positive_integer(self):
        for invalid in (0, -1, 2.0, 2.7, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                integer_range_allocation([1.0], invalid)

    def test_nonfinite_numeric_inputs_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            integer_range_allocation([np.inf], 10)


if __name__ == "__main__":
    unittest.main()
