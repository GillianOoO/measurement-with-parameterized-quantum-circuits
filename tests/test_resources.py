"""Regression checks for native gate counts and executed measurement resources."""

import unittest

from mpqc_measurement.resources import GateResources, summarize_gate_resources


class GateResourcesTests(unittest.TestCase):
    def test_gate_budget_counts_every_setting_shot(self):
        summary = summarize_gate_resources(
            [GateResources(cnot_count=4, two_qubit_depth=2), GateResources(cnot_count=8, two_qubit_depth=4)],
            [3, 5],
        )
        self.assertEqual(summary["cnot_gate_budget"], 52)
        self.assertEqual(summary["two_qubit_gate_budget"], 52)
        self.assertEqual(summary["max_two_qubit_depth"], 4)

    def test_unreachable_target_is_not_zero(self):
        summary = summarize_gate_resources([GateResources(cnot_count=8, two_qubit_depth=4)], None)
        for key in ("cnot_gate_budget", "two_qubit_gate_budget"):
            self.assertIsNone(summary[key])
        self.assertEqual(summary["max_two_qubit_depth"], 4)

    def test_no_executed_settings(self):
        summary = summarize_gate_resources([], [])
        self.assertEqual(summary["max_two_qubit_depth"], 0)
        self.assertEqual(summary["two_qubit_gate_budget"], 0)

    def test_invalid_allocation_is_rejected(self):
        settings = [GateResources(cnot_count=8, two_qubit_depth=4)]
        with self.assertRaisesRegex(ValueError, "one entry per setting"):
            summarize_gate_resources(settings, [])
        for bad in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                summarize_gate_resources(settings, [bad])


if __name__ == "__main__":
    unittest.main()

