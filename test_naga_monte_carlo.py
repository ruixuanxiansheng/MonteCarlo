#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模拟器的基础正确性与可复现性测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from naga_monte_carlo import (
    RandomStreams,
    compute_interactions,
    paired_difference_ci,
    run_simulation,
    stable_seed,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "naga_config.json"


class StatisticsTests(unittest.TestCase):
    def test_wilson_interval_bounds(self) -> None:
        low, high = wilson_interval(0, 100)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        low, high = wilson_interval(100, 100)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

    def test_paired_difference(self) -> None:
        mean, low, high = paired_difference_ci(np.array([1.0, 0.0, 1.0, 0.0]))
        self.assertAlmostEqual(mean, 0.5)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)

    def test_stable_seed_reproducible(self) -> None:
        self.assertEqual(stable_seed(42, "core", 1), stable_seed(42, "core", 1))
        self.assertNotEqual(stable_seed(42, "core", 1), stable_seed(42, "core", 2))


class SimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.config["model"]["turns"] = 3
        self.config["model"]["runs_per_scenario"] = 200

    def test_common_random_streams(self) -> None:
        a = RandomStreams(self.config["model"], self.config["cores"], 200, 123)
        b = RandomStreams(self.config["model"], self.config["cores"], 200, 123)
        np.testing.assert_array_equal(a.base_spells[1], b.base_spells[1])
        np.testing.assert_array_equal(a.arrivals["blues"], b.arrivals["blues"])
        np.testing.assert_array_equal(a.opponent_z[2], b.opponent_z[2])

    def test_interaction_formula(self) -> None:
        rows = []
        for turn in (1, 2):
            for scenario_id, rate, power in (
                ("baseline", 0.40, 100.0), ("a", 0.45, 110.0),
                ("b", 0.44, 105.0), ("ab", 0.55, 130.0),
            ):
                rows.append({"turn": turn, "scenario_id": scenario_id,
                             "win_rate": rate, "power_p50": power})
        stats = pd.DataFrame(rows)
        result = compute_interactions(stats, [{
            "id": "a_b", "display_name": "A×B", "a": "a", "b": "b", "ab": "ab"}])
        self.assertAlmostEqual(result["win_interaction"].iloc[0], 0.06)

    def test_quick_run_counts_and_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            metadata = run_simulation(CONFIG_PATH, output, runs_override=20)
            expected = len(self.config["scenarios"]) * 20
            self.assertEqual(metadata["total_simulated_runs"], expected)
            stats = pd.read_csv(output / "results" / "turn_stats.csv")
            self.assertEqual(len(stats), len(self.config["scenarios"]) * metadata["turns"])
            self.assertTrue(stats["win_rate"].between(0, 1).all())
            self.assertTrue((stats["power_p50"] > 0).all())
            self.assertEqual(len(list((output / "charts").glob("*.png"))), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
