"""验证影响策划结论的配置、商店预算和淘汰口径。"""
import json
import unittest
from pathlib import Path

import numpy as np

from naga_balance_lab import baseline_paths, evaluate_patch, patch_cores, snapshot_model
from naga_economy import evaluate_policy, shop_paths
from naga_monte_carlo import RandomStreams, expected_baseline_power, stage_turns


ROOT = Path(__file__).resolve().parent


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "naga_config.json").read_text(encoding="utf-8"))
        cls.settings = json.loads((ROOT / "portfolio_config.json").read_text(encoding="utf-8"))

    def test_short_run_stages_and_configured_confidence(self):
        model = {**self.config["model"], "turns": 6, "confidence_level": 0.80}
        self.assertEqual(stage_turns(model), (2, 4, 6))
        self.assertEqual(stage_turns({**model, "stage_turns": [1, 6]}), (1, 6))
        with self.assertRaises(ValueError):
            stage_turns({**model, "stage_turns": [4, 8, 12]})
        streams = RandomStreams(model, self.config["cores"], 20, 123)
        self.assertAlmostEqual(streams.z, 1.2815515655)

    def test_identical_patch_is_zero_and_out_of_range_is_rejected(self):
        cores = self.config["cores"]
        model = self.config["model"]
        streams = RandomStreams(model, cores, 48, 123)
        parameters = {p["id"]: p for p in self.settings["parameters"]}
        ids = {self.settings["scenario_id"], self.settings["affected_branch"], *self.settings["guardrail_scenarios"]}
        scenarios = [s for s in self.config["scenarios"] if s["id"] in ids]
        baseline = baseline_paths(scenarios, streams)
        summary, rows = evaluate_patch("same", {"retention": cores["lava"]["temp_retention"]}, parameters=parameters,
                                       streams=streams, scenarios=scenarios, baseline=baseline, settings=self.settings)
        self.assertTrue(all(row["delta_win_pp"] == row["p90_change_pct"] == 0 for row in rows))
        self.assertFalse(summary["pass"])
        with self.assertRaises(ValueError):
            patch_cores(cores, parameters, {"retention": 1.1})

    def test_snapshots_replace_anchors_at_reference_turns(self):
        snapshots = self.settings["opponent_snapshots"]
        model = snapshot_model(self.config["model"], {"use_snapshots": True}, snapshots)
        for turn, group in zip((4, 8, 12), snapshots):
            median = np.median([np.sqrt(row["attack"] * row["health"]) for row in group["boards"]])
            self.assertAlmostEqual(expected_baseline_power(turn, model), median)

    def test_shop_spending_cannot_exceed_budget_and_form_after_elimination(self):
        settings = self.settings["economy"]
        models, cores = self.config["model"], self.config["cores"]
        tiers = {card["id"]: card["tier"] for card in self.settings["historical_cards"]}
        scenario = next(s for s in self.config["scenarios"] if s["id"] == self.settings["scenario_id"])
        streams = RandomStreams(models, cores, 120, 456)
        for policy in settings["policies"]:
            arrivals, _, ledger = shop_paths(streams, tiers, settings, policy)
            self.assertTrue((arrivals["blues"] >= policy["upgrade_turns"][-1]).all())
            previous = np.zeros(streams.runs)
            for turn, (spent, search) in ledger.items():
                limit = min(settings["gold_cap"], settings["starting_gold"] + turn - 1)
                self.assertTrue(((spent - previous >= 0) & (spent - previous <= limit) & (search <= spent)).all())
                previous = spent
            rows, last = evaluate_policy(streams, scenario, cores, tiers, {**settings, "starting_health": 0}, policy)
            self.assertTrue(all(row["formation_rate"] == 0 for row in rows))
            self.assertIsNone(last["t50"])


if __name__ == "__main__":
    unittest.main()
