#!/usr/bin/env python3
"""用配对实验评估平衡补丁，并比较两条运营路线。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from naga_economy import evaluate_policy
from naga_monte_carlo import (RandomStreams, configure_chinese_font, expected_baseline_power,
                             paired_difference_ci, plt, save_figure, simulate_scenario, stage_turns)


def snapshot_model(base_model, environment, snapshots):
    model = dict(base_model)
    if "opponent_median_multiplier" in environment:
        model["opponent_median_multiplier"] = environment["opponent_median_multiplier"]
    if environment.get("use_snapshots"):
        turns = int(model["turns"])
        fractions = [item["fraction"] for item in snapshots]
        medians = [float(np.median([np.sqrt(board["attack"] * board["health"])
                                   for board in item["boards"]])) for item in snapshots]
        ratios = [value / expected_baseline_power(max(1, round(turns * ratio)), model)
                  for ratio, value in zip(fractions, medians)]
        relative_turns = np.arange(1, turns + 1) / turns
        curve = np.interp(relative_turns, fractions, ratios)
        model["opponent_power_by_turn"] = [expected_baseline_power(turn, model) * adjustment
                                           for turn, adjustment in enumerate(curve, 1)]
    return model


def patch_cores(cores, parameters, changes):
    updated = dict(cores)
    for key, value in changes.items():
        if key not in parameters:
            raise ValueError(f"未知调参项：{key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{key} 必须为有限数值")
        parameter = parameters[key]
        field = parameter["field"]
        if value < 0 or (field == "temp_retention" and value > 1):
            raise ValueError(f"{key} 超出允许范围")
        core = parameter["core"]
        updated[core] = {**updated[core], field: value}
    return updated


def evaluate_patch(case_id, changes, *, parameters, streams, scenarios, baseline, settings):
    tuned = patch_cores(streams.cores, parameters, changes)
    rows = []
    for scenario in scenarios:
        scenario_id = scenario["id"]
        base_stats, base_wins = baseline[scenario_id]
        stats, _, wins = simulate_scenario(scenario, tuned, streams)
        for pos, result in enumerate(stats.itertuples(index=False)):
            turn = result.turn
            base = base_stats.iloc[pos]
            delta, low, high = paired_difference_ci(
                wins[turn].astype(float) - base_wins[turn], streams.z)
            rows.append({
                "case_id": case_id, "scenario_id": scenario_id, "scenario_name": result.scenario_name,
                "turn": turn, "base_win_rate": float(base.win_rate), "win_rate": result.win_rate,
                "delta_win_pp": 100 * delta, "delta_low_pp": 100 * low, "delta_high_pp": 100 * high,
                "base_p50": float(base.power_p50), "p50": result.power_p50,
                "base_p90": float(base.power_p90), "p90": result.power_p90,
                "p90_change_pct": 100 * (result.power_p90 / float(base.power_p90) - 1),
            })

    early = stage_turns(streams.model)[0]
    main = settings["scenario_id"]
    early_row = next(r for r in rows if r["turn"] == early and r["scenario_id"] == main)
    late = {r["scenario_id"]: r for r in rows if r["turn"] == streams.turns}
    late_main = late[main]
    guarded = min(late[key]["delta_win_pp"] for key in settings["guardrail_scenarios"])
    guardrails = settings["guardrails"]
    summary = {
        "case_id": case_id, "changes": changes, "early_turn": early, "late_turn": streams.turns,
        "early_base_win_rate": early_row["base_win_rate"], "early_win_rate": early_row["win_rate"],
        "early_win_delta_pp": early_row["delta_win_pp"],
        "early_win_low_pp": early_row["delta_low_pp"], "early_win_high_pp": early_row["delta_high_pp"],
        "late_base_p90": late_main["base_p90"], "late_p90": late_main["p90"],
        "late_p90_change_pct": late_main["p90_change_pct"],
        "late_win_delta_pp": late_main["delta_win_pp"],
        "late_win_low_pp": late_main["delta_low_pp"], "late_win_high_pp": late_main["delta_high_pp"],
        "other_branch_worst_pp": guarded,
        "affected_branch_pp": late[settings["affected_branch"]]["delta_win_pp"],
        "early_pass": early_row["delta_low_pp"] >= -guardrails["early_win_loss_pp"],
        "p90_pass": late_main["p90_change_pct"] <= -guardrails["late_p90_reduction_pct"],
        "other_branch_pass": guarded >= -guardrails["other_branch_win_loss_pp"],
    }
    summary["pass"] = summary["early_pass"] and summary["p90_pass"] and summary["other_branch_pass"]
    return summary, rows


def baseline_paths(scenarios, streams):
    baseline = {}
    for scenario in scenarios:
        stats, _, wins = simulate_scenario(scenario, streams.cores, streams)
        baseline[scenario["id"]] = (stats, wins)
    return baseline


def plot_results(output, parameters, standard, grid, balance_rows, economy_rows, main):
    configure_chinese_font()
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for key, parameter in parameters.items():
        base = parameter["base"]
        points = [(0, 0)] + [((r["changes"][key] / base - 1) * 100, r["late_p90_change_pct"])
                             for r in standard if list(r["changes"]) == [key]]
        x, y = zip(*sorted(points))
        ax.plot(x, y, marker="o", label=parameter["label"])
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set(xlabel="参数相对原值变化（%）", ylabel="末回合战力 P90 变化（%）")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save_figure(fig, output / "sensitivity.png")

    data = pd.DataFrame(grid)
    matrix = data.pivot(index="first_value", columns="second_value", values="late_p90_change_pct")
    fig, ax = plt.subplots(figsize=(5.3, 3.9))
    span = max(abs(matrix.to_numpy()).max(), 0.001)
    ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-span, vmax=span)
    for i, values in enumerate(matrix.to_numpy()):
        for j, value in enumerate(values):
            ax.text(j, i, f"{value:+.1f}%", ha="center", va="center",
                    color="white" if abs(value) > span * 0.55 else "#20242b")
    ax.set_xticks(range(len(matrix.columns)), [f"{v:g}" for v in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [f"{v:g}" for v in matrix.index])
    ax.set(xlabel=parameters[data.iloc[0].second_parameter]["label"],
           ylabel=parameters[data.iloc[0].first_parameter]["label"], title="末回合战力 P90 相对原配置变化")
    save_figure(fig, output / "two_parameter_grid.png")

    trend = [r for r in balance_rows if r["environment"] == "standard" and r["scenario_id"] == main
             and r["case_id"] == "retention_candidate"]
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.55))
    turns = [r["turn"] for r in trend]
    for ax, base_key, patch_key, factor, ylabel in (
            (axes[0], "base_win_rate", "win_rate", 100, "模型内胜率（%）"),
            (axes[1], "base_p90", "p90", 1, "有效战力 P90")):
        ax.plot(turns, [r[base_key] * factor for r in trend], color="#233B50", label="原配置")
        ax.plot(turns, [r[patch_key] * factor for r in trend], color="#167A75", label="熔岩候选档")
        ax.set(xlabel="回合", ylabel=ylabel, xticks=turns[::2])
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    save_figure(fig, output / "patch_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    data = pd.DataFrame(r for r in economy_rows if r["environment"] == "standard")
    for label, rows in data.groupby("policy_label", sort=False):
        for ax, key, ylabel in ((axes[0], "formation_rate", "累计成型率（%）"),
                                (axes[1], "survival_rate", "回合末存活率（%）")):
            ax.plot(rows.turn, rows[key] * 100, label=label)
            ax.set(xlabel="回合", ylabel=ylabel, ylim=(0, 102))
            ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, loc="upper left")
    save_figure(fig, output / "economy_curves.png")


def run_lab(settings_path: Path, output: Path, runs_override=None, custom_patch_path=None):
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    model_path = settings_path.parent / settings["baseline_model"]
    original = json.loads(model_path.read_text(encoding="utf-8"))
    model = original["model"]
    cores = original["cores"]
    runs = int(model["runs_per_scenario"]) if runs_override is None else runs_override
    if runs < 2:
        raise ValueError("补丁实验至少需要两条路径")
    stages = stage_turns(model)
    all_scenarios = {scenario["id"]: scenario for scenario in original["scenarios"]}
    main = settings["scenario_id"]
    ids = dict.fromkeys([main, settings["affected_branch"], *settings["guardrail_scenarios"]])
    scenarios = [all_scenarios[key] for key in ids]
    parameters = {p["id"]: {**p, "base": cores[p["core"]][p["field"]]} for p in settings["parameters"]}
    candidates = [(f"{key}_candidate", {key: p["candidate"]}) for key, p in parameters.items()]
    if custom_patch_path is not None:
        custom = json.loads(custom_patch_path.read_text(encoding="utf-8"))
        if not isinstance(custom, dict) or not custom:
            raise ValueError("补丁必须是含调参项的 JSON 对象")
        candidates.append(("custom", custom))
    one_way = [(f"{key}_{value:g}", {key: value}) for key, p in parameters.items()
               for value in dict.fromkeys([*p["levels"], p["low"], p["high"]]) if value != p["candidate"]]
    summaries, balance_rows, ranking, grid, economy, economy_rows, anchors = [], [], [], [], [], [], []
    for environment in settings["environments"]:
        env_id = environment["id"]
        env = {"environment": env_id, "environment_label": environment["label"],
               "seed": int(model["seed"]) + environment.get("seed_offset", 0)}
        current_model = snapshot_model(model, environment, settings["opponent_snapshots"])
        anchors.extend({**env, "turn": t, "opponent_median_power": expected_baseline_power(t, current_model)}
                       for t in stages)
        streams = RandomStreams(current_model, cores, runs, env["seed"])
        baseline = baseline_paths(scenarios, streams)
        inputs = dict(parameters=parameters, streams=streams, scenarios=scenarios, baseline=baseline,
                      settings=settings)
        cases = candidates + one_way if env_id == "standard" else candidates
        results = {}
        for case_id, change in cases:
            summary, details = evaluate_patch(case_id, change, **inputs)
            summaries.append({**env, **summary})
            balance_rows.extend({**env, **row} for row in details)
            results[case_id] = summary

        if env_id == "standard":
            for key, p in parameters.items():
                endpoint = lambda value: f"{key}_candidate" if value == p["candidate"] else f"{key}_{value:g}"
                low, high = (results[endpoint(p[level])] for level in ("low", "high"))
                span = 100 * (p["high"] - p["low"]) / p["base"]
                response = (high["late_p90_change_pct"] - low["late_p90_change_pct"]) / span
                ranking.append({"parameter": key, "label": p["label"], "sensitivity": response,
                                "low": p["low"], "base": p["base"], "high": p["high"]})
            ranking.sort(key=lambda r: abs(r["sensitivity"]), reverse=True)
            first, second = [row["parameter"] for row in ranking[:2]]
            levels = [[parameters[key][level] for level in ("low", "base", "high")] for key in (first, second)]
            for left, right in product(*levels):
                changes = {first: left, second: right}
                row, _ = evaluate_patch("grid", changes, **inputs)
                grid.append({"first_parameter": first, "first_value": left, "second_parameter": second,
                             "second_value": right, "late_p90_change_pct": row["late_p90_change_pct"],
                             "early_win_delta_pp": row["early_win_delta_pp"], "pass": row["pass"]})

        if env_id in ("standard", "stronger"):
            historical = {card["id"]: card for card in settings["historical_cards"]}
            tiers = {key: historical[key]["tier"] for key in all_scenarios[main]["cores"]}
            economy_cores = {**cores, **{key: {**cores[key], "body_attack": historical[key]["attack"],
                                              "body_health": historical[key]["health"]} for key in tiers}}
            for policy in settings["economy"]["policies"]:
                policy_id = {**env, "policy": policy["id"], "policy_label": policy["label"]}
                turns, summary = evaluate_policy(streams, all_scenarios[main], economy_cores, tiers,
                                                  settings["economy"], policy)
                economy.append({**policy_id, **summary})
                economy_rows.extend({**policy_id, **row} for row in turns)
        print(f"已完成 {environment['label']}，每档 {runs:,} 条路径", flush=True)
        del baseline, streams

    output.mkdir(parents=True, exist_ok=True)
    standard = [row for row in summaries if row["environment"] == "standard"]
    for name, rows in (("patch_summary", summaries), ("patch_turns", balance_rows),
                       ("parameter_sensitivity", ranking), ("two_parameter_grid", grid),
                       ("opponent_anchors", anchors), ("economy_summary", economy), ("economy_turns", economy_rows)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    plot_results(output, parameters, standard, grid, balance_rows, economy_rows, main)
    source_files = [model_path, settings_path, Path(__file__), Path(__file__).with_name("naga_monte_carlo.py"),
                    Path(__file__).with_name("naga_economy.py")]
    if custom_patch_path is not None:
        source_files.append(custom_patch_path)
    metadata = {"runs": runs, "turns": int(model["turns"]), "stage_turns": stages,
                "confidence_level": float(model.get("confidence_level", 0.95)), "python": sys.version,
                "numpy": np.__version__, "pandas": pd.__version__,
                "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}}
    dashboard = {"metadata": metadata, "patch_summary": summaries, "ranking": ranking, "grid": grid,
                 "economy": economy, "anchors": anchors, "parameters": parameters}
    (output / "lab_results.json").write_text(json.dumps(dashboard, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding="utf-8")
    return dashboard


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=directory / "portfolio_config.json")
    parser.add_argument("--output-dir", type=Path, default=directory / "portfolio_results")
    parser.add_argument("--runs", type=int, help="每档路径数，默认沿用原始配置")
    parser.add_argument("--patch", type=Path, help="JSON 对象，例如 {\"retention\": 0.20}")
    args = parser.parse_args()
    run_lab(args.config, args.output_dir, args.runs, args.patch)


if __name__ == "__main__":
    main()
