#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""酒馆战棋娜迦体系：成长—战斗代理蒙特卡洛模拟。

重要边界：本程序是可配置的研究型代理模型，不是官方战斗引擎，也不读取真实卡池。
卡牌身材、资源量、成长系数和对手强度均来自 naga_config.json，用于方法演示与相对比较。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CORE_DEFAULTS: dict[str, float] = {
    "spell_bonus": 0.0,
    "naga_bonus": 0.0,
    "spell_attack": 0.0,
    "spell_health": 0.0,
    "naga_attack": 0.0,
    "naga_health": 0.0,
    "blue_base": 0.0,
    "blue_growth": 0.0,
    "blue_health_ratio": 1.0,
    "blue_cast_multiplier": 1.0,
    "temp_retention": 0.0,
    "carry_multiplier": 1.0,
    "end_turn_multiplier": 1.0,
    "combat_spell_power": 0.0,
}


def stable_seed(base_seed: int, *parts: Any) -> int:
    """由基础种子和稳定字符串派生子种子，避免 Python hash 的跨进程随机化。"""
    payload = ":".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的 Wilson 区间，避免胜率接近 0 或 1 时正态区间越界。"""
    if total <= 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == total else min(1.0, center + half)
    return low, high


def paired_difference_ci(values: np.ndarray, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """配对差值的均值及正态近似区间；调用方保证两组使用相同随机流。"""
    if values.size == 0:
        return math.nan, math.nan, math.nan
    mean = float(np.mean(values, dtype=np.float64))
    if values.size == 1:
        return mean, mean, mean
    se = float(np.std(values, ddof=1, dtype=np.float64) / math.sqrt(values.size))
    return mean, max(-1.0, mean - z * se), min(1.0, mean + z * se)


def expected_baseline_power(turn: int, model: dict[str, Any]) -> float:
    """返回指定快照锚点或基础阵容理论成长锚点。"""
    anchors = model.get("opponent_power_by_turn")
    if anchors is not None:
        return float(anchors[turn - 1])
    increments = sum(model["base_growth_intercept"] + model["base_growth_per_turn"] * k
                     for k in range(1, turn + 1))
    attack = model["base_initial_attack"] + increments
    health = model["base_initial_health"] + increments
    return math.sqrt(attack * health) * model["opponent_median_multiplier"]


def stage_turns(model: dict[str, Any]) -> tuple[int, ...]:
    turns = int(model["turns"])
    values = model.get("stage_turns", sorted({(turns + 2) // 3, (2 * turns + 2) // 3, turns}))
    if turns < 1 or not values or any(type(value) is not int or not 1 <= value <= turns for value in values):
        raise ValueError("stage_turns 必须包含有效回合")
    if list(values) != sorted(set(values)):
        raise ValueError("stage_turns 必须递增且不可重复")
    return tuple(values)


@dataclass
class RandomStreams:
    """公共随机流与核心独立随机流。

    基础成长、基础资源、对手和战斗随机数在所有组合间完全一致；同一名核心的到手回合、
    额外法术和额外纳迦也在不同组合间复用，从而降低配对比较的抽样噪声。
    """
    model: dict[str, Any]
    cores: dict[str, dict[str, Any]]
    runs: int
    seed: int

    def __post_init__(self) -> None:
        self.turns = int(self.model["turns"])
        self.confidence_level = float(self.model.get("confidence_level", 0.95))
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level 必须在 0 与 1 之间")
        self.z = -NormalDist().inv_cdf((1 - self.confidence_level) / 2)
        n = self.runs
        self.base_growth: dict[int, np.ndarray] = {}
        self.base_attack_factor: dict[int, np.ndarray] = {}
        self.base_health_factor: dict[int, np.ndarray] = {}
        self.base_spells: dict[int, np.ndarray] = {}
        self.base_nagas: dict[int, np.ndarray] = {}
        self.opponent_z: dict[int, np.ndarray] = {}
        self.battle_u: dict[int, np.ndarray] = {}
        self.arrivals: dict[str, np.ndarray] = {}
        self.extra_spells: dict[str, dict[int, np.ndarray]] = {}
        self.extra_nagas: dict[str, dict[int, np.ndarray]] = {}

        sigma = float(self.model["base_growth_sigma"])
        for turn in range(1, self.turns + 1):
            rng = np.random.default_rng(stable_seed(self.seed, "base_growth", turn))
            self.base_growth[turn] = np.exp(rng.normal(-0.5 * sigma * sigma, sigma, n))
            self.base_attack_factor[turn] = rng.uniform(0.90, 1.10, n)
            self.base_health_factor[turn] = rng.uniform(0.90, 1.10, n)

            rng = np.random.default_rng(stable_seed(self.seed, "base_resources", turn))
            spell_lambda = self.model["base_spells_intercept"] + self.model["base_spells_per_turn"] * turn
            naga_lambda = self.model["base_nagas_intercept"] + self.model["base_nagas_per_turn"] * turn
            self.base_spells[turn] = rng.poisson(spell_lambda, n)
            self.base_nagas[turn] = rng.poisson(naga_lambda, n)

            self.opponent_z[turn] = np.random.default_rng(
                stable_seed(self.seed, "opponent", turn)).standard_normal(n)
            self.battle_u[turn] = np.random.default_rng(
                stable_seed(self.seed, "battle", turn)).random(n)

        for core_id, core in self.cores.items():
            arrival_rng = np.random.default_rng(stable_seed(self.seed, "arrival", core_id))
            self.arrivals[core_id] = arrival_rng.integers(
                int(core["arrival_min"]), int(core["arrival_max"]) + 1, n, dtype=np.int16)
            self.extra_spells[core_id] = {}
            self.extra_nagas[core_id] = {}
            spell_bonus = float(core.get("spell_bonus", 0.0))
            naga_bonus = float(core.get("naga_bonus", 0.0))
            for turn in range(1, self.turns + 1):
                spell_rng = np.random.default_rng(stable_seed(self.seed, "extra_spells", core_id, turn))
                naga_rng = np.random.default_rng(stable_seed(self.seed, "extra_nagas", core_id, turn))
                self.extra_spells[core_id][turn] = (
                    spell_rng.poisson(spell_bonus, n) if spell_bonus > 0 else np.zeros(n, dtype=np.int64))
                self.extra_nagas[core_id][turn] = (
                    naga_rng.poisson(naga_bonus, n) if naga_bonus > 0 else np.zeros(n, dtype=np.int64))


def simulate_scenario(
    scenario: dict[str, Any],
    cores: dict[str, dict[str, Any]],
    streams: RandomStreams,
    baseline_wins: dict[int, np.ndarray] | None = None,
    *,
    arrivals_override: dict[str, np.ndarray] | None = None,
    support_by_turn: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    damage_by_turn: dict[int, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[int, np.ndarray]]:
    """模拟一个核心组合的 N 条成长路径，并输出逐回合统计。"""
    model = streams.model
    n = streams.runs
    turns = streams.turns
    scenario_cores = scenario["cores"]
    arrivals = streams.arrivals if arrivals_override is None else arrivals_override

    base_attack = np.full(n, float(model["base_initial_attack"]), dtype=np.float64)
    base_health = np.full(n, float(model["base_initial_health"]), dtype=np.float64)
    body_attack = np.zeros(n, dtype=np.float64)
    body_health = np.zeros(n, dtype=np.float64)
    core_attack = np.zeros(n, dtype=np.float64)
    core_health = np.zeros(n, dtype=np.float64)
    cumulative_blue_casts = np.zeros(n, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    wins_by_turn: dict[int, np.ndarray] = {}
    final_raw: dict[str, np.ndarray] = {}

    for turn in range(1, turns + 1):
        growth = (model["base_growth_intercept"] + model["base_growth_per_turn"] * turn)
        growth = growth * streams.base_growth[turn]
        base_attack += growth * streams.base_attack_factor[turn]
        base_health += growth * streams.base_health_factor[turn]

        active_by_core: dict[str, np.ndarray] = {}
        spells = streams.base_spells[turn].copy()
        nagas = streams.base_nagas[turn].copy()
        spell_attack = np.zeros(n)
        spell_health = np.zeros(n)
        naga_attack = np.zeros(n)
        naga_health = np.zeros(n)
        blue_cast_multiplier = np.ones(n)
        end_turn_multiplier = np.ones(n)
        carry_multiplier = np.ones(n)
        temp_retention = np.zeros(n)
        combat_spell_power = np.zeros(n)
        blue_active = np.zeros(n, dtype=bool)
        blue_base = np.zeros(n)
        blue_growth = np.zeros(n)
        blue_health_ratio = np.ones(n)

        for core_id in scenario_cores:
            core = {**CORE_DEFAULTS, **cores[core_id]}
            arrival = arrivals[core_id]
            active = arrival <= turn
            active_by_core[core_id] = active
            newly_active = arrival == turn
            body_attack += newly_active * float(core["body_attack"])
            body_health += newly_active * float(core["body_health"])
            spells += active * streams.extra_spells[core_id][turn]
            nagas += active * streams.extra_nagas[core_id][turn]
            spell_attack += active * core["spell_attack"]
            spell_health += active * core["spell_health"]
            naga_attack += active * core["naga_attack"]
            naga_health += active * core["naga_health"]
            blue_cast_multiplier *= np.where(active, core["blue_cast_multiplier"], 1.0)
            end_turn_multiplier *= np.where(active, core["end_turn_multiplier"], 1.0)
            carry_multiplier *= np.where(active, core["carry_multiplier"], 1.0)
            temp_retention = np.maximum(temp_retention, active * core["temp_retention"])
            combat_spell_power += active * core["combat_spell_power"]
            if core_id == "blues":
                blue_active = active
                blue_base = np.where(active, core["blue_base"], 0.0)
                blue_growth = np.where(active, core["blue_growth"], 0.0)
                blue_health_ratio = np.where(active, core["blue_health_ratio"], 1.0)

        # 招募阶段的永久成长：资源数量与核心效果相乘，达卡莱类倍率只作用于核心成长。
        core_attack += spells * spell_attack * end_turn_multiplier
        core_health += spells * spell_health * end_turn_multiplier
        core_attack += nagas * naga_attack * end_turn_multiplier
        core_health += nagas * naga_health * end_turn_multiplier

        # 蓝调类临时增益：累计施放越多，后续单次增益越高，形成二次项成长。
        blue_casts = np.floor(spells * blue_cast_multiplier) * blue_active
        blue_value = blue_base + blue_growth * cumulative_blue_casts
        temp_attack = blue_casts * blue_value
        temp_health = temp_attack * blue_health_ratio
        cumulative_blue_casts += blue_casts

        total_attack = base_attack + body_attack + (core_attack + temp_attack) * carry_multiplier
        total_health = base_health + body_health + (core_health + temp_health) * carry_multiplier
        if support_by_turn is not None:
            support_attack, support_health = support_by_turn[turn]
            total_attack += support_attack
            total_health += support_health
        combat_bonus = np.minimum(
            float(model["max_combat_spell_bonus"]), combat_spell_power * spells)
        power = np.sqrt(total_attack * total_health) * (1.0 + combat_bonus)

        # 同阶段对手与战斗抽样在所有组合中复用。
        opponent = expected_baseline_power(turn, model) * np.exp(
            float(model["opponent_log_sigma"]) * streams.opponent_z[turn])
        log_ratio = np.log(np.maximum(power, 1e-9)) - np.log(opponent)
        p_draw = float(model["draw_base"]) * np.exp(
            -np.abs(log_ratio) / float(model["draw_scale"]))
        p_win = (1.0 - p_draw) * sigmoid(log_ratio / float(model["battle_log_scale"]))
        u = streams.battle_u[turn]
        wins = u < p_win
        draws = (u >= p_win) & (u < p_win + p_draw)
        losses = ~(wins | draws)
        wins_by_turn[turn] = wins.copy()

        # 伤害仅为可解释的代理口径：阶段基础伤害 + 估计存活随从价值。
        margin = np.abs(log_ratio)
        survivors = np.clip(np.rint(7.0 * (1.0 - np.exp(-2.0 * margin))), 1, 7)
        tavern_tier = min(6, 1 + turn // 2)
        average_star = 1.5 + 0.25 * turn
        damage_value = tavern_tier + survivors * average_star
        damage_dealt = wins * damage_value
        damage_taken = losses * damage_value
        if damage_by_turn is not None:
            damage_by_turn[turn] = damage_taken

        combo_active = np.ones(n, dtype=bool)
        for active in active_by_core.values():
            combo_active &= active
        active_core_count = sum(active.sum() for active in active_by_core.values())

        win_count = int(wins.sum())
        ci_low, ci_high = wilson_interval(win_count, n, streams.z)
        if baseline_wins is None:
            paired_mean, paired_low, paired_high = 0.0, 0.0, 0.0
        else:
            paired_mean, paired_low, paired_high = paired_difference_ci(
                wins.astype(np.float64) - baseline_wins[turn].astype(np.float64), streams.z)

        rows.append({
            "scenario_id": scenario["id"],
            "scenario_name": scenario["display_name"],
            "family": scenario["family"],
            "turn": turn,
            "runs": n,
            "attack_mean": float(total_attack.mean()),
            "health_mean": float(total_health.mean()),
            "power_mean": float(power.mean()),
            "power_p10": float(np.quantile(power, 0.10)),
            "power_p50": float(np.quantile(power, 0.50)),
            "power_p90": float(np.quantile(power, 0.90)),
            "win_rate": win_count / n,
            "win_ci_low": ci_low,
            "win_ci_high": ci_high,
            "draw_rate": float(draws.mean()),
            "loss_rate": float(losses.mean()),
            "paired_win_diff_vs_baseline": paired_mean,
            "paired_diff_ci_low": paired_low,
            "paired_diff_ci_high": paired_high,
            "damage_dealt_mean": float(damage_dealt.mean()),
            "damage_taken_mean": float(damage_taken.mean()),
            "combo_active_rate": float(combo_active.mean()),
            "active_core_count_mean": float(active_core_count / n),
            "spells_mean": float(spells.mean()),
            "nagas_played_mean": float(nagas.mean()),
        })

        # 熔岩类保留只影响后续回合，避免把同一批临时增益在当前回合重复计算。
        core_attack += temp_attack * temp_retention
        core_health += temp_health * temp_retention

        if turn == turns:
            final_raw = {
                "power": power.copy(),
                "attack": total_attack.copy(),
                "health": total_health.copy(),
                "wins": wins.copy(),
            }

    return pd.DataFrame(rows), final_raw, wins_by_turn


def compute_interactions(turn_stats: pd.DataFrame, interactions: list[dict[str, str]]) -> pd.DataFrame:
    """计算胜率交互项与对数战力交互项，基线统一取无核心组。"""
    rates = turn_stats.pivot(index="turn", columns="scenario_id", values="win_rate")
    powers = turn_stats.pivot(index="turn", columns="scenario_id", values="power_p50")
    rows: list[dict[str, Any]] = []
    for item in interactions:
        for turn in rates.index:
            win_interaction = (
                rates.loc[turn, item["ab"]] - rates.loc[turn, item["a"]]
                - rates.loc[turn, item["b"]] + rates.loc[turn, "baseline"])
            log_power_interaction = (
                math.log(powers.loc[turn, item["ab"]]) - math.log(powers.loc[turn, item["a"]])
                - math.log(powers.loc[turn, item["b"]]) + math.log(powers.loc[turn, "baseline"]))
            rows.append({
                "interaction_id": item["id"],
                "interaction_name": item["display_name"],
                "turn": int(turn),
                "win_interaction": float(win_interaction),
                "win_interaction_pp": float(win_interaction * 100.0),
                "log_power_interaction": float(log_power_interaction),
            })
    return pd.DataFrame(rows)


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_family(turn_stats: pd.DataFrame, family: str, filename: str, chart_dir: Path) -> None:
    data = turn_stats[(turn_stats["family"] == family) | (turn_stats["scenario_id"] == "baseline")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    for scenario_id, group in data.groupby("scenario_id", sort=False):
        group = group.sort_values("turn")
        style = "--" if scenario_id == "baseline" else "-"
        width = 2.4 if scenario_id == "baseline" else 1.8
        axes[0].plot(group["turn"], group["power_p50"], style, linewidth=width,
                     label=group["scenario_name"].iloc[0])
        axes[1].plot(group["turn"], group["win_rate"] * 100.0, style, linewidth=width,
                     label=group["scenario_name"].iloc[0])
    axes[0].set_title(f"{family}：有效战力中位数")
    axes[1].set_title(f"{family}：对同阶段对手胜率")
    for ax in axes:
        ax.set_xlabel("回合")
        ax.set_xticks(sorted(data["turn"].unique()))
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("有效战力指数（P50）")
    axes[1].set_ylabel("胜率（%）")
    axes[1].legend(fontsize=8, loc="best")
    save_figure(fig, chart_dir / filename)


def plot_overview(summary: pd.DataFrame, chart_dir: Path) -> None:
    data = summary.sort_values("win_rate", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 11))
    y = np.arange(len(data))
    axes[0].barh(y, data["power_p50"], color="#4C78A8")
    axes[0].set_yticks(y, data["scenario_name"], fontsize=8)
    final_turn = int(summary["turn"].max())
    axes[0].set_xlabel(f"第{final_turn}回合有效战力中位数")
    axes[0].set_title("核心组合最终成长对比")
    axes[0].grid(axis="x", alpha=0.22)
    axes[1].barh(y, data["win_rate"] * 100.0, color="#F58518")
    axes[1].set_yticks(y, data["scenario_name"], fontsize=8)
    axes[1].set_xlabel(f"第{final_turn}回合胜率（%）")
    axes[1].set_title("核心组合最终胜率对比")
    axes[1].grid(axis="x", alpha=0.22)
    save_figure(fig, chart_dir / "02_核心组合最终对比.png")


def plot_interactions(interactions: pd.DataFrame, chart_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for interaction_id, group in interactions.groupby("interaction_id", sort=False):
        ax.plot(group["turn"], group["win_interaction_pp"], linewidth=1.9,
                label=group["interaction_name"].iloc[0])
    ax.axhline(0.0, color="#666666", linewidth=0.8)
    ax.set_title("核心交互收益曲线")
    ax.set_xlabel("回合")
    ax.set_ylabel("胜率交互项（百分点）")
    ax.set_xticks(sorted(interactions["turn"].unique()))
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, chart_dir / "03_核心交互收益曲线.png")


def plot_final_distribution(final_raw: dict[str, dict[str, np.ndarray]], names: dict[str, str],
                            chart_dir: Path, final_turn: int) -> None:
    selected = [
        "baseline", "blues", "blues_hammer", "blues_hammer_lava", "blues_hammer_corrupted",
        "daggerspine", "daggerspine_softheart_thaddius", "crusher", "crusher_recruiter",
        "athissa_vortex_softheart",
    ]
    selected = [s for s in selected if s in final_raw]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.boxplot([final_raw[s]["power"] for s in selected], tick_labels=[names[s] for s in selected],
               showfliers=False, whis=(10, 90))
    ax.set_yscale("log")
    ax.set_title(f"第{final_turn}回合有效战力分布（箱体为四分位，须线为P10—P90）")
    ax.set_ylabel("有效战力指数（对数坐标）")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.22)
    save_figure(fig, chart_dir / "04_最终战力分布.png")


def plot_arrival_curves(turn_stats: pd.DataFrame, chart_dir: Path) -> None:
    selected = [
        "blues_hammer", "blues_hammer_lava", "blues_hammer_corrupted",
        "daggerspine_softheart", "daggerspine_softheart_thaddius",
        "crusher_recruiter", "athissa_vortex", "athissa_vortex_softheart",
    ]
    data = turn_stats[turn_stats["scenario_id"].isin(selected)]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for scenario_id, group in data.groupby("scenario_id", sort=False):
        ax.plot(group["turn"], group["combo_active_rate"] * 100.0, linewidth=1.9,
                label=group["scenario_name"].iloc[0])
    ax.set_title("核心组合完整到手概率")
    ax.set_xlabel("回合")
    ax.set_ylabel("全部核心已到手（%）")
    ax.set_xticks(sorted(turn_stats["turn"].unique()))
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, chart_dir / "05_核心组合到手曲线.png")


def plot_growth_bands(turn_stats: pd.DataFrame, chart_dir: Path) -> None:
    selected = ["blues_hammer_lava", "blues_hammer_corrupted",
                "daggerspine_softheart_thaddius", "crusher_recruiter", "athissa_vortex_softheart"]
    data = turn_stats[turn_stats["scenario_id"].isin(selected)]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for scenario_id, group in data.groupby("scenario_id", sort=False):
        name = group["scenario_name"].iloc[0]
        line, = ax.plot(group["turn"], group["power_p50"], linewidth=2.0, label=name)
        ax.fill_between(group["turn"], group["power_p10"], group["power_p90"],
                        color=line.get_color(), alpha=0.12)
    ax.set_title("关键核心组合成长区间（P10—P50—P90）")
    ax.set_xlabel("回合")
    ax.set_ylabel("有效战力指数")
    ax.set_xticks(sorted(turn_stats["turn"].unique()))
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8)
    save_figure(fig, chart_dir / "06_关键组合成长区间.png")


def write_auto_analysis(
    path: Path,
    turn_stats: pd.DataFrame,
    summary: pd.DataFrame,
    interactions: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """根据本次真实输出自动生成结果摘要，避免报告数字与CSV不一致。"""
    final_turn = int(turn_stats["turn"].max())
    stages = metadata["stage_turns"]
    confidence = f"{metadata['confidence_level']:.0%}"
    top_win = summary.loc[summary["win_rate"].idxmax()]
    top_power = summary.loc[summary["power_p50"].idxmax()]
    baseline = summary.loc[summary["scenario_id"] == "baseline"].iloc[0]
    final_interactions = interactions[interactions["turn"] == final_turn].sort_values(
        "win_interaction_pp", ascending=False)
    selected_ids = [
        "baseline", "blues_hammer", "blues_hammer_lava", "blues_hammer_corrupted",
        "daggerspine_softheart", "daggerspine_softheart_thaddius",
        "crusher_recruiter", "athissa_softheart", "athissa_vortex_softheart",
    ]
    selected = summary[summary["scenario_id"].isin(selected_ids)].copy()
    selected["order"] = selected["scenario_id"].map({s: i for i, s in enumerate(selected_ids)})
    selected = selected.sort_values("order")

    lines = [
        "# 娜迦体系蒙特卡洛模拟分析报告",
        "",
        "> 本报告基于研究型代理模型，不是官方战斗复刻，不代表真实天梯胜率。所有数值结论仅对本次配置、随机种子和同阶段对手假设成立。",
        "",
        "## 1. 执行概况",
        "",
        f"- 核心组合：{metadata['scenario_count']} 个。",
        f"- 每组合独立成长路径：{metadata['runs_per_scenario']:,} 局。",
        f"- 总模拟量：{metadata['total_simulated_runs']:,} 局；每局 {metadata['turns']} 回合，共 {metadata['total_turn_observations']:,} 条回合级观测。",
        f"- 随机种子：{metadata['seed']}。",
        "- 对照方法：基础成长、基础资源、同阶段对手和战斗随机数跨组合复用；同名核心的到手与资源随机流也复用。",
        "",
        "## 2. 核心结果",
        "",
        f"第{final_turn}回合，模型内胜率最高的组合为 **{top_win['scenario_name']}**，胜率 {top_win['win_rate']*100:.2f}%（{confidence} Wilson区间 {top_win['win_ci_low']*100:.2f}%—{top_win['win_ci_high']*100:.2f}%）；有效战力中位数最高的组合为 **{top_power['scenario_name']}**，P50 为 {top_power['power_p50']:.2f}。无核心基准组同期胜率为 {baseline['win_rate']*100:.2f}%。",
        "",
        "胜率与战力排名不必完全一致：成长倍率、临时增益、战斗非线性以及极端分布都会改变属性向胜率的转化。",
        "",
        "### 关键组合最终指标",
        "",
        f"| 组合 | 胜率 | {confidence}置信区间 | 配对胜率差 | 战力P10 | 战力P50 | 战力P90 | 完整到手率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in selected.iterrows():
        lines.append(
            f"| {r['scenario_name']} | {r['win_rate']*100:.2f}% | {r['win_ci_low']*100:.2f}%—{r['win_ci_high']*100:.2f}% | "
            f"{r['paired_win_diff_vs_baseline']*100:+.2f}pp | {r['power_p10']:.1f} | {r['power_p50']:.1f} | {r['power_p90']:.1f} | {r['combo_active_rate']*100:.1f}% |")

    stage_ids = ["baseline", "blues_hammer_lava", "blues_hammer_corrupted",
                 "daggerspine_softheart_thaddius", "crusher_recruiter", "athissa_vortex_softheart"]
    stage_ids = [scenario_id for scenario_id in stage_ids if scenario_id in set(turn_stats["scenario_id"])]
    stage_data = turn_stats[turn_stats["scenario_id"].isin(stage_ids)]
    lines.extend([
        "",
        "## 3. 前中后期曲线分析",
        "",
        "每格依次为“胜率 / 有效战力P50”，用于同时观察属性成长与其战斗转化。",
        "",
        "| 组合 | " + " | ".join(f"第{turn}回合" for turn in stages) + " |",
        "|---|" + "---:|" * len(stages),
    ])
    for scenario_id in stage_ids:
        group = stage_data[stage_data["scenario_id"] == scenario_id].set_index("turn")
        name = group["scenario_name"].iloc[0]
        cells = []
        for stage_turn in stages:
            r = group.loc[stage_turn]
            cells.append(f"{r['win_rate']*100:.2f}% / {r['power_p50']:.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.extend(["", "### 各阶段模型内领先组合", ""])
    for stage_turn in stages:
        stage = turn_stats[turn_stats["turn"] == stage_turn]
        leader = stage.loc[stage["win_rate"].idxmax()]
        base = stage[stage["scenario_id"] == "baseline"].iloc[0]
        lines.append(
            f"- 第{stage_turn}回合：**{leader['scenario_name']}**胜率最高，为{leader['win_rate']*100:.2f}%；"
            f"同期基准组为{base['win_rate']*100:.2f}%。")

    lines.extend(["", "### 关键组合强度跃迁", ""])
    for scenario_id in stage_ids[1:]:
        group = stage_data[stage_data["scenario_id"] == scenario_id].sort_values("turn")
        if len(group) < 2:
            continue
        power_gains = group["power_p50"].pct_change() * 100.0
        win_gains = group["win_rate"].diff() * 100.0
        power_index = power_gains.idxmax()
        win_index = win_gains.idxmax()
        power_turn = int(group.loc[power_index, "turn"])
        win_turn = int(group.loc[win_index, "turn"])
        spread = float(group.iloc[-1]["power_p90"] - group.iloc[-1]["power_p10"])
        lines.append(
            f"- **{group['scenario_name'].iloc[0]}**：最大相对战力增幅在第{power_turn}回合（{power_gains.loc[power_index]:+.2f}%），"
            f"最大胜率跃迁在第{win_turn}回合（{win_gains.loc[win_index]:+.2f}pp）；最终P90—P10区间为{spread:.2f}。")

    lines.extend([
        "",
        "阶段领先顺序会随核心到手窗口改变。前期强势不等于后期上限高；若最大增幅集中在核心完整到手后的少数回合，调优时应同时检查过渡战力和成型后的乘区叠加。",
        "",
        "## 4. 核心交互分析",
        "",
        "交互项定义为 I = W(AB) - W(A) - W(B) + W(0)。正值表示组合收益超过双方单独收益之和，负值表示收益重叠或存在替代。",
        "",
        "| 交互组合 | 最终回合交互项 | 全曲线最大值 | 最大交互出现回合 |",
        "|---|---:|---:|---:|",
    ])
    for interaction_id, group in interactions.groupby("interaction_id", sort=False):
        final_row = group[group["turn"] == final_turn].iloc[0]
        max_row = group.loc[group["win_interaction_pp"].idxmax()]
        lines.append(
            f"| {final_row['interaction_name']} | {final_row['win_interaction_pp']:+.2f}pp | "
            f"{max_row['win_interaction_pp']:+.2f}pp | 第{int(max_row['turn'])}回合 |")

    strongest_interaction = final_interactions.iloc[0]
    weakest_interaction = final_interactions.iloc[-1]
    lines.extend([
        "",
        f"最终回合正向交互最明显的是 **{strongest_interaction['interaction_name']}**（{strongest_interaction['win_interaction_pp']:+.2f} 个百分点）；最弱的是 **{weakest_interaction['interaction_name']}**（{weakest_interaction['win_interaction_pp']:+.2f} 个百分点）。该指标用于定位组合联动，不应脱离单卡基础强度单独解读。",
        "",
        "## 5. 成长与稳定性解读",
        "",
        "- 成长曲线同时给出P10、P50和P90。P90与P10差距越大，说明核心到手、资源抽样和成长路径造成的分化越明显。",
        "- 完整到手率用于区分‘核心本身弱’与‘组合难以凑齐’：高强度、低到手率的组合主要带来方差和极端对局，不等同于稳定强势。",
        "- 蓝调类模型含累计施放二次项；滑矛、碎地者和主母类以资源驱动的线性成长为主；熔岩与腐蚀侍从分别通过临时增益保留和成长承载放大改变曲线形状。",
        "- 本模型中的同阶段对手以无核心理论成长为锚点，因此胜率表达的是相对基准强度，不是真实玩家环境中的预测胜率。",
        "",
        "## 6. 数值策划建议",
        "",
        "1. 优先调整高交互组合的共同乘区，而不是只削弱单卡身材；否则可能无法限制组合上限。",
        "2. 对P50尚可但P90过高的组合，应优先检查临时增益保留、倍率放大和资源频次，而不是全面下调基础成长。",
        "3. 对完整到手率低且中期胜率下降明显的组合，可分别测试核心星级、到手窗口和过渡战力，区分获取问题与数值问题。",
        "4. 后续接入真实版本时，应替换配置中的身材、资源、成长和到手分布，并用实战记录校准对手池与战斗映射后重新运行。",
        "",
        "## 7. 文件索引与复现",
        "",
        "- `results/turn_stats.csv`：全部组合逐回合指标。",
        "- `results/stage_summary.csv`：配置的阶段快照汇总。",
        "- `results/final_summary.csv`：最终回合汇总。",
        "- `results/interactions.csv`：交互项逐回合结果。",
        "- `results/run_metadata.json`：样本量、种子、配置哈希与运行环境。",
        "- `charts/`：成长、胜率、交互、到手率和最终分布图。",
        "- 复现命令：`python naga_monte_carlo.py --config naga_config.json --output-dir .`",
        "",
        f"运行时间：{metadata['completed_at']}；配置SHA-256：{metadata['config_sha256']}。",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_simulation(config_path: Path, output_dir: Path, runs_override: int | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(config_text)
    model = config["model"]
    if runs_override is not None:
        if runs_override <= 0:
            raise ValueError("runs_override 必须为正整数")
        model["runs_per_scenario"] = int(runs_override)
    runs = int(model["runs_per_scenario"])
    turns = int(model["turns"])
    stages = stage_turns(model)
    seed = int(model["seed"])
    if runs < 1:
        raise ValueError("runs_per_scenario 必须为正整数")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir = output_dir / "results"
    chart_dir = output_dir / "charts"
    result_dir.mkdir(exist_ok=True)
    chart_dir.mkdir(exist_ok=True)
    configure_chinese_font()

    streams = RandomStreams(model=model, cores=config["cores"], runs=runs, seed=seed)
    all_stats: list[pd.DataFrame] = []
    final_raw: dict[str, dict[str, np.ndarray]] = {}
    baseline_wins: dict[int, np.ndarray] | None = None

    scenarios = config["scenarios"]
    if not scenarios or scenarios[0]["id"] != "baseline":
        raise ValueError("配置中的第一个组合必须是 baseline，用于对手锚点与配对差值")

    for index, scenario in enumerate(scenarios, start=1):
        stats, raw, wins = simulate_scenario(scenario, config["cores"], streams, baseline_wins)
        if scenario["id"] == "baseline":
            baseline_wins = wins
        all_stats.append(stats)
        final_raw[scenario["id"]] = raw
        last = stats.iloc[-1]
        print(f"[{index:02d}/{len(scenarios)}] {scenario['display_name']}："
              f"最终胜率 {last['win_rate']*100:.2f}%｜P50战力 {last['power_p50']:.1f}", flush=True)

    turn_stats = pd.concat(all_stats, ignore_index=True)
    summary = turn_stats[turn_stats["turn"] == turns].copy().reset_index(drop=True)
    interactions = compute_interactions(turn_stats, config["interactions"])
    turn_stats.to_csv(result_dir / "turn_stats.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    summary.to_csv(result_dir / "final_summary.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    stage_summary = turn_stats[turn_stats["turn"].isin(stages)].copy()
    stage_summary.to_csv(result_dir / "stage_summary.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    interactions.to_csv(result_dir / "interactions.csv", index=False, encoding="utf-8-sig", float_format="%.8f")

    names = {s["id"]: s["display_name"] for s in scenarios}
    for family in sorted({s["family"] for s in scenarios if s["family"] != "通用"}):
        filename_map = {
            "蓝调体系": "01a_蓝调体系成长与胜率.png",
            "滑矛体系": "01b_滑矛体系成长与胜率.png",
            "碎地者体系": "01c_碎地者体系成长与胜率.png",
            "主母体系": "01d_主母体系成长与胜率.png",
        }
        plot_family(turn_stats, family, filename_map[family], chart_dir)
    plot_overview(summary, chart_dir)
    plot_interactions(interactions, chart_dir)
    plot_final_distribution(final_raw, names, chart_dir, turns)
    plot_arrival_curves(turn_stats, chart_dir)
    plot_growth_bands(turn_stats, chart_dir)

    metadata = {
        "model_name": model["name"],
        "model_version": model["version"],
        "model_boundary": "研究型代理模型；非官方战斗复刻；不代表真实天梯胜率",
        "scenario_count": len(scenarios),
        "runs_per_scenario": runs,
        "total_simulated_runs": len(scenarios) * runs,
        "turns": turns,
        "stage_turns": list(stages),
        "confidence_level": streams.confidence_level,
        "total_turn_observations": len(scenarios) * runs * turns,
        "seed": seed,
        "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": matplotlib.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (result_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_auto_analysis(output_dir / "模拟分析报告.md", turn_stats, summary, interactions, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    return metadata


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="娜迦核心组合成长—战斗代理蒙特卡洛模拟")
    parser.add_argument("--config", type=Path, default=script_dir / "naga_config.json")
    parser.add_argument("--output-dir", type=Path, default=script_dir)
    parser.add_argument("--runs", type=int, default=None, help="覆盖每个组合的模拟局数；正式配置为40000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_simulation(args.config.resolve(), args.output_dir.resolve(), args.runs)


if __name__ == "__main__":
    main()
