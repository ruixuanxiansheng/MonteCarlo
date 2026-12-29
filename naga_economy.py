"""固定运营策略的金币、核心成型和承伤实验。"""
from __future__ import annotations

import numpy as np

from naga_monte_carlo import RandomStreams, simulate_scenario, stable_seed, stage_turns


def shop_paths(streams, tiers, settings, policy):
    """按回合处理升本、购买与刷新，记录各路径的成型条件。"""
    n, turns = streams.runs, streams.turns
    core_ids = sorted(tiers, key=tiers.get, reverse=True)
    never = turns + 1
    arrivals = {core: np.full(n, never, dtype=int) for core in core_ids}
    level = np.ones(n, dtype=int)
    support_count = np.zeros(n, dtype=int)
    total_cost = np.zeros(n, dtype=int)
    search_cost = np.zeros(n, dtype=int)
    support, spending = {}, {}
    buy = settings["buy_cost"]
    refresh = settings["refresh_cost"]

    for turn in range(1, turns + 1):
        budget = min(settings["gold_cap"], settings["starting_gold"] + turn - 1)
        gold = np.full(n, budget, dtype=int)
        for target, planned in enumerate(policy["upgrade_turns"], start=2):
            if turn >= planned:
                cost = settings["upgrade_cost"][str(target)]
                upgrade = (level == target - 1) & (gold >= cost)
                gold[upgrade] -= cost
                level[upgrade] = target
                search_cost[upgrade] += cost

        support_bought = (gold >= buy) & (turn <= policy["reserve_support_through"])
        gold[support_bought] -= buy
        active_shop = np.ones(n, dtype=bool)
        for shop in range(policy["max_refreshes"] + 1):
            if shop:
                missing_eligible = np.logical_or.reduce([
                    (arrivals[core] == never) & (level >= tiers[core]) for core in core_ids
                ])
                active_shop &= (gold >= refresh + buy) & missing_eligible
                gold[active_shop] -= refresh
                search_cost[active_shop] += refresh
            purchased = np.zeros(n, dtype=bool)
            for core in core_ids:
                rng = np.random.default_rng(stable_seed(streams.seed, "shop", turn, shop, core))
                found = rng.random(n) < settings["shop_hit_probability"][core]
                choose = (active_shop & ~purchased & (gold >= buy) & found
                          & (level >= tiers[core]) & (arrivals[core] == never))
                gold[choose] -= buy
                search_cost[choose] += buy
                arrivals[core][choose] = turn
                purchased |= choose

        buy_support = (gold >= buy) & ~support_bought
        gold[buy_support] -= buy
        support_count += support_bought | buy_support
        total_cost += budget - gold
        attack, health = settings["support_stats"]
        support[turn] = (support_count * attack, support_count * health)
        spending[turn] = (total_cost.copy(), search_cost.copy())

    return arrivals, support, spending


def evaluate_policy(streams: RandomStreams, scenario, cores, card_tiers, settings, policy):
    arrivals, support, spending = shop_paths(streams, card_tiers, settings, policy)
    damage = {}
    _, _, wins = simulate_scenario(scenario, cores, streams, arrivals_override=arrivals,
                                   support_by_turn=support, damage_by_turn=damage)
    formation_turn = np.maximum.reduce(list(arrivals.values()))
    health = np.full(streams.runs, settings["starting_health"], dtype=float)
    complete = np.zeros(streams.runs, dtype=bool)
    damage_before = np.zeros(streams.runs)
    gold_at_formation = np.zeros(streams.runs, dtype=int)
    search_at_formation = np.zeros(streams.runs, dtype=int)
    rows = []
    for turn in range(1, streams.turns + 1):
        precombat_alive = health > 0
        newly_complete = precombat_alive & (formation_turn == turn)
        complete |= newly_complete
        total_cost, search_cost = spending[turn]
        gold_at_formation[newly_complete] = total_cost[newly_complete]
        search_at_formation[newly_complete] = search_cost[newly_complete]
        damage_before += damage[turn] * (precombat_alive & ~complete)
        health -= damage[turn] * precombat_alive
        rows.append({
            "turn": turn,
            "formation_rate": float(complete.mean()),
            "survival_rate": float((health > 0).mean()),
            "eliminated_before_formation_rate": float(((health <= 0) & ~complete).mean()),
            "win_rate_among_alive": float(wins[turn][precombat_alive].mean()) if precombat_alive.any() else None,
        })

    summary = dict(rows[-1])
    for threshold, name in ((0.50, "t50"), (0.80, "t80")):
        summary[name] = next((row["turn"] for row in rows if row["formation_rate"] >= threshold), None)
    for values, key in ((gold_at_formation, "total_gold_at_formation_mean"),
                        (search_at_formation, "core_search_gold_at_formation_mean"),
                        (damage_before, "damage_before_formation_mean")):
        summary[key] = float(values[complete].mean()) if complete.any() else None
    early = rows[stage_turns(streams.model)[0] - 1]
    summary["early_win_rate_among_alive"] = early["win_rate_among_alive"]
    return rows, summary
