#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Co-ALNS implemented as a configurable superset of standard ALNS."""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict

from src.algorithms.alns import solve_alns
from src.algorithms.common import (
    apply_2opt_all,
    best_ev_insertion,
    finalize_solution,
    random_removal,
    regret_repair,
    shaw_removal,
    worst_removal,
)
from src.algorithms.ev_only import solve_ev_only
from src.algorithms.lns import solve_lns
from src.algorithms.uav_greedy import solve_uav_greedy
from src.core.cost import build_distance_matrix, compute_total_cost
from src.core.solution import Instance, Solution
from src.core.validator import validate_solution
from src.utils.io import append_csv
from src.utils.seed import set_seed


def uav_aware_initial_solution(instance: Instance) -> Solution:
    p = instance.params
    dmat = build_distance_matrix(instance)
    uavs = set()
    remaining = set(range(1, instance.n + 1))
    for node in range(1, instance.n + 1):
        feasible = instance.demands[node - 1] <= p["Q_uav"] and 2.0 * dmat[0, node] <= p["L_uav"]
        if feasible:
            ev_single = p["f_ev"] + 2.0 * p["a_ev"] * p["rho"] * dmat[0, node]
            uav_cost = p["f_uav"] + 2.0 * p["a_uav"] * dmat[0, node]
            if uav_cost < ev_single:
                uavs.add(node)
                remaining.discard(node)
    from src.algorithms.common import nearest_insertion_routes
    return Solution(nearest_insertion_routes(remaining, instance), uavs, metadata={"initialization": "uav_aware"})


def move_ev_to_uav(solution: Solution, node: int) -> Solution:
    sol = solution.copy()
    sol.ev_routes = [[x for x in route if x == 0 or x != node] for route in sol.ev_routes]
    sol.ev_routes = [route for route in sol.ev_routes if len(route) > 2]
    sol.uav_customers.add(node)
    return sol


def route_aware_move_ev_to_uav(solution: Solution, node: int, instance: Instance) -> Solution:
    sol = move_ev_to_uav(solution, node)
    return apply_2opt_all(sol, instance)


def safe_uavize(solution: Solution, instance: Instance, epsilon: float = 1e-6) -> tuple[Solution, int, float]:
    p = instance.params
    dmat = build_distance_matrix(instance)
    current = solution.copy()
    accepted = 0
    total_delta = 0.0
    improved = True
    while improved:
        improved = False
        base_cost = compute_total_cost(current, instance)
        for route in list(current.ev_routes):
            for node in list(route[1:-1]):
                if instance.demands[node - 1] > p["Q_uav"] or 2.0 * dmat[0, node] > p["L_uav"]:
                    continue
                candidate = move_ev_to_uav(current, node)
                report = validate_solution(candidate, instance)
                if not report["is_feasible"]:
                    continue
                delta = report["total_cost"] - base_cost
                if delta < -epsilon:
                    current = candidate
                    accepted += 1
                    total_delta += delta
                    improved = True
                    break
            if improved:
                break
    return current, accepted, total_delta


def route_aware_service_rebalance(
    solution: Solution,
    instance: Instance,
    epsilon: float = 1e-6,
    max_moves: int | None = None,
) -> tuple[Solution, int, float]:
    p = instance.params
    dmat = build_distance_matrix(instance)
    current = solution.copy()
    accepted = 0
    total_delta = 0.0

    while max_moves is None or accepted < max_moves:
        base_cost = compute_total_cost(current, instance)
        best_candidate = None
        best_delta = 0.0

        ev_nodes = [node for route in current.ev_routes for node in route[1:-1]]
        for node in ev_nodes:
            if instance.demands[node - 1] > p["Q_uav"] or 2.0 * dmat[0, node] > p["L_uav"]:
                continue
            candidate = route_aware_move_ev_to_uav(current, node, instance)
            report = validate_solution(candidate, instance)
            if not report["is_feasible"]:
                continue
            delta = report["total_cost"] - base_cost
            if delta < best_delta:
                best_candidate = candidate
                best_delta = delta

        for node in list(current.uav_customers):
            candidate = apply_2opt_all(best_ev_insertion(current, node, instance), instance)
            report = validate_solution(candidate, instance)
            if not report["is_feasible"]:
                continue
            delta = report["total_cost"] - base_cost
            if delta < best_delta:
                best_candidate = candidate
                best_delta = delta

        if best_candidate is None or best_delta >= -epsilon:
            break
        current = best_candidate
        accepted += 1
        total_delta += best_delta

    return current, accepted, total_delta


def safe_deuavize(solution: Solution, instance: Instance, epsilon: float = 1e-6) -> tuple[Solution, int, float]:
    current = solution.copy()
    accepted = 0
    total_delta = 0.0
    improved = True
    while improved:
        improved = False
        base_cost = compute_total_cost(current, instance)
        for node in list(current.uav_customers):
            candidate = best_ev_insertion(current, node, instance)
            report = validate_solution(candidate, instance)
            if not report["is_feasible"]:
                continue
            delta = report["total_cost"] - base_cost
            if delta < -epsilon:
                current = candidate
                accepted += 1
                total_delta += delta
                improved = True
                break
    return current, accepted, total_delta


def repair_and_intensify(solution: Solution, instance: Instance, enable_deuavize: bool = True) -> Solution:
    sol = apply_2opt_all(solution, instance)
    if enable_deuavize:
        sol, _, _ = safe_deuavize(sol, instance)
    return sol


def solve_coalns(
    instance: Instance,
    params: dict | None = None,
    seed: int | None = None,
    iterations: int = 50000,
    removal_fraction: float = 0.2,
    cooling_rate: float = 0.9992,
    initial_temperature_ratio: float = 0.01,
    stagnation_limit: int = 10000,
    enable_uav_aware_init: bool = True,
    enable_uavize: bool = True,
    enable_deuavize: bool = True,
    adaptive_accept: bool = True,
    state_aware_accept: bool = True,
    adaptive_weight: bool = True,
    best_of_initializations: bool = False,
    seed_with_alns: bool = False,
    eucdp_hybrid_mode: bool = False,
    route_aware_switching: bool = False,
    service_rebalance_interval: int = 250,
    service_rebalance_max_moves: int = 3,
    portfolio_branch_iterations: int | None = None,
    enable_internal_fallback: bool = False,
    repair_interval: int = 500,
    diagnostics_path: str | None = None,
    diagnostics_interval: int = 500,
    instance_id: str | None = None,
    run_id: int | None = None,
) -> Solution:
    set_seed(seed)
    old_params = instance.params
    instance.params = dict(params or instance.params)
    start = time.time()
    method_name = (
        "Co-ALNS-P" if enable_internal_fallback
        else "HP-ALNS" if eucdp_hybrid_mode
        else "Co-ALNS-seeded" if seed_with_alns
        else "Co-ALNS-best-init" if best_of_initializations
        else "Co-ALNS"
    )

    if eucdp_hybrid_mode:
        branch_iters = max(1, portfolio_branch_iterations or iterations)
        lns_seed = solve_lns(instance, instance.params, seed=seed, iterations=max(1, iterations))
        alns_seed = solve_alns(instance, instance.params, seed=seed, iterations=max(1, iterations))
        uav_branch = solve_coalns(
            instance,
            instance.params,
            seed=seed,
            iterations=branch_iters,
            enable_uav_aware_init=True,
            enable_uavize=True,
            enable_deuavize=True,
            adaptive_accept=True,
            state_aware_accept=True,
            adaptive_weight=True,
            route_aware_switching=False,
        )
        candidates = [
            lns_seed,
            alns_seed,
            uav_branch,
            uav_aware_initial_solution(instance),
            solve_ev_only(instance, instance.params, seed=seed),
            solve_uav_greedy(instance, instance.params, seed=seed),
        ]
        current = min(candidates, key=lambda sol: compute_total_cost(sol, instance))
        source = current.metadata.get("initialization") or current.metadata.get("method", "unknown")
        current = current.copy()
        current.metadata["initialization"] = f"hybrid_best_of:{source}"
    elif best_of_initializations:
        candidates = [
            uav_aware_initial_solution(instance),
            solve_ev_only(instance, instance.params, seed=seed),
            solve_uav_greedy(instance, instance.params, seed=seed),
        ]
        current = min(candidates, key=lambda sol: compute_total_cost(sol, instance))
        source = current.metadata.get("initialization") or current.metadata.get("method", "unknown")
        current = current.copy()
        current.metadata["initialization"] = f"best_of:{source}"
    elif seed_with_alns:
        current = solve_alns(instance, instance.params, seed=seed, iterations=max(1, iterations // 3))
        current.metadata["initialization"] = "alns_seeded"
    elif enable_uav_aware_init:
        current = uav_aware_initial_solution(instance)
    else:
        current = solve_ev_only(instance, instance.params, seed=seed)
        current.metadata["initialization"] = "ev_only"

    current.total_cost = compute_total_cost(current, instance)
    best = current.copy()
    history = [best.total_cost]

    ops = [
        ("random_removal", lambda sol, n: random_removal(sol, n)),
        ("worst_removal", lambda sol, n: worst_removal(sol, instance, n)),
        ("shaw_removal", lambda sol, n: shaw_removal(sol, instance, n)),
    ]
    weights = [1.0 for _ in ops]
    scores = [0.0 for _ in ops]
    stats = defaultdict(lambda: {"selected": 0, "improved": 0, "accepted": 0, "invalid": 0, "delta_sum": 0.0})
    T = max(1e-9, current.total_cost * initial_temperature_ratio)
    no_improve = 0
    diag_rows: list[dict] = []

    for it in range(1, iterations + 1):
        op_idx = random.choices(range(len(ops)), weights=weights)[0]
        op_name, op = ops[op_idx]
        stats[op_name]["selected"] += 1
        n_remove = max(1, int(removal_fraction * instance.n * max(0.05, (1.0 - it / iterations) ** 0.5)))
        removed, partial = op(current, n_remove)
        candidate = regret_repair(removed, partial, instance, allow_uav=enable_uav_aware_init)

        if enable_uavize:
            candidate, count, delta_sum = safe_uavize(candidate, instance)
            if count:
                stats["uavize"]["selected"] += count
                stats["uavize"]["accepted"] += count
                stats["uavize"]["improved"] += count
                stats["uavize"]["delta_sum"] += delta_sum
        if enable_deuavize:
            candidate, count, delta_sum = safe_deuavize(candidate, instance)
            if count:
                stats["deuavize"]["selected"] += count
                stats["deuavize"]["accepted"] += count
                stats["deuavize"]["improved"] += count
                stats["deuavize"]["delta_sum"] += delta_sum
        if repair_interval and it % repair_interval == 0:
            candidate = repair_and_intensify(candidate, instance, enable_deuavize=enable_deuavize)
        if route_aware_switching and service_rebalance_interval and it % service_rebalance_interval == 0:
            candidate, count, delta_sum = route_aware_service_rebalance(
                candidate,
                instance,
                max_moves=service_rebalance_max_moves,
            )
            if count:
                stats["route_aware_rebalance"]["selected"] += count
                stats["route_aware_rebalance"]["accepted"] += count
                stats["route_aware_rebalance"]["improved"] += count
                stats["route_aware_rebalance"]["delta_sum"] += delta_sum

        report = validate_solution(candidate, instance)
        if not report["is_feasible"]:
            stats[op_name]["invalid"] += 1
            no_improve += 1
            continue
        candidate_cost = report["total_cost"]
        delta = candidate_cost - current.total_cost
        gamma = 1.0
        if state_aware_accept:
            gamma += 0.02 * (len(candidate.uav_customers) / max(1, instance.n))
        if adaptive_accept:
            accept = delta < 0 or (delta > 0 and random.random() < math.exp(-delta / max(1e-9, T * gamma)))
        else:
            accept = delta < 0

        stats[op_name]["delta_sum"] += delta
        if delta < 0:
            stats[op_name]["improved"] += 1
        if accept:
            current = candidate
            current.total_cost = candidate_cost
            stats[op_name]["accepted"] += 1
            if candidate_cost < best.total_cost:
                best = candidate.copy()
                best.total_cost = candidate_cost
                scores[op_idx] += 10.0
                no_improve = 0
            else:
                scores[op_idx] += 2.0
                no_improve += 1
        else:
            no_improve += 1

        if adaptive_weight and it % 200 == 0:
            total_score = sum(scores)
            if total_score > 0:
                weights = [max(0.05, 0.8 * w + 0.2 * (s / total_score)) for w, s in zip(weights, scores)]
            scores = [0.0 for _ in ops]
        if it % 100 == 0:
            T *= cooling_rate
        if diagnostics_path and (it == 1 or it % diagnostics_interval == 0 or it == iterations):
            for idx, (name, _) in enumerate(ops):
                s = stats[name]
                diag_rows.append({
                    "instance_id": instance_id or instance.instance_id,
                    "method": method_name,
                    "run_id": run_id if run_id is not None else "",
                    "iteration": it,
                    "operator_name": name,
                    "operator_type": "destroy_repair",
                    "selected_count": s["selected"],
                    "improved_count": s["improved"],
                    "accepted_count": s["accepted"],
                    "invalid_count": s["invalid"],
                    "avg_delta": s["delta_sum"] / s["selected"] if s["selected"] else 0.0,
                    "acceptance_rate": s["accepted"] / s["selected"] if s["selected"] else 0.0,
                    "improvement_rate": s["improved"] / s["selected"] if s["selected"] else 0.0,
                    "current_weight": weights[idx],
                    "current_temperature": T,
                    "current_cost": current.total_cost,
                    "best_cost": best.total_cost,
                    "no_improve": no_improve,
                    "initialization": current.metadata.get("initialization", ""),
                })
            for name in ["uavize", "deuavize", "route_aware_rebalance"]:
                s = stats[name]
                diag_rows.append({
                    "instance_id": instance_id or instance.instance_id,
                    "method": method_name,
                    "run_id": run_id if run_id is not None else "",
                    "iteration": it,
                    "operator_name": name,
                    "operator_type": "local_search",
                    "selected_count": s["selected"],
                    "improved_count": s["improved"],
                    "accepted_count": s["accepted"],
                    "invalid_count": s["invalid"],
                    "avg_delta": s["delta_sum"] / s["selected"] if s["selected"] else 0.0,
                    "acceptance_rate": s["accepted"] / s["selected"] if s["selected"] else 0.0,
                    "improvement_rate": s["improved"] / s["selected"] if s["selected"] else 0.0,
                    "current_weight": "",
                    "current_temperature": T,
                    "current_cost": current.total_cost,
                    "best_cost": best.total_cost,
                    "no_improve": no_improve,
                    "initialization": current.metadata.get("initialization", ""),
                })
        history.append(best.total_cost)
        if no_improve >= stagnation_limit:
            break

    pool = [best]
    if enable_internal_fallback:
        pool.extend([
            solve_ev_only(instance, instance.params, seed=seed),
            solve_uav_greedy(instance, instance.params, seed=seed),
        ])
    if route_aware_switching:
        rebalanced, _, _ = route_aware_service_rebalance(best, instance)
        pool.append(rebalanced)
    best = min(pool, key=lambda sol: compute_total_cost(sol, instance))
    returned_cost = compute_total_cost(best, instance)
    best_so_far_cost = min(history) if history else returned_cost
    best.metadata.update({
        "method": method_name,
        "history": history,
        "runtime": time.time() - start,
        "returns_best_so_far": returned_cost <= best_so_far_cost + 1e-6,
        "returned_cost": returned_cost,
        "parameters": {
            "iterations": iterations,
            "removal_fraction": removal_fraction,
            "cooling_rate": cooling_rate,
            "initial_temperature_ratio": initial_temperature_ratio,
            "stagnation_limit": stagnation_limit,
            "enable_uav_aware_init": enable_uav_aware_init,
            "enable_uavize": enable_uavize,
            "enable_deuavize": enable_deuavize,
            "adaptive_accept": adaptive_accept,
            "state_aware_accept": state_aware_accept,
            "adaptive_weight": adaptive_weight,
            "best_of_initializations": best_of_initializations,
            "seed_with_alns": seed_with_alns,
            "eucdp_hybrid_mode": eucdp_hybrid_mode,
            "route_aware_switching": route_aware_switching,
            "service_rebalance_interval": service_rebalance_interval,
            "service_rebalance_max_moves": service_rebalance_max_moves,
            "portfolio_branch_iterations": portfolio_branch_iterations,
            "enable_internal_fallback": enable_internal_fallback,
        },
        "best_history_cost": best_so_far_cost,
    })
    if diagnostics_path and diag_rows:
        append_csv(diagnostics_path, diag_rows, [
            "instance_id", "method", "run_id", "iteration", "operator_name", "operator_type",
            "selected_count", "improved_count", "accepted_count", "invalid_count",
            "avg_delta", "acceptance_rate", "improvement_rate", "current_weight",
            "current_temperature", "current_cost", "best_cost", "no_improve", "initialization",
        ])
    try:
        return finalize_solution(best, instance, best.metadata["method"], seed, instance.params)
    finally:
        instance.params = old_params
