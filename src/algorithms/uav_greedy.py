#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UAV-greedy + EV routing baseline."""

from __future__ import annotations

from src.algorithms.common import finalize_solution, nearest_insertion_routes
from src.core.cost import build_distance_matrix
from src.core.solution import Instance, Solution
from src.utils.seed import set_seed


def solve_uav_greedy(instance: Instance, params: dict | None = None, seed: int | None = None) -> Solution:
    set_seed(seed)
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    selected: list[int] = []
    scored = []
    for node in range(1, instance.n + 1):
        if instance.demands[node - 1] <= p["Q_uav"] and 2.0 * dmat[0, node] <= p["L_uav"]:
            ev_single = 2.0 * p["a_ev"] * p["rho"] * dmat[0, node]
            uav_cost = p["f_uav"] + 2.0 * p["a_uav"] * dmat[0, node]
            delta = ev_single - uav_cost
            if delta > 0:
                scored.append((node, delta))
    scored.sort(key=lambda item: item[1], reverse=True)
    selected = [node for node, _ in scored]
    remaining = set(range(1, instance.n + 1)) - set(selected)
    sol = Solution(
        nearest_insertion_routes(remaining, instance, p),
        set(selected),
        metadata={
            "method": "UAV-greedy",
            "num_uav_feasible": len(scored),
            "num_uav_selected": len(selected),
        },
    )
    return finalize_solution(sol, instance, "UAV-greedy", seed, p)
