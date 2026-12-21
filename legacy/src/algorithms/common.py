#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared algorithm helpers."""

from __future__ import annotations

import math
import random
from typing import Callable

from src.core.cost import build_distance_matrix, compute_total_cost
from src.core.solution import Instance, Solution
from src.core.validator import validate_solution


def finalize_solution(
    solution: Solution,
    instance: Instance,
    method: str,
    seed: int | None = None,
    params: dict | None = None,
) -> Solution:
    solution.ev_routes = [route for route in solution.ev_routes if len(route) > 2]
    solution.uav_customers = set(solution.uav_customers)
    solution.total_cost = compute_total_cost(solution, instance, params)
    solution.metadata = dict(solution.metadata or {})
    solution.metadata.update({"method": method, "seed": seed})
    validate_solution(solution, instance, params=params, raise_error=True)
    return solution


def nearest_insertion_routes(customers: set[int], instance: Instance, params: dict | None = None) -> list[list[int]]:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    remain = set(customers)
    routes: list[list[int]] = []
    while remain:
        route = [0]
        load = 0.0
        while True:
            candidates = [node for node in remain if load + instance.demands[node - 1] <= p["Q_ev"]]
            if not candidates:
                break
            node = min(candidates, key=lambda j: dmat[route[-1], j])
            route.append(node)
            load += instance.demands[node - 1]
            remain.remove(node)
        route.append(0)
        if len(route) <= 2 and remain:
            node = remain.pop()
            route = [0, node, 0]
        routes.append(route)
    return routes


def random_removal(solution: Solution, n_remove: int) -> tuple[list[int], Solution]:
    sol = solution.copy()
    nodes = [node for route in sol.ev_routes for node in route[1:-1]] + list(sol.uav_customers)
    random.shuffle(nodes)
    removed = nodes[:n_remove]
    removed_set = set(removed)
    sol.ev_routes = [[node for node in route if node == 0 or node not in removed_set] for route in sol.ev_routes]
    sol.ev_routes = [route for route in sol.ev_routes if len(route) > 2]
    sol.uav_customers -= removed_set
    return removed, sol


def worst_removal(solution: Solution, instance: Instance, n_remove: int) -> tuple[list[int], Solution]:
    dmat = build_distance_matrix(instance)
    scores = []
    for route in solution.ev_routes:
        for pos in range(1, len(route) - 1):
            node = route[pos]
            delta = dmat[route[pos - 1], node] + dmat[node, route[pos + 1]] - dmat[route[pos - 1], route[pos + 1]]
            scores.append((node, delta))
    for node in solution.uav_customers:
        scores.append((node, 2.0 * dmat[0, node]))
    scores.sort(key=lambda item: item[1], reverse=True)
    removed_set = {node for node, _ in scores[:n_remove]}
    sol = solution.copy()
    sol.ev_routes = [[node for node in route if node == 0 or node not in removed_set] for route in sol.ev_routes]
    sol.ev_routes = [route for route in sol.ev_routes if len(route) > 2]
    sol.uav_customers -= removed_set
    return list(removed_set), sol


def shaw_removal(solution: Solution, instance: Instance, n_remove: int) -> tuple[list[int], Solution]:
    dmat = build_distance_matrix(instance)
    nodes = [node for route in solution.ev_routes for node in route[1:-1]] + list(solution.uav_customers)
    if not nodes:
        return [], solution.copy()
    removed = [random.choice(nodes)]
    while len(removed) < n_remove:
        candidates = [node for node in nodes if node not in removed]
        if not candidates:
            break
        removed.append(min(candidates, key=lambda node: min(dmat[node, r] for r in removed)))
    removed_set = set(removed)
    sol = solution.copy()
    sol.ev_routes = [[node for node in route if node == 0 or node not in removed_set] for route in sol.ev_routes]
    sol.ev_routes = [route for route in sol.ev_routes if len(route) > 2]
    sol.uav_customers -= removed_set
    return removed, sol


def best_ev_insertion(solution: Solution, node: int, instance: Instance, params: dict | None = None) -> Solution:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    best_route_idx = None
    best_pos = None
    best_inc = math.inf
    for ridx, route in enumerate(solution.ev_routes):
        load = sum(instance.demands[n - 1] for n in route[1:-1])
        if load + instance.demands[node - 1] > p["Q_ev"]:
            continue
        for pos in range(1, len(route)):
            inc = dmat[route[pos - 1], node] + dmat[node, route[pos]] - dmat[route[pos - 1], route[pos]]
            if inc < best_inc:
                best_route_idx, best_pos, best_inc = ridx, pos, inc
    sol = solution.copy()
    if best_route_idx is None:
        sol.ev_routes.append([0, node, 0])
    else:
        sol.ev_routes[best_route_idx].insert(best_pos, node)
    sol.uav_customers.discard(node)
    return sol


def regret_repair(removed: list[int], partial: Solution, instance: Instance, allow_uav: bool = True) -> Solution:
    sol = partial.copy()
    dmat = build_distance_matrix(instance)
    p = instance.params
    for node in removed:
        best_sol = best_ev_insertion(sol, node, instance)
        best_cost = compute_total_cost(best_sol, instance)
        if allow_uav and instance.demands[node - 1] <= p["Q_uav"] and 2.0 * dmat[0, node] <= p["L_uav"]:
            uav_sol = sol.copy()
            uav_sol.uav_customers.add(node)
            uav_cost = compute_total_cost(uav_sol, instance)
            if uav_cost < best_cost:
                best_sol, best_cost = uav_sol, uav_cost
        sol = best_sol
    return sol


def two_opt_route(route: list[int], instance: Instance) -> list[int]:
    if len(route) <= 4:
        return route[:]
    dmat = build_distance_matrix(instance)
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                old = dmat[best[i - 1], best[i]] + dmat[best[j], best[j + 1]]
                new = dmat[best[i - 1], best[j]] + dmat[best[i], best[j + 1]]
                if new + 1e-9 < old:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best


def apply_2opt_all(solution: Solution, instance: Instance) -> Solution:
    sol = solution.copy()
    sol.ev_routes = [two_opt_route(route, instance) for route in sol.ev_routes]
    return sol


DestroyOp = Callable[[Solution, Instance, int], tuple[list[int], Solution]]
