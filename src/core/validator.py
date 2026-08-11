#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified feasibility validator."""

from __future__ import annotations

from collections import Counter

from src.core.cost import build_distance_matrix, compute_total_cost
from src.core.solution import Instance, Solution


def validate_solution(
    solution: Solution,
    instance: Instance,
    params: dict | None = None,
    raise_error: bool = False,
    tol: float = 1e-6,
) -> dict:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    errors: list[str] = []
    ev_nodes: list[int] = []
    ev_distance = 0.0

    for ridx, route in enumerate(solution.ev_routes):
        if len(route) < 2 or route[0] != 0 or route[-1] != 0:
            errors.append(f"route_closure: EV route {ridx} is not depot-closed: {route}")
        inner = route[1:-1]
        invalid = [node for node in inner if node < 1 or node > instance.n]
        if invalid:
            errors.append(f"invalid_customer: route {ridx} has invalid nodes {invalid}")
        load = sum(instance.demands[node - 1] for node in inner if 1 <= node <= instance.n)
        if load > p["Q_ev"] + tol:
            errors.append(f"ev_capacity: route {ridx} load {load:.6g} > {p['Q_ev']:.6g}")
        if len(route) >= 2:
            ev_distance += sum(dmat[route[i], route[i + 1]] for i in range(len(route) - 1))
        ev_nodes.extend(inner)

    uav_customers = set(solution.uav_customers)
    invalid_uavs = [node for node in uav_customers if node < 1 or node > instance.n]
    if invalid_uavs:
        errors.append(f"invalid_customer: UAV has invalid nodes {invalid_uavs}")

    uav_distance = 0.0
    for node in uav_customers:
        if 1 <= node <= instance.n:
            round_trip = 2.0 * dmat[0, node]
            uav_distance += round_trip
            if instance.demands[node - 1] > p["Q_uav"] + tol:
                errors.append(f"uav_payload: node {node} demand {instance.demands[node - 1]:.6g} > {p['Q_uav']:.6g}")
            if round_trip > p["L_uav"] + tol:
                errors.append(f"uav_endurance: node {node} distance {round_trip:.6g} > {p['L_uav']:.6g}")

    served = ev_nodes + list(uav_customers)
    counts = Counter(served)
    missing = [node for node in range(1, instance.n + 1) if counts[node] == 0]
    duplicate = [node for node, count in sorted(counts.items()) if count > 1]
    if missing:
        errors.append(f"missing_customer: {missing}")
    if duplicate:
        errors.append(f"duplicate_customer: {duplicate}")

    total_cost = compute_total_cost(solution, instance, p)
    if raise_error and errors:
        raise ValueError("; ".join(errors))
    return {
        "is_feasible": not errors,
        "feasible": not errors,
        "errors": errors,
        "num_ev_routes": sum(1 for route in solution.ev_routes if len(route) > 2),
        "num_uav_customers": len(uav_customers),
        "ev_distance": float(ev_distance),
        "uav_distance": float(uav_distance),
        "total_cost": total_cost,
    }

