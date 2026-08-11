#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared objective and feasibility checks for EUCDP solutions."""

from collections import Counter


def compute_total_cost(routes_ev, uav_nodes, dmat, p):
    """Compute the unified EUCDP objective used by MILP and heuristics."""
    cost = 0.0
    for route in routes_ev:
        if len(route) > 2:
            cost += p["f_ev"]
            cost += sum(
                p["a_ev"] * p["rho"] * dmat[route[i], route[i + 1]]
                for i in range(len(route) - 1)
            )
    for node in uav_nodes:
        cost += p["f_uav"] + p["a_uav"] * 2.0 * dmat[0, node]
    return cost


def compute_objective(routes_ev, uav_nodes, dmat, p):
    """Backward-compatible alias for the unified objective."""
    return compute_total_cost(routes_ev, uav_nodes, dmat, p)


def validate_solution(routes_ev, uav_nodes, dmat, q, p, tol=1e-6):
    """Validate service assignment, EV capacity, UAV range/capacity, and cost."""
    n = len(q)
    errors = []

    ev_nodes = []
    ev_loads = []
    for ridx, route in enumerate(routes_ev):
        if len(route) < 2 or route[0] != 0 or route[-1] != 0:
            errors.append(f"EV route {ridx} is not depot-closed: {route}")
        inner = route[1:-1]
        if any(node == 0 for node in inner):
            errors.append(f"EV route {ridx} contains depot inside the route: {route}")
        invalid = [node for node in inner if node < 1 or node > n]
        if invalid:
            errors.append(f"EV route {ridx} contains invalid customer ids: {invalid}")
        load = sum(q[node - 1] for node in inner if 1 <= node <= n)
        ev_loads.append(float(load))
        if load > p["Q_ev"] + tol:
            errors.append(f"EV route {ridx} exceeds capacity: {load:.6g} > {p['Q_ev']:.6g}")
        ev_nodes.extend(inner)

    invalid_uav = [node for node in uav_nodes if node < 1 or node > n]
    if invalid_uav:
        errors.append(f"UAV assignment contains invalid customer ids: {invalid_uav}")

    for node in uav_nodes:
        if 1 <= node <= n:
            round_trip = 2.0 * dmat[0, node]
            if round_trip > p["L_uav"] + tol:
                errors.append(f"UAV node {node} exceeds range: {round_trip:.6g} > {p['L_uav']:.6g}")
            if q[node - 1] > p["Q_uav"] + tol:
                errors.append(f"UAV node {node} exceeds payload: {q[node - 1]:.6g} > {p['Q_uav']:.6g}")

    served = ev_nodes + list(uav_nodes)
    counts = Counter(served)
    missing = [node for node in range(1, n + 1) if counts[node] == 0]
    duplicate = [node for node, count in sorted(counts.items()) if count > 1]
    if missing:
        errors.append(f"Missing customers: {missing}")
    if duplicate:
        errors.append(f"Duplicate service assignments: {duplicate}")

    objective = compute_total_cost(routes_ev, uav_nodes, dmat, p)
    return {
        "feasible": not errors,
        "objective": objective,
        "errors": errors,
        "ev_route_loads": ev_loads,
        "num_ev_routes": sum(1 for route in routes_ev if len(route) > 2),
        "num_uav_nodes": len(uav_nodes),
    }
