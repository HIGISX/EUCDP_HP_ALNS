#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified EUCDP objective."""

from __future__ import annotations

import numpy as np

from src.core.solution import Instance, Solution


def build_distance_matrix(instance: Instance) -> np.ndarray:
    pts = np.vstack([instance.depot, instance.customers])
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def compute_total_cost(solution: Solution, instance: Instance, params: dict | None = None) -> float:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    total = 0.0
    for route in solution.ev_routes:
        if len(route) > 2:
            total += p["f_ev"]
            total += sum(p["a_ev"] * p["rho"] * dmat[route[i], route[i + 1]]
                         for i in range(len(route) - 1))
    for node in solution.uav_customers:
        total += p["f_uav"] + 2.0 * p["a_uav"] * dmat[0, node]
    return float(total)


def route_distance(route: list[int], instance: Instance) -> float:
    dmat = build_distance_matrix(instance)
    return float(sum(dmat[route[i], route[i + 1]] for i in range(len(route) - 1)))

