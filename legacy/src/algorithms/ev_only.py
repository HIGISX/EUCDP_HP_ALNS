#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EV-only baseline."""

from __future__ import annotations

from src.algorithms.common import finalize_solution, nearest_insertion_routes
from src.core.solution import Instance, Solution
from src.utils.seed import set_seed


def solve_ev_only(instance: Instance, params: dict | None = None, seed: int | None = None) -> Solution:
    set_seed(seed)
    p = params or instance.params
    customers = set(range(1, instance.n + 1))
    sol = Solution(nearest_insertion_routes(customers, instance, p), set(), metadata={"method": "EV-only"})
    return finalize_solution(sol, instance, "EV-only", seed, p)
