#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wrapper for existing LNS using the unified interface."""

from __future__ import annotations

import time

import eucdp_solver_LNS as old_lns

from src.algorithms.common import finalize_solution
from src.core.solution import Instance, Solution
from src.utils.seed import set_seed


def solve_lns(instance: Instance, params: dict | None = None, seed: int | None = None, iterations: int = 50000) -> Solution:
    set_seed(seed)
    p = params or instance.params
    start = time.time()
    routes, uavs, _, history = old_lns.solve_LNS(instance.depot, instance.customers, instance.demands, instance.li, p, iters=iterations)
    sol = Solution([list(r) for r in routes], set(uavs), metadata={"method": "LNS", "history": history, "runtime": time.time() - start})
    return finalize_solution(sol, instance, "LNS", seed, p)
