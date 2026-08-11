#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standard ALNS baseline wrapper."""

from __future__ import annotations

import time

import eucdp_solver_ALNS as old_alns

from src.algorithms.common import finalize_solution
from src.core.solution import Instance, Solution
from src.utils.seed import set_seed


def solve_alns(instance: Instance, params: dict | None = None, seed: int | None = None, iterations: int = 50000) -> Solution:
    set_seed(seed)
    p = params or instance.params
    start = time.time()
    routes, uavs, _, history = old_alns.solve_ALNS(instance.depot, instance.customers, instance.demands, instance.li, p, iters=iterations)
    sol = Solution([list(r) for r in routes], set(uavs), metadata={"method": "ALNS", "history": history, "runtime": time.time() - start})
    return finalize_solution(sol, instance, "ALNS", seed, p)
