#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portfolio-based hybrid ALNS (HP-ALNS) for the EUCDP.

This is the paper-facing optimized algorithm candidate. It wraps the shared
Co-ALNS engine with portfolio seeding and route-aware EV/UAV rebalancing.
"""

from __future__ import annotations

from src.algorithms.coalns import solve_coalns
from src.core.solution import Instance, Solution


def solve_eucdp_halns(
    instance: Instance,
    params: dict | None = None,
    seed: int | None = None,
    iterations: int = 50000,
    diagnostics_path: str | None = None,
    diagnostics_interval: int = 500,
    instance_id: str | None = None,
    run_id: int | None = None,
    service_rebalance_interval: int = 1000,
    service_rebalance_max_moves: int = 2,
) -> Solution:
    """Solve EUCDP with portfolio seeding and route-aware rebalancing."""
    branch_iterations = max(50, min(1000, max(1, iterations // 5)))
    return solve_coalns(
        instance,
        params=params,
        seed=seed,
        iterations=iterations,
        enable_uavize=False,
        enable_deuavize=False,
        eucdp_hybrid_mode=True,
        route_aware_switching=True,
        service_rebalance_interval=service_rebalance_interval,
        service_rebalance_max_moves=service_rebalance_max_moves,
        portfolio_branch_iterations=branch_iterations,
        diagnostics_path=diagnostics_path,
        diagnostics_interval=diagnostics_interval,
        instance_id=instance_id,
        run_id=run_id,
    )
