#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified EV-UAV solution and instance structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Instance:
    instance_id: str
    depot: np.ndarray
    customers: np.ndarray
    demands: np.ndarray
    li: np.ndarray
    params: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.demands))


@dataclass
class Solution:
    ev_routes: list[list[int]]
    uav_customers: set[int]
    total_cost: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "Solution":
        return Solution(
            ev_routes=[route[:] for route in self.ev_routes],
            uav_customers=set(self.uav_customers),
            total_cost=self.total_cost,
            metadata=dict(self.metadata or {}),
        )


def normalize_solution(solution: Solution) -> Solution:
    """Remove empty EV routes and normalize UAV customer container to set."""
    routes = [list(route) for route in solution.ev_routes if len(route) > 2]
    uavs = set(solution.uav_customers)
    return Solution(routes, uavs, solution.total_cost, dict(solution.metadata or {}))

