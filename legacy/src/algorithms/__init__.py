"""Algorithm wrappers using the unified solution interface."""

from src.algorithms.alns import solve_alns
from src.algorithms.coalns import solve_coalns
from src.algorithms.eucdp_halns import solve_eucdp_halns
from src.algorithms.ev_only import solve_ev_only
from src.algorithms.lns import solve_lns
from src.algorithms.uav_greedy import solve_uav_greedy


__all__ = [
    "solve_alns",
    "solve_coalns",
    "solve_eucdp_halns",
    "solve_ev_only",
    "solve_lns",
    "solve_uav_greedy",
]
