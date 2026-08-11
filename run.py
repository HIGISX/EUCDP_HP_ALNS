#!/usr/bin/env python3
"""Run the minimal reproducible LNS/ALNS/HP-ALNS comparison."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from src.algorithms.alns import solve_alns
from src.algorithms.eucdp_halns import solve_eucdp_halns
from src.algorithms.lns import solve_lns
from src.core.validator import validate_solution
from src.utils.io import load_instance


SOLVERS = {"LNS": solve_lns, "ALNS": solve_alns, "HP-ALNS": solve_eucdp_halns}
SUMMARY_FIELDS = [
    "instance", "method", "run", "seed", "iterations", "cost", "runtime_s",
    "feasible", "ev_routes", "uav_customers", "ev_distance", "uav_distance",
]


def instance_paths(spec: str) -> list[Path]:
    path = Path(spec)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if files:
            return files
    raise FileNotFoundError(f"No JSON instance found at: {spec}")


def save_solution(path: Path, instance_id: str, method: str, run_id: int, seed: int, solution, report: dict) -> None:
    payload = {
        "instance": instance_id,
        "method": method,
        "run": run_id,
        "seed": seed,
        "cost": report["total_cost"],
        "ev_routes": solution.ev_routes,
        "uav_customers": sorted(solution.uav_customers),
        "metadata": {
            "initialization": solution.metadata.get("initialization", ""),
            "runtime": solution.metadata.get("runtime", ""),
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_history(path: Path, history: list[float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "best_cost"])
        writer.writerows(enumerate(history))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", default="data/c-B-20-k4-s1.json", help="One JSON file or a directory of JSON files.")
    parser.add_argument("--methods", nargs="+", choices=SOLVERS, default=list(SOLVERS))
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    output = Path(args.output)
    solutions_dir = output / "solutions"
    histories_dir = output / "histories"
    solutions_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for path in instance_paths(args.instances):
        instance = load_instance(path)
        for method in args.methods:
            for run_id in range(args.repeats):
                seed = args.seed + run_id
                start = time.perf_counter()
                solution = SOLVERS[method](instance, instance.params, seed=seed, iterations=args.iterations)
                runtime = time.perf_counter() - start
                report = validate_solution(solution, instance, raise_error=True)
                stem = f"{instance.instance_id}__{method.replace('-', '_')}__r{run_id}"
                save_solution(solutions_dir / f"{stem}.json", instance.instance_id, method, run_id, seed, solution, report)
                save_history(histories_dir / f"{stem}.csv", list(solution.metadata.get("history", [report["total_cost"]])))
                rows.append({
                    "instance": instance.instance_id,
                    "method": method,
                    "run": run_id,
                    "seed": seed,
                    "iterations": args.iterations,
                    "cost": report["total_cost"],
                    "runtime_s": runtime,
                    "feasible": report["is_feasible"],
                    "ev_routes": report["num_ev_routes"],
                    "uav_customers": report["num_uav_customers"],
                    "ev_distance": report["ev_distance"],
                    "uav_distance": report["uav_distance"],
                })
                print(f"{instance.instance_id:18s} {method:7s} run={run_id} cost={report['total_cost']:.3f}")

    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved reproducible outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
