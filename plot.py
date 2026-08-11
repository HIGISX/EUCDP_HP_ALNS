#!/usr/bin/env python3
"""Plot route assignments and convergence from newly generated outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.solution import Solution
from src.utils.io import load_instance


COLORS = {"LNS": "#4C78A8", "ALNS": "#F58518", "HP-ALNS": "#B33A3A"}


def read_history(path: Path) -> tuple[list[int], list[float]]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["iteration"]) for row in rows], [float(row["best_cost"]) for row in rows]


def plot_convergence(histories_dir: Path, instance_id: str, figure_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    found = False
    for method in ["LNS", "ALNS", "HP-ALNS"]:
        matches = sorted(histories_dir.glob(f"{instance_id}__{method.replace('-', '_')}__r*.csv"))
        if not matches:
            continue
        x, y = read_history(matches[0])
        ax.plot(x, y, lw=1.5, color=COLORS[method], label=method)
        found = True
    if not found:
        raise FileNotFoundError(f"No histories found for {instance_id}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best objective value")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{instance_id}__convergence.png", dpi=300)
    fig.savefig(figure_dir / f"{instance_id}__convergence.pdf")
    plt.close(fig)


def plot_routes(instance_path: Path, solutions_dir: Path, figure_dir: Path) -> None:
    instance = load_instance(instance_path)
    files = []
    for method in ["LNS", "ALNS", "HP-ALNS"]:
        matches = sorted(solutions_dir.glob(f"{instance.instance_id}__{method.replace('-', '_')}__r*.json"))
        if matches:
            files.append((method, matches[0]))
    if not files:
        raise FileNotFoundError(f"No solutions found for {instance.instance_id}")

    fig, axes = plt.subplots(1, len(files), figsize=(4.4 * len(files), 4.1), squeeze=False)
    for ax, (method, path) in zip(axes[0], files):
        payload = json.loads(path.read_text(encoding="utf-8"))
        solution = Solution(payload["ev_routes"], set(payload["uav_customers"]), payload["cost"])
        color = COLORS[method]
        ax.scatter(instance.customers[:, 0], instance.customers[:, 1], s=18, c="#B8B8B8", zorder=1)
        for route in solution.ev_routes:
            points = [instance.depot if node == 0 else instance.customers[node - 1] for node in route]
            ax.plot([p[0] for p in points], [p[1] for p in points], color=color, lw=1.0, alpha=0.8, zorder=2)
        if solution.uav_customers:
            ids = sorted(solution.uav_customers)
            pts = instance.customers[[node - 1 for node in ids]]
            for point in pts:
                ax.plot([instance.depot[0], point[0]], [instance.depot[1], point[1]], "--", color="#1F77B4", lw=0.8, alpha=0.65)
            ax.scatter(pts[:, 0], pts[:, 1], marker="^", s=32, c="#1F77B4", edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter(*instance.depot, marker="*", s=110, c="#111111", edgecolors="white", linewidths=0.4, zorder=4)
        ax.set_title(f"{method}\nCost = {payload['cost']:.2f}")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figure_dir / f"{instance.instance_id}__routes.png", dpi=300)
    fig.savefig(figure_dir / f"{instance.instance_id}__routes.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="data/c-B-20-k4-s1.json")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    instance_path = Path(args.instance)
    instance = load_instance(instance_path)
    figure_dir = Path(args.figures)
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_routes(instance_path, Path(args.output) / "solutions", figure_dir)
    plot_convergence(Path(args.output) / "histories", instance.instance_id, figure_dir)
    print(f"Saved figures to {figure_dir.resolve()}")


if __name__ == "__main__":
    main()
