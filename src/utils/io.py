#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project IO helpers."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import numpy as np

from src.core.solution import Instance


def ensure_result_dirs() -> None:
    for path in ["results/raw", "results/summary", "results/figures", "results/logs"]:
        os.makedirs(path, exist_ok=True)


def infer_structure(instance_id: str) -> str:
    if instance_id.startswith("rc-"):
        return "mixed"
    if instance_id.startswith("r-"):
        return "random"
    if instance_id.startswith("c-"):
        return "clustered"
    return "unknown"


def infer_n(instance_id: str) -> int | None:
    match = re.search(r"-B-(\d+)-", instance_id)
    return int(match.group(1)) if match else None


def infer_seed(instance_id: str) -> int | None:
    match = re.search(r"-s(\d+)$", instance_id)
    return int(match.group(1)) if match else None


def load_instance(path: str | Path) -> Instance:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    instance_id = data.get("meta", {}).get("name", Path(path).stem)
    depot = np.array([data["depot"]["x"], data["depot"]["y"]], dtype=float)
    customers = np.array([[c["x"], c["y"]] for c in data["customers"]], dtype=float)
    demands = np.array([c["q"] for c in data["customers"]], dtype=float)
    li = np.array([c.get("li", 0) for c in data["customers"]], dtype=float)
    return Instance(
        instance_id=instance_id,
        depot=depot,
        customers=customers,
        demands=demands,
        li=li,
        params=dict(data["params"]),
        metadata={
            "path": str(path),
            "structure": infer_structure(instance_id),
            "n": infer_n(instance_id) or len(customers),
            "seed_instance": infer_seed(instance_id),
        },
    )


def list_instance_files(data_dir: str | Path, include_large: bool = False) -> list[Path]:
    root = Path(data_dir)
    files = [p for p in sorted(root.glob("*.json")) if "summary" not in p.name]
    if include_large and (root / "large").exists():
        files += [p for p in sorted((root / "large").glob("*.json")) if "summary" not in p.name]
    return files


def append_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

