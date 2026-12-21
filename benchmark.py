"""The 27 synthetic benchmarks, their generation rules and feasibility checks."""
import csv
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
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


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)


def load_instance(path: str | Path) -> Instance:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    instance_id = data.get('meta', {}).get('name', Path(path).stem)
    depot = np.array([data['depot']['x'], data['depot']['y']], dtype=float)
    customers = np.array([[c['x'], c['y']] for c in data['customers']], dtype=float)
    demands = np.array([c['q'] for c in data['customers']], dtype=float)
    li = np.array([c.get('li', 0) for c in data['customers']], dtype=float)
    if any(c['id'] != i for i, c in enumerate(data['customers'], 1)):
        raise ValueError('Customer IDs must be consecutive and start at 1')
    if np.any(demands > data['params']['Q_ev']):
        raise ValueError('The heuristic requires every customer to fit an empty EV')
    return Instance(instance_id=instance_id, depot=depot, customers=customers, demands=demands, li=li, params=dict(data['params']), metadata={'path': str(path), 'structure': instance_id.split('-')[0], 'n': len(customers), 'seed_instance': data['meta']['seed']})


def build_distance_matrix(instance: Instance) -> np.ndarray:
    if hasattr(instance, '_fixed_dist'):
        return instance._fixed_dist
    pts = np.vstack([instance.depot, instance.customers])
    diff = pts[:, None, :] - pts[None, :, :]
    instance._fixed_dist = np.sqrt(np.sum(diff ** 2, axis=2))
    return instance._fixed_dist


def compute_total_cost(solution: Solution, instance: Instance, params: dict | None=None) -> float:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    total = 0.0
    for route in solution.ev_routes:
        if len(route) > 2:
            total += p['f_ev']
            total += sum((p['a_ev'] * p['rho'] * dmat[route[i], route[i + 1]] for i in range(len(route) - 1)))
    for node in solution.uav_customers:
        total += p['f_uav'] + 2.0 * p['a_uav'] * dmat[0, node]
    return float(total)


def validate_solution(solution: Solution, instance: Instance, params: dict | None=None, raise_error: bool=False, tol: float=1e-06) -> dict:
    p = params or instance.params
    dmat = build_distance_matrix(instance)
    errors: list[str] = []
    ev_nodes: list[int] = []
    ev_distance = 0.0
    for ridx, route in enumerate(solution.ev_routes):
        if len(route) < 2 or route[0] != 0 or route[-1] != 0:
            errors.append(f'route_closure: EV route {ridx} is not depot-closed: {route}')
        inner = route[1:-1]
        invalid = [node for node in inner if node < 1 or node > instance.n]
        if invalid:
            errors.append(f'invalid_customer: route {ridx} has invalid nodes {invalid}')
        load = sum((instance.demands[node - 1] for node in inner if 1 <= node <= instance.n))
        if load > p['Q_ev'] + tol:
            errors.append(f"ev_capacity: route {ridx} load {load:.6g} > {p['Q_ev']:.6g}")
        if not invalid and len(route) >= 2 and route[0] == route[-1] == 0:
            ev_distance += sum((dmat[route[i], route[i + 1]] for i in range(len(route) - 1)))
        ev_nodes.extend(inner)
    uav_customers = set(solution.uav_customers)
    invalid_uavs = [node for node in uav_customers if node < 1 or node > instance.n]
    if invalid_uavs:
        errors.append(f'invalid_customer: UAV has invalid nodes {invalid_uavs}')
    uav_distance = 0.0
    for node in uav_customers:
        if 1 <= node <= instance.n:
            round_trip = 2.0 * dmat[0, node]
            uav_distance += round_trip
            if instance.demands[node - 1] > p['Q_uav'] + tol:
                errors.append(f"uav_payload: node {node} demand {instance.demands[node - 1]:.6g} > {p['Q_uav']:.6g}")
            if round_trip > p['L_uav'] + tol:
                errors.append(f"uav_endurance: node {node} distance {round_trip:.6g} > {p['L_uav']:.6g}")
    served = ev_nodes + list(uav_customers)
    counts = Counter(served)
    missing = [node for node in range(1, instance.n + 1) if counts[node] == 0]
    duplicate = [node for node, count in sorted(counts.items()) if count > 1]
    if missing:
        errors.append(f'missing_customer: {missing}')
    if duplicate:
        errors.append(f'duplicate_customer: {duplicate}')
    total_cost = compute_total_cost(solution, instance, p) if not errors else math.inf
    if raise_error and errors:
        raise ValueError('; '.join(errors))
    return {'is_feasible': not errors, 'feasible': not errors, 'errors': errors, 'num_ev_routes': sum((1 for route in solution.ev_routes if len(route) > 2)), 'num_uav_customers': len(uav_customers), 'ev_distance': float(ev_distance), 'uav_distance': float(uav_distance), 'total_cost': total_cost}


def _rng(seed: int):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    return rng


def sample_points(n, dist, D, seed):
    rng = _rng(seed)
    if dist == 'r':
        pts = rng.uniform(0, D, size=(n, 2))
    elif dist == 'c':
        K = max(2, n // 8)
        centers = rng.uniform(0.15 * D, 0.85 * D, size=(K, 2))
        sigma = rng.uniform(8.0, 12.0, size=K)
        choices = rng.integers(0, K, size=n)
        pts = np.empty((n, 2))
        for i in range(n):
            c = centers[choices[i]]
            s = sigma[choices[i]]
            for _ in range(1000):
                p = rng.normal(loc=c, scale=s, size=2)
                if 0 <= p[0] <= D and 0 <= p[1] <= D:
                    pts[i] = p
                    break
            else:
                pts[i] = np.clip(rng.normal(loc=c, scale=s, size=2), 0, D)
    elif dist == 'rc':
        n1 = n // 2
        n2 = n - n1
        pts_r = rng.uniform(0, D, size=(n1, 2))
        K = max(2, n2 // 8)
        centers = rng.uniform(0.15 * D, 0.85 * D, size=(K, 2))
        sigma = rng.uniform(8.0, 12.0, size=K)
        choices = rng.integers(0, K, size=n2)
        pts_c = np.empty((n2, 2))
        for i in range(n2):
            c = centers[choices[i]]
            s = sigma[choices[i]]
            for _ in range(1000):
                p = rng.normal(loc=c, scale=s, size=2)
                if 0 <= p[0] <= D and 0 <= p[1] <= D:
                    pts_c[i] = p
                    break
            else:
                pts_c[i] = np.clip(rng.normal(loc=c, scale=s, size=2), 0, D)
        pts = np.vstack([pts_r, pts_c])
    else:
        raise ValueError("dist must be in {'r','c','rc'}")
    pts = np.round(pts, 1)
    seen = set()
    for i in range(n):
        key = (pts[i, 0], pts[i, 1])
        tries = 0
        while key in seen and tries < 20:
            pts[i] += rng.uniform(-0.2, 0.2, size=2)
            pts[i] = np.clip(pts[i], 0, D)
            key = (round(float(pts[i, 0]), 1), round(float(pts[i, 1]), 1))
            tries += 1
        pts[i] = (round(float(pts[i, 0]), 1), round(float(pts[i, 1]), 1))
        seen.add((pts[i, 0], pts[i, 1]))
    return pts.astype(float)


def compute_distances(depot, pts):
    all_pts = np.vstack([depot.reshape(1, 2), pts])
    diff = all_pts[:, None, :] - all_pts[None, :, :]
    dmat = np.sqrt(np.sum(diff ** 2, axis=2))
    d0i = dmat[0, 1:]
    return (dmat, d0i)


def generate_demands(n, seed):
    rng = _rng(seed + 7)
    return rng.integers(1, 11, size=n)


def tune_uav_feasibility(q, d0i, Q_uav, L_init, pi_min, pi_max, max_iter=6):
    L = L_init
    for _ in range(max_iter):
        li = ((q <= Q_uav) & (2.0 * d0i <= L)).astype(int)
        pi = li.mean()
        if pi < pi_min:
            L *= 1.1
        elif pi > pi_max:
            L *= 0.9
        else:
            break
    return (li, float(L))


def calibrate_Qev(sumq, pi, target_k):
    gamma_hat = max(0.2, min(0.6, float(pi)))
    Qev = int(math.floor((1.0 - gamma_hat) * sumq / target_k * 0.95))
    return max(Qev, 1)



def check_data():
    """Reconstruct all 27 inputs from the manifest without changing the files."""
    with open('instances.csv', newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter((r['layout'], int(r['n'])) for r in rows)
    expected = {(s, n): 3 for s in ('r', 'c', 'rc') for n in (20, 50, 100)}
    paths = {f.stem for f in Path('data').glob('*.json')}
    if counts != expected or len(paths) != 27 or paths != {r['id'] for r in rows}:
        raise ValueError('Manifest does not match the 3 x 3 x 3 benchmark design')
    for row in rows:
        n, seed = int(row['n']), int(row['seed'])
        layout = row['layout']
        k = {20: 4, 50: 6, 100: 8}[n]
        name = f'{layout}-B-{n}-k{k}-s{seed}'
        x = load_instance(Path('data', name + '.json'))
        pts = sample_points(n, layout, 100., seed + 1)
        q = generate_demands(n, seed + 2)
        _, radii = compute_distances(np.array([50., 50.]), pts)
        flags, limit = tune_uav_feasibility(q, radii, 16, 2 * np.percentile(radii, 65), .4, .6)
        capacity = calibrate_Qev(q.sum(), flags.mean(), k)
        p = x.params
        if not all((
            name == x.instance_id == row['id'], x.metadata['seed_instance'] == seed,
            np.array_equal(x.depot, [50., 50.]), np.array_equal(x.customers, pts),
            np.array_equal(x.demands, q), np.array_equal(x.li, flags),
            0.4 <= flags.mean() <= 0.6, int(row['demand']) == q.sum(),
            math.isclose(float(row['eligible_fraction']), flags.mean()),
            math.isclose(limit, p['L_uav']), math.isclose(limit, float(row['L_uav'])),
            p['Q_ev'] == capacity == int(row['Q_ev']),
            [p[a] for a in ('a_ev', 'a_uav', 'rho', 'f_ev', 'f_uav', 'Q_uav')] == [7, 1.2, 1.3, 120, 0, 16],
        )):
            raise ValueError(f'Input or manifest differs from reconstruction for {name}')
    print('Verified 27 benchmark instances against generation rules and instances.csv.')


if __name__ == '__main__':
    check_data()
