"""Exact small-instance optima and single-factor scenarios for Tables 5 to 7."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

from functools import lru_cache
from math import floor
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from benchmark import load_instance, build_distance_matrix

SCENARIOS = {
    'original': [1], 'EV_rate': [5.6, 8.4], 'UAV_rate': [0.6, 1.8],
    'fixed': [60, 180], 'payload': [5, 8], 'flight': [0.8, 1.2],
    'capacity': [0.8, 1.2], 'Euclidean': [1], 'Manhattan': [1],
    'EV_range': [1.0, 1.05, 1.2],
}


def solve(x, name, value):
    """Find the shortest depot tour per feasible subset and solve set partitioning."""
    if x.n != 20 or min(x.demands) <= 0:
        raise ValueError('This exact routine is for 20 customers with positive demands.')
    p, q = x.params, x.demands
    d = build_distance_matrix(x)
    air = 2 * d[0, 1:]
    ground = d * p['rho']
    if name == 'Euclidean':
        ground = d
    elif name == 'Manhattan':
        points = np.vstack([x.depot, x.customers])
        ground = np.abs(points[:, None] - points).sum(axis=2)
    limit = 2 * max(ground[0]) * value if name == 'EV_range' else np.inf
    rate = value if name == 'EV_rate' else p['a_ev']
    uav_rate = value if name == 'UAV_rate' else p['a_uav']
    fixed = value if name == 'fixed' else p['f_ev']
    cap = floor(p['Q_ev'] * value) if name == 'capacity' else p['Q_ev']
    payload = value if name == 'payload' else p['Q_uav']
    flight = p['L_uav'] * value if name == 'flight' else p['L_uav']
    eligible = (q <= payload) & (air <= flight)
    row = dict(instance=x.instance_id, scenario=f'{name}_{value}', capacity=cap,
               eligible=int(eligible.sum()))
    if ((q > cap) & ~eligible).any():
        return dict(row, status='infeasible')

    @lru_cache(None)
    def tour(subset, end):
        if not subset:
            return ground[0, end]
        return min(tour(tuple(i for i in subset if i != k), k) + ground[k, end]
                   for k in subset)

    columns, costs = [], []

    def grow(subset, left):
        for i in range(subset[-1] + 1 if subset else 1, x.n + 1):
            if q[i - 1] > left:
                continue
            group = subset + (i,)
            length = tour(group, 0)
            if length > limit + 1e-8:
                continue
            columns.append(group)
            costs.append(fixed + rate * length)
            grow(group, left - q[i - 1])

    grow((), cap)
    tour.cache_clear()
    ev_count = len(columns)
    for i in range(1, x.n + 1):
        if eligible[i - 1]:
            columns.append((i,))
            costs.append(p['f_uav'] + uav_rate * air[i - 1])
    ij = [(i - 1, k) for k, group in enumerate(columns) for i in group]
    A = csc_matrix((np.ones(len(ij)), tuple(zip(*ij))), shape=(x.n, len(costs)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads')
        result = milp(costs, integrality=1, bounds=Bounds(0, 1),
                      constraints=LinearConstraint(A, 1, 1),
                      options={'mip_rel_gap': 0., 'threads': 1})
    if not result.success or result.mip_gap > 1e-8 or not np.allclose(A @ np.rint(result.x), 1):
        raise RuntimeError(f'No certified optimum for {row}: {result.message}')
    return dict(row, status='optimal', cost=result.fun, gap=result.mip_gap,
                EV=round(sum(result.x[:ev_count])), UAV=round(sum(result.x[ev_count:])))


if __name__ == '__main__':
    cases = [load_instance(f) for f in sorted(Path('data').glob('*-20-*.json'))]
    if len(cases) != 9:
        raise ValueError('Expected all nine 20-customer cases')
    output = Path('output/exact')
    output.mkdir(exist_ok=True, parents=True)
    data = pd.DataFrame(solve(x, key, v) for x in cases
                        for key, values in SCENARIOS.items() for v in values)
    data.to_csv(output / 'exact_scenarios.csv', index=False)
    data[data.scenario == 'original_1'].to_csv(output / 'optima.csv', index=False)
    grouped = data.groupby('scenario')
    means = grouped[['cost', 'EV', 'UAV']].mean()
    means['feasible'] = grouped.cost.count()
    means.to_csv(output / 'tables5_7.csv')
    print(means)
