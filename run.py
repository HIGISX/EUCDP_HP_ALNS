"""Run the HP-ALNS benchmark from this directory."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import json
import time
from pathlib import Path

import clocklog as log
import hp_alns
import baselines
from benchmark import load_instance, Solution, validate_solution

B = {20: 0.6, 50: 2., 100: 5.}
MAIN = ['MS', 'Dual', 'Extended', 'Full', 'Single', 'Static', 'NoRoute', 'NoPool']


def verify(x, events):
    prev = float('inf')
    last = 0
    for t, c, _, r, u in events:
        if not (last <= t <= B[x.n] and c < prev and (len(set(u)) == len(u))):
            raise ValueError('Invalid time, cost sequence or duplicate sortie')
        last, prev = (t, c)
        result = validate_solution(Solution(r, set(u)), x, raise_error=True)
        if abs(c - result['total_cost']) > 1e-06:
            raise ValueError('Cost does not match route')
    if not events:
        raise ValueError('No feasible solution by cutoff')
    return result


def measure(path, method, seed):
    x = load_instance(path)
    budget = B[x.n]
    log.begin()
    if method in MAIN[:3]:
        k = 0
        while time.process_time() - log.start < budget:
            log.stage = str(k)
            s = seed + 10000 * k
            if method == 'MS':
                baselines.multi_start(x, s)
            elif method == 'Dual':
                baselines.dual_adaptive(x, s, 3000)
            else:
                baselines.adapted_sissrs(x, s, 100000, budget)
            k += 1
    else:
        hp_alns.solve(x, seed, budget, combine=method != 'NoPool', variant=method)
    events = [[t, c, h, r, sorted(u)] for t, c, h, (r, u) in log.events if t <= budget]
    verify(x, events)
    return dict(instance=x.instance_id, n=x.n, method=method, seed=seed, budget=budget, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', choices=['one', 'demo', 'benchmark', 'study'], default='one')
    parser.add_argument('--case', default='c-B-20-k4-s1', help='Instance ID, for one or demo')
    parser.add_argument('--method', choices=MAIN, default='Full', help='Method for one')
    parser.add_argument('--seed', type=int, default=2026, help='Seed for one, demo or benchmark')
    args = parser.parse_args()
    cases = sorted(Path('data').glob('*.json'))
    if len(cases) != 27:
        parser.error('Run from the project root with all 27 JSON inputs.')
    if args.task in ('one', 'demo'):
        cases = [f for f in cases if f.stem == args.case]
        if not cases:
            parser.error('Unknown case. See instances.csv.')
    methods = {'one': [args.method], 'demo': MAIN, 'benchmark': ['Full'], 'study': MAIN}[args.task]
    seeds = range(2026, 2031) if args.task == 'study' else [args.seed]
    output = Path('output') / args.task
    output.mkdir(parents=True, exist_ok=True)
    for path in cases:
        for seed in seeds:
            for method in methods:
                target = output / f'{path.stem}_{seed}_{method}.json'
                if args.task == 'study' and target.exists():
                    record = json.loads(target.read_text())
                    if (record['instance'], record['method'], record['seed']) != (path.stem, method, seed):
                        raise ValueError(f'Unexpected record in {target}')
                    verify(load_instance(path), record['events'])
                    continue
                result = measure(path, method, seed)
                temp = target.with_suffix('.tmp')
                temp.write_text(json.dumps(result, default=int, indent=2))
                temp.replace(target)
                _, cost, _, routes, sorties = result['events'][-1]
                print(f'{target}   {cost:.4f} CU   {len(routes)} routes   {len(sorties)} sorties', flush=True)


if __name__ == '__main__':
    main()
