"""HP-ALNS and four single-component ablations."""
import warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
import math
import random
import time

import numpy as np

import clocklog as log
import operators as base
from operators import repair
from benchmark import build_distance_matrix, set_seed


def recombine(pool, x, d, seconds):
    """Select disjoint routes and eligible sorties covering every customer once."""
    p = x.params
    routes = list(pool.values())
    cols = [r[1:-1] for c, r in routes]
    obj = [c for c, r in routes]
    for i in range(1, x.n + 1):
        if x.li[i - 1]:
            cols.append([i])
            obj.append(p['f_uav'] + 2 * p['a_uav'] * d[0, i])
    rows = [i - 1 for s in cols for i in s]
    ptr = np.cumsum([0] + list(map(len, cols)))
    A = csc_matrix((np.ones(len(rows)), rows, ptr), shape=(x.n, len(cols)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        res = milp(obj, integrality=1, bounds=Bounds(0, 1), constraints=LinearConstraint(A, 1, 1), options={'threads': 1, 'time_limit': seconds, 'mip_rel_gap': 0.0001})
    if res.x is None or not np.allclose(A @ np.rint(res.x), 1):
        return
    sel = np.flatnonzero(res.x > 0.5)
    return ([routes[i][1] for i in sel if i < len(routes)], [cols[i][0] for i in sel if i >= len(routes)])


def solve(x, seed, budget, combine=True, variant='Full'):
    """Record improvements until the CPU budget expires. See run.measure."""
    set_seed(seed)
    p = x.params
    q = x.demands
    d = build_distance_matrix(x)
    elapsed = lambda: time.process_time() - log.start
    pool = {}
    seen = set()

    def collect(R):
        """Keep the cheapest tour seen for each unordered customer set."""
        if not combine:
            return
        for r in R:
            key = tuple(r[1:-1])
            if not key or key in seen:
                continue
            seen.add(key)
            s = frozenset(key)
            c = p['f_ev'] + p['rho'] * p['a_ev'] * sum((d[i, j] for i, j in zip(r, r[1:])))
            if s not in pool or c < pool[s][0]:
                pool[s] = (c, r[:])

    def evaluate(r, u):
        c = base.compute_cost(r, u, d, p)
        log.record(r, u, c)
        collect(r)
        return c
    log.stage = 'portfolio'
    candidates = [base.construct_initial_solution(d, q, p)]
    for kind in [] if variant == 'Single' else [0, 1]:
        r = []
        u = []
        repair(list(range(1, x.n + 1)), r, u, d, x, kind)
        candidates.append((r, u))
    R, U = min(candidates, key=lambda z: evaluate(*z))
    cost = base.compute_cost(R, U, d, p)
    # The two rows track destroy and repair operators separately.
    weights = [[1.0] * (3 if variant == 'NoRoute' else 4), [1.0] * 3]
    scores = [[0.0] * 4, [0.0] * 3]
    counts = [[0] * 4, [0] * 3]
    it = 0
    # Restart from the best plan after each route-pool solve.
    for phase, end in enumerate([0.2, 0.53, 0.84, 1.0]):
        log.stage = 'search'
        T = cost * 0.006
        while elapsed() < budget * end:
            it += 1
            a, b = [random.choices(range(len(w)), w)[0] for w in weights]
            size = random.randint(1, max(2, int(0.16 * x.n)))
            r = [v[:] for v in R]
            u = U[:]
            if a == 0:
                nodes, r, u = base.random_removal(r, u, size)
            elif a == 1:
                nodes, r, u = base.shaw_removal(r, u, d, q, size)
            elif a == 2:
                nodes, r = base.worst_removal(r, d, size)
            else:
                nodes = r.pop(random.randrange(len(r)))[1:-1] if r else []
                if nodes:
                    j = random.choice(nodes)
                    near = sorted(u, key=lambda i: d[j, i])[:random.randint(0, 3)]
                else:
                    near = u[:size]
                for i in near:
                    u.remove(i)
                    nodes.append(i)
            r = [v for v in r if len(v) > 2]
            if b == 2:
                r, u = base.randomized_insertion(nodes, r, u, d, q, p)
            else:
                repair(nodes, r, u, d, x, b)
            prev = log.events[-1][1]
            c = evaluate(r, u)
            reward = 0
            if c < cost or random.random() < math.exp((cost - c) / max(T, 1e-08)):
                reward = 10 if c < prev else 4 if c < cost else 1
                cost, R, U = (c, r, u)
            for k, j in enumerate((a, b)):
                counts[k][j] += 1
                scores[k][j] += reward
            if it % 100 == 0 and variant != 'Static':
                for k, w in enumerate(weights):
                    for j in range(len(w)):
                        if counts[k][j]:
                            w[j] = max(0.05, 0.8 * w[j] + 0.2 * scores[k][j] / counts[k][j])
                        scores[k][j] = counts[k][j] = 0
            T *= 0.996
        if phase == 3:
            break
        if combine:
            log.stage = 'recombine'
            result = recombine(pool, x, d, budget * 0.08)
            if result:
                evaluate(*result)
        R, U = log.solution
        U = sorted(U)
        cost = log.events[-1][1]
