"""MS-ALNS, DA-ALNS and an EUCDP adaptation of Nguyen et al. (2022).
Adapted SISSRs reference: https://doi.org/10.1016/j.ejor.2021.07.008
"""
import math
import random
import time

import numpy as np

import clocklog as log
import operators as base
from operators import repair
from benchmark import build_distance_matrix, set_seed
from operators import (compute_cost, construct_initial_solution, insert,
                       random_removal, randomized_insertion, shaw_removal, worst_removal)


def _distances(depot, customers):
    pts = np.vstack([depot, customers])
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def multi_start(x, seed, iters=3000):
    """Run one block of MS-ALNS. The outer loop controls the restarts."""
    set_seed(seed)
    depot, customers, q, p = x.depot, x.customers, x.demands, x.params
    dmat = _distances(depot, customers)
    routes_ev, uav_nodes = construct_initial_solution(dmat, q, p)
    best_routes, best_uav = ([r[:] for r in routes_ev], uav_nodes[:])
    best_cost = current_cost = compute_cost(routes_ev, uav_nodes, dmat, p)
    log.record(best_routes, best_uav, best_cost)
    destroy_ops = [random_removal, shaw_removal, worst_removal]
    weights, scores = ([1.0] * len(destroy_ops), [0.0] * len(destroy_ops))
    T, rho_T, beta = (best_cost * 0.01, 0.9992, 0.8)
    no_improve, stagnation_limit = (0, 10000)
    for it in range(1, iters + 1):
        d_idx = random.choices(range(len(destroy_ops)), weights=weights)[0]
        destroy = destroy_ops[d_idx]
        n_remove = max(1, int(0.2 * len(customers) * (1 - it / iters) ** 0.5))
        new_routes, new_uav = ([r[:] for r in routes_ev], uav_nodes[:])
        if destroy == shaw_removal:
            removed, new_routes, new_uav = destroy(new_routes, new_uav, dmat, q, n_remove)
        elif destroy == worst_removal:
            removed, new_routes = destroy(new_routes, dmat, n_remove)
        else:
            removed, new_routes, new_uav = destroy(new_routes, new_uav, n_remove)
        new_routes, new_uav = randomized_insertion(removed, new_routes, new_uav, dmat, q, p)
        new_cost = compute_cost(new_routes, new_uav, dmat, p)
        delta = new_cost - current_cost
        gamma = 1 + 0.02 * (len(uav_nodes) / len(customers))
        accept = delta < 0 or (no_improve > 5000 and random.random() < math.exp(-delta / (T * beta * gamma)))
        if accept:
            routes_ev, uav_nodes, current_cost = (new_routes, new_uav, new_cost)
            if new_cost < best_cost:
                best_cost, best_routes, best_uav = (new_cost, new_routes, new_uav)
                scores[d_idx] += 10
                no_improve = 0
            else:
                scores[d_idx] += 2
                no_improve += 1
        else:
            no_improve += 1
        if it % 200 == 0:
            total_score = sum(scores)
            weights = [0.8 * w + 0.2 * (s / (total_score + 1e-09)) for w, s in zip(weights, scores)]
            scores = [0.0] * len(scores)
        if it % 100 == 0:
            T *= rho_T
        log.record(best_routes, best_uav, best_cost)
        if no_improve >= stagnation_limit:
            break


def dual_adaptive(x, seed, iterations):
    set_seed(seed)
    p = x.params
    q = x.demands
    d = build_distance_matrix(x)
    R, U = base.construct_initial_solution(d, q, p)
    cost = best = base.compute_cost(R, U, d, p)
    log.record(R, U, best)
    T = cost * 0.01
    weights = [[1.0] * 3 for _ in range(2)]
    scores = [[0.0] * 3 for _ in range(2)]
    counts = [[0] * 3 for _ in range(2)]
    for it in range(1, iterations + 1):
        a, b = [random.choices(range(3), w)[0] for w in weights]
        size = max(1, int(0.2 * x.n * (1 - it / iterations) ** 0.5))
        r = [v[:] for v in R]
        u = U[:]
        if a == 0:
            nodes, r, u = base.random_removal(r, u, size)
        elif a == 1:
            nodes, r, u = base.shaw_removal(r, u, d, q, size)
        else:
            nodes, r = base.worst_removal(r, d, size)
        r = [v for v in r if len(v) > 2]
        if b == 2:
            r, u = base.randomized_insertion(nodes, r, u, d, q, p)
        else:
            repair(nodes, r, u, d, x, b)
        c = base.compute_cost(r, u, d, p)
        reward = 0
        if c < cost or random.random() < math.exp((cost - c) / T):
            reward = 4 if c < cost else 1
            cost, R, U = (c, r, u)
            if c < best:
                best = c
                log.record(R, U, best)
                reward = 10
        for k, j in enumerate((a, b)):
            counts[k][j] += 1
            scores[k][j] += reward
        if it % 200 == 0:
            for k in range(2):
                for j in range(3):
                    if counts[k][j]:
                        weights[k][j] = max(0.05, 0.8 * weights[k][j] + 0.2 * scores[k][j] / counts[k][j])
                    scores[k][j] = counts[k][j] = 0
        T *= 0.998


def rebuild(R, U, A, x, d):
    p = x.params
    loads = [sum((x.demands[i - 1] for i in r[1:-1])) for r in R]
    random.shuffle(A)
    order = random.choices(range(5), [5, 1, 1, 2, 2])[0]
    if order:
        near = [i for r in R for i in r[1:-1]] or [0]
        A.sort(key=lambda i: d[0, i] if order < 3 else min((d[i, j] for j in near)), reverse=order in (2, 4))
    for i in A:
        best = None
        for k, r in enumerate(R):
            if loads[k] + x.demands[i - 1] > p['Q_ev']:
                continue
            for j, (u, v) in enumerate(zip(r, r[1:]), 1):
                c = p['a_ev'] * p['rho'] * (d[u, i] + d[i, v] - d[u, v])
                if best is None or (c < best[0] and random.random() > 0.1):
                    best = (c, k, j)
        c = p['f_uav'] + 2 * p['a_uav'] * d[0, i]
        if x.li[i - 1] and (best is None or (c < best[0] and random.random() > 0.1)):
            best = (c, -2, 0)
        insert(i, best or (0, -1, 0), R, U, loads, x)


def ruin(R, U, x, d, angles):
    limit = max(1, round(0.15 * x.n))
    q = random.randint(1, max(1, int(0.3 * len(U)))) if U else 0
    if random.random() < 0.5:
        A = random.sample(U, q)
    else:
        phi = random.uniform(-math.pi, math.pi)
        A = sorted(U, key=lambda i: -math.cos(angles[i] - phi))[:q]
    U[:] = [i for i in U if i not in A]
    seed = random.randint(1, x.n)
    owner = {i: k for k, r in enumerate(R) for i in r[1:-1]}
    used = set()
    target = random.randint(1, max(1, round(2 * limit / max(1, (x.n - len(U) - len(A)) / max(1, len(R))))))
    for i in sorted([*owner, *U], key=lambda i: d[seed, i]):
        if len(used) >= target:
            break
        if i not in owner:
            U.remove(i)
            A.append(i)
            continue
        k = owner[i]
        if k in used:
            continue
        used.add(k)
        r = R[k]
        j = r.index(i)
        length = random.randint(1, min(len(r) - 2, limit))
        lo = random.randint(max(1, j - length + 1), min(j, len(r) - 1 - length))
        segment = list(range(lo, lo + length))
        if random.random() < 0.5 and length > 2:
            keep = random.choice([v for v in segment if v != j])
            segment.remove(keep)
        for v in reversed(segment):
            A.append(r.pop(v))
    R[:] = [r for r in R if len(r) > 2]
    return A


def descent(R, U, x, d, near, air, arc, budget):
    p = x.params
    cap = p['Q_ev']
    q = [0] + x.demands.tolist()

    def change():
        loads = [sum((q[i] for i in r)) for r in R]
        owner = {v: (k, i) for k, r in enumerate(R) for i, v in enumerate(r) if v}

        def cut(r, i):
            a, b, c = r[i - 1:i + 2]
            return arc[a, b] + arc[b, c] - arc[a, c] + (p['f_ev'] if len(r) == 3 else 0)

        def put(r, i, v):
            a, b = r[i - 1:i + 1]
            return arc[a, v] + arc[v, b] - arc[a, b]

        def repl(r, i, v):
            return arc[r[i - 1], v] + arc[v, r[i + 1]] - arc[r[i - 1], r[i]] - arc[r[i], r[i + 1]]
        for v, (k, i) in owner.items():
            r = R[k]
            gain = cut(r, i)
            if x.li[v - 1] and air[v] < gain - 1e-08:
                U.append(r.pop(i))
                return True
            for w in near[v]:
                if w not in owner:
                    continue
                h, j = owner[w]
                s = R[h]
                if h == k:
                    if i + 1 < j and arc[r[i - 1], w] + arc[v, r[j + 1]] < arc[r[i - 1], v] + arc[w, r[j + 1]] - 1e-08:
                        r[i:j + 1] = reversed(r[i:j + 1])
                        return True
                    if abs(i - j) > 1 and repl(r, i, w) + repl(r, j, v) < -1e-08:
                        r[i], r[j] = (w, v)
                        return True
                    if j not in (i, i + 1) and put(r, j, v) < gain - 1e-08:
                        r.pop(i)
                        r.insert(j - int(j > i), v)
                        return True
                    continue
                if loads[h] + q[v] <= cap:
                    for pos in (j, j + 1):
                        if put(s, pos, v) < gain - 1e-08:
                            s.insert(pos, r.pop(i))
                            return True
                if loads[h] + q[v] - q[w] <= cap and loads[k] + q[w] - q[v] <= cap and (repl(r, i, w) + repl(s, j, v) < -1e-08):
                    r[i], s[j] = (w, v)
                    return True
                if arc[r[i - 1], w] + arc[s[j - 1], v] < arc[r[i - 1], v] + arc[s[j - 1], w] - 1e-08:
                    a = sum((q[t] for t in r[i:]))
                    b = sum((q[t] for t in s[j:]))
                    if loads[k] - a + b <= cap and loads[h] - b + a <= cap:
                        r[i:], s[j:] = (s[j:], r[i:])
                        return True
        for idx, v in enumerate(U):
            for w in near[v]:
                if w not in owner:
                    continue
                k, i = owner[w]
                r = R[k]
                if loads[k] + q[v] <= cap:
                    for j in (i, i + 1):
                        if put(r, j, v) < air[v] - 1e-08:
                            r.insert(j, U.pop(idx))
                            return True
                if not x.li[w - 1] or loads[k] + q[v] - q[w] > cap:
                    continue
                if repl(r, i, v) + air[w] < air[v] - 1e-08:
                    r[i], U[idx] = (v, w)
                    return True
                if len(r) > 3:
                    s = r[:i] + r[i + 1:]
                    extra, j = min(((put(s, j, v), j) for j in range(1, len(s))))
                    if extra + air[w] < air[v] + cut(r, i) - 1e-08:
                        s.insert(j, v)
                        R[k] = s
                        U[idx] = w
                        return True
        return False
    while True:
        R[:] = [r for r in R if len(r) > 2]
        c = compute_cost(R, U, d, p)
        log.record(R, U, c)
        if time.process_time() - log.start >= budget or not change():
            return c


def perturb(R, U, x):
    q = [0] + x.demands.tolist()
    cap = x.params['Q_ev']
    slots = [(r, i) for r in R for i in range(1, len(r) - 1)] + [(U, i) for i in range(len(U))]
    for _ in range(random.randint(3, max(3, x.n // 10))):
        for trial in range(50):
            (r, i), (s, j) = random.sample(slots, 2)
            if r is U and (not x.li[s[j] - 1]) or (s is U and (not x.li[r[i] - 1])):
                continue
            r[i], s[j] = (s[j], r[i])
            if all((a is U or sum((q[t] for t in a)) <= cap for a in [r, s])):
                break
            r[i], s[j] = (s[j], r[i])


def adapted_sissrs(x, seed, iterations, budget):
    set_seed(seed)
    p = x.params
    d = build_distance_matrix(x)
    near = [[int(j) for j in row if j and j != i][:20] for i, row in enumerate(d.argsort(axis=1))]
    angles = [0] + [math.atan2(y, z) for z, y in x.customers - x.depot]
    air = 2 * p['a_uav'] * d[0] + p['f_uav']
    arc = p['a_ev'] * p['rho'] * d
    R = []
    U = []
    rebuild(R, U, list(range(1, x.n + 1)), x, d)
    best = cost = descent(R, U, x, d, near, air, arc, budget)
    delta = 0.1
    stall = 0
    for _ in range(iterations):
        if time.process_time() - log.start >= budget:
            break
        r = [v[:] for v in R]
        u = U[:]
        nodes = ruin(r, u, x, d, angles)
        rebuild(r, u, nodes, x, d)
        stall += 1
        if compute_cost(r, u, d, p) < cost * (1 + delta):
            R, U = (r, u)
            cost = descent(R, U, x, d, near, air, arc, budget)
            if cost < best:
                stall = 0
                best = cost
        if stall >= 10000:
            perturb(R, U, x)
            cost = compute_cost(R, U, d, p)
            stall = 0
        delta *= 0.999975
