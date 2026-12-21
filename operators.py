"""Construction, destruction and repair for depot-based UAV sorties."""
import math
import random


def compute_cost(routes_ev, uav_nodes, dmat, p):
    """Compute the unified EUCDP objective used by MILP and heuristics."""
    cost = 0.0
    for route in routes_ev:
        if len(route) > 2:
            cost += p['f_ev']
            cost += sum((p['a_ev'] * p['rho'] * dmat[route[i], route[i + 1]] for i in range(len(route) - 1)))
    for node in uav_nodes:
        cost += p['f_uav'] + p['a_uav'] * 2.0 * dmat[0, node]
    return cost


def construct_initial_solution(dmat, q, p):
    """UAV-aware nearest neighbor, with stochastic route closure."""
    n = len(q)
    V = range(1, n + 1)
    routes_ev, uav_nodes = ([], [])
    remain = set(V)
    Q_ev, Q_uav, L_uav = (p['Q_ev'], p['Q_uav'], p['L_uav'])
    for i in list(remain):
        if 2 * dmat[0, i] <= L_uav and q[i - 1] <= Q_uav:
            cost_ev = p['f_ev'] + p['a_ev'] * 2 * p['rho'] * dmat[0, i]
            cost_uav = p['f_uav'] + p['a_uav'] * 2 * dmat[0, i]
            if cost_uav < cost_ev:
                uav_nodes.append(i)
                remain.remove(i)
    while remain:
        route, load = ([0], 0)
        while True:
            cand = [j for j in remain if load + q[j - 1] <= Q_ev]
            if not cand:
                break
            nxt = min(cand, key=lambda j: dmat[route[-1], j])
            route.append(nxt)
            load += q[nxt - 1]
            remain.remove(nxt)
            if random.random() < 0.3:
                break
        route.append(0)
        routes_ev.append(route)
    return (routes_ev, uav_nodes)


def random_removal(routes_ev, uav_nodes, n_remove):
    removed = []
    for _ in range(n_remove):
        if routes_ev and random.random() < 0.7:
            r = random.choice(routes_ev)
            if len(r) > 2:
                idx = random.randint(1, len(r) - 2)
                removed.append(r.pop(idx))
                if len(r) <= 2:
                    routes_ev.remove(r)
        elif uav_nodes:
            removed.append(uav_nodes.pop(random.randrange(len(uav_nodes))))
    return (removed, routes_ev, uav_nodes)


def shaw_removal(routes_ev, uav_nodes, dmat, q, n_remove):
    all_nodes = [i for r in routes_ev for i in r[1:-1]] + uav_nodes
    if not all_nodes:
        return ([], routes_ev, uav_nodes)
    removed = [random.choice(all_nodes)]
    while len(removed) < n_remove:
        cand = [i for i in all_nodes if i not in removed]
        if not cand:
            break
        related = min(cand, key=lambda j: min((dmat[i, j] for i in removed)))
        removed.append(related)
    routes_ev = [[n for n in r if n not in removed] for r in routes_ev if len(r) > 2]
    uav_nodes = [i for i in uav_nodes if i not in removed]
    return (removed, routes_ev, uav_nodes)


def worst_removal(routes_ev, dmat, n_remove):
    scores = []
    for r in routes_ev:
        for i in range(1, len(r) - 1):
            prev, nxt = (r[i - 1], r[i + 1])
            delta = dmat[prev, r[i]] + dmat[r[i], nxt] - dmat[prev, nxt]
            scores.append((r[i], delta, r))
    scores.sort(key=lambda x: -x[1])
    removed = []
    for node, _, r in scores[:n_remove]:
        if node in r:
            r.remove(node)
            removed.append(node)
    routes_ev = [r for r in routes_ev if len(r) > 2]
    return (removed, routes_ev)


def randomized_insertion(removed, routes_ev, uav_nodes, dmat, q, p):
    Q_ev, Q_uav, L_uav = (p['Q_ev'], p['Q_uav'], p['L_uav'])
    while removed:
        i = removed.pop()
        if 2 * dmat[0, i] <= L_uav and q[i - 1] <= Q_uav and (random.random() < 0.4):
            uav_nodes.append(i)
            continue
        best_r, best_p, best_inc = (None, None, float('inf'))
        for r in routes_ev:
            load = sum((q[j - 1] for j in r if j != 0))
            if load + q[i - 1] > Q_ev:
                continue
            for pos in range(1, len(r)):
                inc = dmat[r[pos - 1], i] + dmat[i, r[pos]] - dmat[r[pos - 1], r[pos]]
                if inc < best_inc:
                    best_r, best_p, best_inc = (r, pos, inc)
        if best_r is not None:
            best_r.insert(best_p, i)
        else:
            routes_ev.append([0, i, 0])
    return (routes_ev, uav_nodes)


def options(i, R, loads, d, x):
    p = x.params
    a = p['a_ev'] * p['rho']
    # Route indices -1 and -2 mean a new EV route and a depot sortie.
    res = [(p['f_ev'] + 2 * a * d[0, i], -1, 0)]
    if x.li[i - 1]:
        res.append((p['f_uav'] + 2 * p['a_uav'] * d[0, i], -2, 0))
    for k, r in enumerate(R):
        if loads[k] + x.demands[i - 1] <= p['Q_ev']:
            delta, j = min(((d[u, i] + d[i, v] - d[u, v], j) for j, (u, v) in enumerate(zip(r, r[1:]), 1)))
            res.append((a * delta, k, j))
    return sorted(res)


def insert(i, opt, R, U, loads, x):
    _, k, j = opt
    if k == -2:
        U.append(i)
    elif k == -1:
        R.append([0, i, 0])
        loads.append(x.demands[i - 1])
    else:
        R[k].insert(j, i)
        loads[k] += x.demands[i - 1]


def repair(nodes, R, U, d, x, kind):
    """Use randomized cheapest insertion (0) or regret-2 (1)."""
    loads = [sum((x.demands[i - 1] for i in r[1:-1])) for r in R]
    random.shuffle(nodes)
    while nodes:

        def score(i):
            opts = options(i, R, loads, d, x)
            return (opts[0][0] - opts[1][0] if len(opts) > 1 else -math.inf, opts[0], i)
        if kind == 1:
            _, opt, i = min(map(score, nodes))
            nodes.remove(i)
        else:
            i = nodes.pop()
            opt = options(i, R, loads, d, x)[0]
        insert(i, opt, R, U, loads, x)
