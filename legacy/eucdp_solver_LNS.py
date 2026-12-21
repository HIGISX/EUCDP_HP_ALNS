#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline LNS Solver for EV–UAV Collaborative Delivery Problem (EUCDP)
----------------------------------------------------------------------
Features:
 - UAV-aware constructive initialization
 - Random removal + greedy reinsertion (fixed operators)
 - Simulated annealing acceptance
 - Early stop if 10000 iterations without improvement
"""

import json, math, random, argparse
import numpy as np
from eucdp_solution_utils import compute_total_cost, validate_solution
random.seed(22)
np.random.seed(22)


def safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except OSError:
        pass

# ============================================================
# Data loading and shared functions
# ============================================================
def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    depot = np.array([data["depot"]["x"], data["depot"]["y"]])
    customers = np.array([[c["x"], c["y"]] for c in data["customers"]])
    q = np.array([c["q"] for c in data["customers"]])
    li = np.array([c["li"] for c in data["customers"]])
    p = data["params"]
    return depot, customers, q, li, p

def build_distance_matrix(depot, customers):
    pts = np.vstack([depot, customers])
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))

def compute_cost(routes_ev, uav_nodes, dmat, p):
    """Compute the total cost of EV routes and UAV sorties."""
    return compute_total_cost(routes_ev, uav_nodes, dmat, p)

# ============================================================
# Initial solution with priority for UAV service
# ============================================================
def construct_initial_solution(dmat, q, p):
    n = len(q)
    V = range(1, n + 1)
    routes_ev, uav_nodes = [], []
    remain = set(V)
    Q_ev, Q_uav, L_uav = p["Q_ev"], p["Q_uav"], p["L_uav"]

    # Step 1. Assign eligible customers to UAVs first
    for i in list(remain):
        if 2 * dmat[0, i] <= L_uav and q[i - 1] <= Q_uav:
            cost_ev = p["f_ev"] + p["a_ev"] * 2 * p["rho"] * dmat[0, i]
            cost_uav = p["f_uav"] + p["a_uav"] * 2 * dmat[0, i]
            if cost_uav < cost_ev:
                uav_nodes.append(i)
                remain.remove(i)

    # Step 2. Build EV routes greedily
    while remain:
        route, load = [0], 0
        while True:
            cand = [j for j in remain if load + q[j - 1] <= Q_ev]
            if not cand: break
            nxt = min(cand, key=lambda j: dmat[route[-1], j])
            route.append(nxt)
            load += q[nxt - 1]
            remain.remove(nxt)
            if random.random() < 0.3: break
        route.append(0)
        routes_ev.append(route)
    return routes_ev, uav_nodes

# ============================================================
# Fixed operators for random removal and greedy insertion
# ============================================================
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
    return removed, routes_ev, uav_nodes

def greedy_insertion(removed, routes_ev, uav_nodes, dmat, q, p):
    Q_ev, Q_uav, L_uav = p["Q_ev"], p["Q_uav"], p["L_uav"]
    while removed:
        i = removed.pop()
        # Assign a customer to a UAV with a fixed probability if eligible
        if 2 * dmat[0, i] <= L_uav and q[i - 1] <= Q_uav and random.random() < 0.4:
            uav_nodes.append(i)
            continue
        best_r, best_p, best_inc = None, None, float("inf")
        for r in routes_ev:
            load = sum(q[j - 1] for j in r if j != 0)
            if load + q[i - 1] > Q_ev: continue
            for pos in range(1, len(r)):
                inc = dmat[r[pos - 1], i] + dmat[i, r[pos]] - dmat[r[pos - 1], r[pos]]
                if inc < best_inc:
                    best_r, best_p, best_inc = r, pos, inc
        if best_r is not None: best_r.insert(best_p, i)
        else: routes_ev.append([0, i, 0])
    return routes_ev, uav_nodes

# ============================================================
# Main LNS loop
# ============================================================
def solve_LNS(depot, customers, q, li, p, iters=50000):
    dmat = build_distance_matrix(depot, customers)
    routes_ev, uav_nodes = construct_initial_solution(dmat, q, p)
    best_routes, best_uav = [r[:] for r in routes_ev], uav_nodes[:]
    best_cost = current_cost = compute_cost(routes_ev, uav_nodes, dmat, p)
    history = [best_cost]
    T, rho_T = best_cost * 0.01, 0.9992
    no_improve, stagnation_limit = 0, 10000
    beta=0.8
    safe_print(f"Initial cost: {best_cost:.2f}")

    for it in range(1, iters + 1):
        n_remove = max(1, int(0.2 * len(customers)))
        new_routes, new_uav = [r[:] for r in routes_ev], uav_nodes[:]
        removed, new_routes, new_uav = random_removal(new_routes, new_uav, n_remove)
        new_routes, new_uav = greedy_insertion(removed, new_routes, new_uav, dmat, q, p)
        new_cost = compute_cost(new_routes, new_uav, dmat, p)
        delta = new_cost - current_cost

        gamma = 1 + 0.02 * (len(uav_nodes) / len(customers))
        if delta < 0 or (no_improve > 5000 and random.random() < math.exp(-delta / (T * beta * gamma))):
            routes_ev, uav_nodes, current_cost = new_routes, new_uav, new_cost
            if new_cost < best_cost:
                best_cost, best_routes, best_uav = new_cost, [r[:] for r in new_routes], new_uav[:]
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1

        if it % 100 == 0: T *= rho_T
        history.append(best_cost)

        if it % 2000 == 0:
            safe_print(f"[Iter {it:>6}] Best={best_cost:.2f}, T={T:.4f}, no_improve={no_improve}")

        if no_improve >= stagnation_limit:
            safe_print(f"\n>>> Early stop at iteration {it} (no improvement in {stagnation_limit} iterations) <<<")
            break

    report = validate_solution(best_routes, best_uav, dmat, q, p)
    if not report["feasible"]:
        raise ValueError("Invalid LNS solution: " + "; ".join(report["errors"]))
    return best_routes, best_uav, report["objective"], history

# ============================================================
# Plotting and command-line entry point
# ============================================================
def plot_solution(depot, customers, routes_ev, uav_nodes, cost, out_path=None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8,8))
    plt.scatter(customers[:,0], customers[:,1], c='gray', s=25, label='Customers')
    plt.scatter(depot[0], depot[1], c='red', s=120, marker='s', label='Depot')
    for r in routes_ev:
        for i in range(len(r)-1):
            xi, yi = (depot if r[i]==0 else customers[r[i]-1])
            xj, yj = (depot if r[i+1]==0 else customers[r[i+1]-1])
            plt.plot([xi,xj],[yi,yj],'r-',alpha=0.8)
    for i in uav_nodes:
        xi, yi = depot
        xj, yj = customers[i-1]
        plt.plot([xi,xj],[yi,yj],'b--',alpha=0.7)
    plt.title(f"EV–UAV LNS Solution\nTotal Cost={cost:.2f}")
    plt.legend(); plt.grid(True)
    if out_path:
        plt.savefig(out_path, dpi=250, bbox_inches="tight")
        print(f"Figure saved to {out_path}")
    plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--plot", type=str, default="./solution_LNS.png")
    args = ap.parse_args()

    depot, customers, q, li, p = load_data(args.data)
    routes, uav_nodes, cost, history = solve_LNS(depot, customers, q, li, p, args.iters)

    print(f"\nLNS complete | Best cost: {cost:.2f}")
    print(f"EV routes: {len(routes)}, UAV sorties: {len(uav_nodes)}")
    json.dump({"best_cost": cost, "routes_ev": routes, "uav_nodes": uav_nodes},
              open("best_solution_LNS_UAV.json", "w"), indent=2)
    plot_solution(depot, customers, routes, uav_nodes, cost, args.plot)
