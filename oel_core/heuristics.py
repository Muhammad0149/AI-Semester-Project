"""Heuristics for the multi-stop delivery problem.

Own heuristic: PDT ("Payload-weighted Dijkstra Tour")
  1. For every stop j and every load level k (parcels on board) run one reverse Dijkstra on the directed
     city graph with move cost base*(1+alpha*k) + toll.  D[k][j][cell] = cheapest cost cell -> stop j
     while carrying k parcels.  It respects one-way streets and blocked cells, and ignores only the budget.
  2. Tour table T[mask][i]: the cheapest way to finish all remaining stops after just delivering stop i,
     where each leg is priced with the load that is really on board on that leg.  (exact DP over subsets,
     K <= 6 so at most 64*6 entries)
  3. h(cell, mask) = min over the next stop j of  D[k][j][cell] + T[mask | j][j],  k = parcels on board.
  It is an exact solution of a relaxed problem (budget removed), hence admissible and consistent.

Baselines: Manhattan-to-nearest x cheapest terrain cost, Manhattan-to-farthest x cheapest terrain cost.
Inadmissible: sum of Manhattan distances to all remaining stops x mean terrain cost.
"""
INF = float("inf")


def _manhattan_maps(problem, scale):
    city = problem.city
    n = city.n
    maps = []
    for s in problem.stop_cells:
        sr, sc = divmod(s, n)
        maps.append([scale * (abs(r - sr) + abs(c - sc)) for r in range(n) for c in range(n)])
    return maps


def cheapest_cost(city):
    return min(city.terrain_cost.values())


def make_pdr(problem, payload=True, tour=True, true_dist=True, toll=True):
    """Own heuristic (PDT). The flags switch components off for the ablation study."""
    city, K, stops = problem.city, problem.K, problem.stop_cells
    alpha = city.alpha if payload else 0.0
    pop, full = problem.pop, problem.full
    if K == 0:
        return lambda s: 0.0
    if true_dist:
        D = [[city.dist_to(stops[j], 1.0 + alpha * k, toll=toll) for j in range(K)] for k in range(K + 1)]
    else:
        cmin = cheapest_cost(city)
        D = [_manhattan_maps(problem, cmin * (1.0 + alpha * k)) for k in range(K + 1)]
    T = [[INF] * K for _ in range(full + 1)]
    for mask in sorted(range(full + 1), key=lambda m: -pop[m]):
        k = K - pop[mask]
        for i in range(K):
            if not (mask >> i) & 1:
                continue
            if mask == full:
                T[mask][i] = 0.0
                continue
            best = INF
            for j in range(K):
                if (mask >> j) & 1:
                    continue
                v = D[k][j][stops[i]] + T[mask | (1 << j)][j]
                if v < best:
                    best = v
            T[mask][i] = best
    cache = {}
    rem = [[j for j in range(K) if not (m >> j) & 1] for m in range(full + 1)]

    def h(s):
        cell, mask = s[0], s[1]
        key = cell * (full + 1) + mask
        v = cache.get(key)
        if v is not None:
            return v
        if mask == full:
            v = 0.0
        else:
            k = K - pop[mask]
            Dk = D[k]
            if tour:
                v = min(Dk[j][cell] + T[mask | (1 << j)][j] for j in rem[mask])
            else:
                v = min(Dk[j][cell] for j in rem[mask])
        cache[key] = v
        return v

    h.T = T
    h.D = D
    return h


def make_manhattan_nearest(problem):
    maps = _manhattan_maps(problem, cheapest_cost(problem.city))
    K, full = problem.K, problem.full

    def h(s):
        if s[1] == full:
            return 0.0
        return min(maps[j][s[0]] for j in range(K) if not (s[1] >> j) & 1)
    return h


def make_manhattan_farthest(problem):
    maps = _manhattan_maps(problem, cheapest_cost(problem.city))
    K, full = problem.K, problem.full

    def h(s):
        if s[1] == full:
            return 0.0
        return max(maps[j][s[0]] for j in range(K) if not (s[1] >> j) & 1)
    return h


def make_sum_inadmissible(problem):
    """Fast but inadmissible: it counts the distance to every remaining stop from the current cell."""
    import numpy as np
    city = problem.city
    mean_cost = float(np.mean(city.base_map[np.isfinite(city.base_map)]))
    maps = _manhattan_maps(problem, mean_cost * (1 + city.alpha))
    K, full = problem.K, problem.full

    def h(s):
        return sum(maps[j][s[0]] for j in range(K) if not (s[1] >> j) & 1)
    return h


def weighted(h, w):
    return lambda s: w * h(s)


def check_consistency(problem, h):
    """Exhaustive check of h(s) <= c(s,s') + h(s') over every (cell, mask) and every legal move.
    The budget only removes moves, never changes a cost, so a large budget covers every edge."""
    city = problem.city
    big = 10 ** 6
    edges = violations = 0
    worst = 0.0
    for cell in range(city.n * city.n):
        if not city.adj[cell]:
            continue
        for mask in range(problem.full + 1):
            s = (cell, mask, big)
            hs = h(s)
            for _, s2, c in problem.successors(s):
                edges += 1
                gap = hs - (c + h(s2))
                if gap > 1e-9:
                    violations += 1
                    worst = max(worst, gap)
    return {"edges_checked": edges, "violations": violations, "worst_gap": worst}


def check_admissibility(problem, h, n_samples=40, seed=0):
    """Compare h with the true optimal cost h* from random reachable states (h* from UCS)."""
    import random
    from search import DeliveryProblem, ucs
    rng = random.Random(seed)
    city = problem.city
    cells = [i for i in range(city.n * city.n) if city.adj[i]]
    out = []
    tries = 0
    while len(out) < n_samples and tries < 20 * n_samples:
        tries += 1
        cell = rng.choice(cells)
        mask = rng.randrange(problem.full)  # never the full mask
        if problem.stop_bit.get(cell, 0) & ~mask:
            continue  # standing on an undelivered stop is not a reachable state
        sub = DeliveryProblem(city, start=city.rc(cell), stops=[city.rc(problem.stop_cells[j])
                                                                 for j in range(problem.K) if not (mask >> j) & 1],
                              use_budget=problem.use_budget, budget=problem.budget)
        # the sub-problem has the same remaining stops and load, so its optimum is h*(cell, mask)
        r = ucs(sub)
        if not r.found:
            continue
        out.append((h((cell, mask, problem.budget)), r.cost))
    ratio = [hv / hs for hv, hs in out if hs > 0]
    return {"samples": len(out), "violations": sum(1 for hv, hs in out if hv > hs + 1e-9),
            "mean_h_over_hstar": sum(ratio) / max(1, len(ratio)), "min_ratio": min(ratio) if ratio else None}
