"""City model for the CS-370 OEL: instance loading, vectorised cost map and the three twists.

Twists (all three change the state space or the cost function, not only the picture):
  1. one_way_streets   (assigned) - some rows/columns only allow travel in one direction -> directed graph
  2. toll_gates_budget (assigned) - toll gates charge a fee; total fees are limited by a budget -> budget is part of the state
  3. payload_drag      (own)      - every parcel still on board makes a move (1 + alpha) times more expensive
                                    -> the step cost depends on the set of delivered parcels
"""
import copy
import hashlib
import heapq
from collections import deque

import numpy as np

from oel_instance import TERRAINS, make_instance, stamp

MEMBERS = [("Muhammad Bin Aaqil", "000000466455")]
COURSE = "BESE 29 C"
CMS_IDS = [cms for _, cms in MEMBERS]
STAMP = stamp(MEMBERS)
STAMP_LONG = f"{STAMP} | {COURSE} | CS-370 AI"

DIRS = (("N", -1, 0), ("S", 1, 0), ("W", 0, -1), ("E", 0, 1))
INF = float("inf")


def seed_from(*parts):
    """Deterministic 64-bit seed from the CMS IDs and any extra labels."""
    key = "|".join(sorted(c.strip().upper() for c in CMS_IDS)) + "|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


# ---------------------------------------------------------------- cost map (Part A.1)
def vectorised_cost_map(grid, terrain_cost):
    """One fancy-indexing operation: index 0 of the lookup table is the blocked value (-1 + 1)."""
    lut = np.array([np.inf] + [float(terrain_cost[t]) for t in TERRAINS])
    return lut[np.asarray(grid) + 1]


def loop_cost_map(grid, terrain_cost):
    """Plain Python double loop, used only for the speed comparison."""
    n, m = len(grid), len(grid[0])
    out = [[0.0] * m for _ in range(n)]
    for r in range(n):
        for c in range(m):
            v = grid[r][c]
            out[r][c] = INF if v < 0 else float(terrain_cost[TERRAINS[v]])
    return out


class City:
    """Grid city with directed moves (one-way streets), toll gates and payload drag."""

    def __init__(self, grid, terrain_cost, start, stops, *, oneway_rows=None, oneway_cols=None,
                 tolls=None, budget=None, alpha=0.10, base_map=None, name="instance"):
        self.grid = np.asarray(grid, dtype=int)
        self.n = int(self.grid.shape[0])
        self.terrain_cost = {k: float(v) for k, v in terrain_cost.items()}
        self.base_map = vectorised_cost_map(self.grid, self.terrain_cost) if base_map is None \
            else np.asarray(base_map, dtype=float)
        self.start = tuple(int(x) for x in start)
        self.stops = [tuple(int(x) for x in s) for s in stops]
        self.oneway_rows = {int(k): int(v) for k, v in (oneway_rows or {}).items()}   # row -> +1 (east) / -1 (west)
        self.oneway_cols = {int(k): int(v) for k, v in (oneway_cols or {}).items()}   # col -> +1 (south) / -1 (north)
        self.tolls = {tuple(k): int(v) for k, v in (tolls or {}).items()}            # cell -> fee
        self.budget = budget
        self.alpha = float(alpha)
        self.name = name
        self._build_adjacency()

    # -------------------------------------------------------------- helpers
    def cid(self, rc):
        return int(rc[0]) * self.n + int(rc[1])

    def rc(self, i):
        return divmod(int(i), self.n)

    def free(self, rc):
        r, c = rc
        return 0 <= r < self.n and 0 <= c < self.n and np.isfinite(self.base_map[r, c])

    def move_allowed(self, r, c, dr, dc):
        if dr == 0 and r in self.oneway_rows and dc != self.oneway_rows[r]:
            return False
        if dc == 0 and c in self.oneway_cols and dr != self.oneway_cols[c]:
            return False
        return True

    def _build_adjacency(self):
        n = self.n
        self.toll_arr = [0] * (n * n)
        for (r, c), fee in self.tolls.items():
            self.toll_arr[r * n + c] = fee
        base = self.base_map.ravel().tolist()
        self.base_list = base
        self.adj = [[] for _ in range(n * n)]      # i -> [(j, base_j, toll_j, action)]
        self.radj = [[] for _ in range(n * n)]     # j -> [(i, base_j, toll_j)]
        for r in range(n):
            for c in range(n):
                i = r * n + c
                if base[i] == INF:
                    continue
                for a, dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < n and 0 <= nc < n):
                        continue
                    j = nr * n + nc
                    if base[j] == INF or not self.move_allowed(r, c, dr, dc):
                        continue
                    self.adj[i].append((j, base[j], self.toll_arr[j], a))
                    self.radj[j].append((i, base[j], self.toll_arr[j]))
        self._dist_cache = {}

    def with_base_map(self, base_map, name=None):
        """Same twists, new per-cell costs (used for risk-aware costs and road closures in the project)."""
        other = copy.copy(self)
        other.base_map = np.asarray(base_map, dtype=float)
        other.name = name or self.name
        other._build_adjacency()
        return other

    def with_changes(self, **kw):
        """Copy with some constructor arguments replaced (viva: change a parameter and rerun)."""
        args = dict(grid=self.grid, terrain_cost=self.terrain_cost, start=self.start, stops=self.stops,
                    oneway_rows=self.oneway_rows, oneway_cols=self.oneway_cols, tolls=self.tolls,
                    budget=self.budget, alpha=self.alpha, name=self.name)
        args.update(kw)
        return City(**args)

    # -------------------------------------------------------------- graph queries
    def reach(self, src, reverse=False):
        """Directed BFS from cell id src (reverse=True: cells that can reach src)."""
        seen = {src}
        q = deque([src])
        nbrs = self.radj if reverse else self.adj
        while q:
            u = q.popleft()
            for e in nbrs[u]:
                v = e[0]
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def strongly_ok(self, cells):
        """True if every listed cell can reach every other listed cell."""
        ids = [self.cid(c) for c in cells]
        for a in ids:
            r = self.reach(a)
            if any(b not in r for b in ids):
                return False
        return True

    def dist_to(self, target, factor=1.0, toll=True):
        """Reverse Dijkstra: cheapest cost from every cell to `target` (cell id) when every move costs
        base * factor + toll. Cached because heuristics and the project planner call it repeatedly."""
        key = (target, round(factor, 9), toll)
        d = self._dist_cache.get(key)
        if d is not None:
            return d
        d = [INF] * (self.n * self.n)
        d[target] = 0.0
        pq = [(0.0, target)]
        radj = self.radj
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u]:
                continue
            for i, b, t in radj[u]:          # edge i -> u costs b*factor + t
                nd = du + b * factor + (t if toll else 0)
                if nd < d[i]:
                    d[i] = nd
                    heapq.heappush(pq, (nd, i))
        self._dist_cache[key] = d
        return d

    def dist_from(self, src, factor=1.0):
        """Forward Dijkstra from src: (cost list, toll-paid list, parent list)."""
        key = ("from", src, round(factor, 9))
        hit = self._dist_cache.get(key)
        if hit is not None:
            return hit
        N = self.n * self.n
        d = [INF] * N
        tl = [0] * N
        par = [-1] * N
        d[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u]:
                continue
            for j, b, t, _ in self.adj[u]:
                nd = du + b * factor + t
                if nd < d[j]:
                    d[j] = nd
                    tl[j] = tl[u] + t
                    par[j] = u
                    heapq.heappush(pq, (nd, j))
        out = (d, tl, par)
        self._dist_cache[key] = out
        return out

    def summary(self):
        return {"grid_size": self.n, "terrain_cost": self.terrain_cost, "start": self.start, "stops": self.stops,
                "oneway_rows": len(self.oneway_rows), "oneway_cols": len(self.oneway_cols),
                "toll_gates": len(self.tolls), "budget": self.budget, "alpha": self.alpha,
                "free_cells": int(np.isfinite(self.base_map).sum())}


# ---------------------------------------------------------------- twist generation
def generate_twists(grid, terrain_cost, start, stops, seed, oneway_frac=0.20, toll_frac=0.03, alpha=0.10):
    """Deterministically place one-way streets and toll gates so the city stays solvable."""
    rng = np.random.default_rng(seed)
    grid = np.asarray(grid)
    n = grid.shape[0]
    pts = [tuple(start)] + [tuple(s) for s in stops]
    frac = oneway_frac
    city = None
    for attempt in range(400):
        k = max(1, int(round(frac * n)))
        rows = rng.choice(n, k, replace=False)
        cols = rng.choice(n, k, replace=False)
        ow_r = {int(r): int(rng.choice([-1, 1])) for r in rows}
        ow_c = {int(c): int(rng.choice([-1, 1])) for c in cols}
        city = City(grid, terrain_cost, start, stops, oneway_rows=ow_r, oneway_cols=ow_c, alpha=alpha)
        if city.strongly_ok(pts):
            break
        if attempt % 40 == 39:
            frac *= 0.8
    else:
        city = City(grid, terrain_cost, start, stops, alpha=alpha)
    # toll gates on road cells (the cheap cells an optimal route likes to use)
    road = [tuple(map(int, p)) for p in np.argwhere(grid == 0) if tuple(map(int, p)) not in pts]
    n_tolls = max(4, int(round(toll_frac * np.count_nonzero(grid >= 0))))
    idx = rng.choice(len(road), min(n_tolls, len(road)), replace=False)
    tolls = {road[i]: int(rng.integers(2, 7)) for i in idx}
    return city.oneway_rows, city.oneway_cols, tolls


def load_instance(overrides=None):
    """Build the OEL city from the CMS IDs, then apply any viva overrides.

    overrides keys: terrain (dict), start (r,c), stops (list), stop:<i> (r,c), budget (int),
                    alpha (float), oneway_frac (float), toll_frac (float), no_oneway, no_tolls
    """
    from search import calibrate_budget  # local import to avoid a cycle
    ov = dict(overrides or {})
    inst, grid = make_instance(CMS_IDS)
    terrain = dict(inst["terrain_cost"])
    terrain.update(ov.get("terrain", {}))
    start = tuple(ov.get("start", inst["start"]))
    stops = [tuple(s) for s in ov.get("stops", inst["delivery_stops"])]
    for key, val in ov.items():
        if key.startswith("stop:"):
            stops[int(key.split(":")[1])] = tuple(val)
    for p in [start] + stops:
        if grid[p] < 0:
            grid[p] = 0  # an overridden stop on a blocked cell becomes a road cell
    alpha = float(ov.get("alpha", 0.10))
    ow_r, ow_c, tolls = generate_twists(grid, terrain, start, stops, seed_from("twists", inst["instance_id"]),
                                        ov.get("oneway_frac", 0.20), ov.get("toll_frac", 0.03), alpha)
    if ov.get("no_oneway"):
        ow_r, ow_c = {}, {}
    if ov.get("no_tolls"):
        tolls = {}
    city = City(grid, terrain, start, stops, oneway_rows=ow_r, oneway_cols=ow_c, tolls=tolls,
                alpha=alpha, name=f"instance {inst['instance_id']}")
    if "budget" in ov:
        city.budget = int(ov["budget"])
    else:
        city.budget = calibrate_budget(city)
    return inst, city


def random_scenario(k, terrain_cost, size_range=(14, 19), stop_range=(3, 5), alpha=0.10):
    """Extra scenario k, seeded from the CMS IDs (Part C.2)."""
    rng = np.random.default_rng(seed_from("scenario", k))
    from oel_instance import reachable
    from search import calibrate_budget
    n = int(rng.integers(size_range[0], size_range[1] + 1))
    n_stops = int(rng.integers(stop_range[0], stop_range[1] + 1))
    density = float(rng.uniform(0.15, 0.30))
    while True:
        grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
        grid[rng.random((n, n)) < density] = -1
        free = np.argwhere(grid >= 0)
        pick = free[rng.choice(len(free), 1 + n_stops, replace=False)]
        start, stops = tuple(map(int, pick[0])), [tuple(map(int, p)) for p in pick[1:]]
        if reachable(grid.tolist(), start, stops):
            break
    ow_r, ow_c, tolls = generate_twists(grid, terrain_cost, start, stops, seed_from("scenario-twists", k), alpha=alpha)
    city = City(grid, terrain_cost, start, stops, oneway_rows=ow_r, oneway_cols=ow_c, tolls=tolls,
                alpha=alpha, name=f"scenario {k}")
    city.budget = calibrate_budget(city)
    return city
