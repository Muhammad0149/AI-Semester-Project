"""Search problem and from-scratch search algorithms (Part B).

State  s = (cell, delivered_mask, budget_left)
  cell           : cell id r*n + c
  delivered_mask : bit i set when stop i has been visited (a parcel is dropped when the agent enters the stop)
  budget_left    : toll money still available (constant 0 when the budget twist is switched off)
Action : move N/S/W/E if the cell is free, the one-way rule allows it and the toll fits in the budget
Cost   : base_cost(next) * (1 + alpha * parcels_on_board) + toll(next)
Goal   : delivered_mask == all stops
"""
import heapq
import itertools
import time
import tracemalloc
from collections import deque
from dataclasses import dataclass, field

INF = float("inf")


class DeliveryProblem:
    def __init__(self, city, start=None, stops=None, use_budget=True, budget=None):
        self.city = city
        self.start = city.cid(start if start is not None else city.start)
        self.stop_cells = [city.cid(s) for s in (stops if stops is not None else city.stops)]
        self.K = len(self.stop_cells)
        self.full = (1 << self.K) - 1
        self.stop_bit = {}
        for i, s in enumerate(self.stop_cells):
            self.stop_bit[s] = self.stop_bit.get(s, 0) | (1 << i)
        b = city.budget if budget is None else budget
        self.use_budget = bool(use_budget) and b is not None
        self.budget = int(b) if self.use_budget else 0
        self.pop = [bin(m).count("1") for m in range(self.full + 1)]
        self.factor = [1.0 + city.alpha * (self.K - self.pop[m]) for m in range(self.full + 1)]

    def initial(self):
        return (self.start, self.stop_bit.get(self.start, 0), self.budget)

    def is_goal(self, s):
        return s[1] == self.full

    def successors(self, s):
        cell, mask, b = s
        f = self.factor[mask]
        sb = self.stop_bit
        out = []
        if self.use_budget:
            for j, base, toll, a in self.city.adj[cell]:
                if toll > b:
                    continue
                out.append((a, (j, mask | sb.get(j, 0), b - toll), base * f + toll))
        else:
            for j, base, toll, a in self.city.adj[cell]:
                out.append((a, (j, mask | sb.get(j, 0), b), base * f + toll))
        return out

    def step_cost(self, s, s2):
        for _, t, c in self.successors(s):
            if t == s2:
                return c
        raise ValueError("not a successor")

    def path_cost(self, states):
        return sum(self.step_cost(a, b) for a, b in zip(states, states[1:]))

    def cells(self, states):
        return [self.city.rc(s[0]) for s in states]


@dataclass
class Result:
    algo: str
    status: str = "failure"
    cost: float = INF
    path: list = field(default_factory=list)
    expanded: int = 0
    generated: int = 0
    max_stored: int = 0
    runtime: float = 0.0
    peak_kb: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def found(self):
        return self.status == "found"

    def row(self):
        return {"algo": self.algo, "status": self.status, "cost": round(self.cost, 2) if self.found else None,
                "steps": len(self.path) - 1 if self.found else None, "expanded": self.expanded,
                "generated": self.generated, "max_stored": self.max_stored,
                "runtime_s": round(self.runtime, 4), "peak_kb": round(self.peak_kb, 1)}


def _trace(parent, s):
    path = []
    while s is not None:
        path.append(s)
        s = parent[s]
    return path[::-1]


# ---------------------------------------------------------------- uninformed
def bfs(p, node_limit=None, **_):
    """Breadth-first graph search (fewest moves, ignores costs). Goal test on generation."""
    r = Result("BFS")
    s0 = p.initial()
    parent = {s0: None}
    if p.is_goal(s0):
        r.status, r.path = "found", [s0]
    frontier = deque([s0])
    while frontier and not r.found:
        s = frontier.popleft()
        r.expanded += 1
        for _, s2, _c in p.successors(s):
            r.generated += 1
            if s2 in parent:
                continue
            parent[s2] = s
            if p.is_goal(s2):
                r.status, r.path = "found", _trace(parent, s2)
                break
            frontier.append(s2)
        r.max_stored = max(r.max_stored, len(parent))
        if node_limit and r.expanded >= node_limit:
            r.status = "node_limit"
            break
    if r.found:
        r.cost = p.path_cost(r.path)
    return r


def best_first(p, h=None, w_g=1.0, w_h=1.0, name="A*", mem_limit=None, node_limit=None, on_expand=None):
    """Generic best-first graph search with f = w_g*g + w_h*h.
    UCS: h=None. A*: w_g=w_h=1. Weighted A*: w_h>1. Greedy: w_g=0."""
    r = Result(name)
    h = h or (lambda s: 0.0)
    s0 = p.initial()
    g = {s0: 0.0}
    parent = {s0: None}
    tie = itertools.count()
    frontier = [(w_h * h(s0), next(tie), s0)]
    closed = set()
    while frontier:
        _, _, s = heapq.heappop(frontier)
        if s in closed:
            continue
        if p.is_goal(s):
            r.status, r.path, r.cost = "found", _trace(parent, s), g[s]
            break
        closed.add(s)
        r.expanded += 1
        if on_expand:
            on_expand(s)
        gs = g[s]
        for _, s2, c in p.successors(s):
            r.generated += 1
            if s2 in closed:
                continue
            ng = gs + c
            if ng < g.get(s2, INF) - 1e-12:
                g[s2] = ng
                parent[s2] = s
                heapq.heappush(frontier, (w_g * ng + w_h * h(s2), next(tie), s2))
        stored = len(g) + len(frontier)
        if stored > r.max_stored:
            r.max_stored = stored
        if mem_limit and stored > mem_limit:
            r.status = "memory_limit"
            break
        if node_limit and r.expanded >= node_limit:
            r.status = "node_limit"
            break
    return r


def ucs(p, **kw):
    return best_first(p, None, name="UCS", **kw)


def astar(p, h, name="A*", **kw):
    return best_first(p, h, name=name, **kw)


def greedy(p, h, name="Greedy", **kw):
    return best_first(p, h, w_g=0.0, w_h=1.0, name=name, **kw)


def dls(p, limit, table_limit=None, node_limit=None, use_table=True, name="DLS"):
    """Depth-limited DFS (iterative stack).
    A transposition table best_depth[state] prunes a state reached again at an equal or greater depth.
    table_limit caps the table (memory limit); without the table only states on the current path are
    excluded (pure tree search with cycle check, memory O(depth))."""
    r = Result(name)
    s0 = p.initial()
    if p.is_goal(s0):
        r.status, r.path, r.cost = "found", [s0], 0.0
        return r
    best = {s0: 0} if use_table else {}
    on_path = {s0}
    stack = [(s0, iter(p.successors(s0)), 0, 0.0)]
    r.expanded = 1
    cutoff = False
    while stack:
        s, it, d, gc = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            stack.pop()
            on_path.discard(s)
            continue
        _, s2, c = nxt
        r.generated += 1
        if s2 in on_path:
            continue
        d2 = d + 1
        if use_table:
            bd = best.get(s2)
            if bd is not None and bd <= d2:
                continue
            if table_limit is None or len(best) < table_limit or bd is not None:
                best[s2] = d2
        if p.is_goal(s2):
            r.status = "found"
            r.path = [e[0] for e in stack] + [s2]
            r.cost = gc + c
            break
        if d2 >= limit:
            cutoff = True
            continue
        stack.append((s2, iter(p.successors(s2)), d2, gc + c))
        on_path.add(s2)
        r.expanded += 1
        stored = len(stack) + len(best)
        if stored > r.max_stored:
            r.max_stored = stored
        if node_limit and r.expanded >= node_limit:
            r.status = "node_limit"
            break
    if not r.found and r.status != "node_limit":
        r.status = "cutoff" if cutoff else "failure"
    r.extra["limit"] = limit
    return r


def ids(p, max_depth=10_000, start_depth=0, table_limit=None, node_limit=None, use_table=True):
    """Iterative deepening: DLS with limit 0, 1, 2, ... Finds the shallowest (fewest-move) solution."""
    r = Result("IDS")
    for limit in range(start_depth, max_depth + 1):
        left = None if node_limit is None else node_limit - r.expanded
        if left is not None and left <= 0:
            r.status = "node_limit"
            break
        it = dls(p, limit, table_limit=table_limit, node_limit=left, use_table=use_table)
        r.expanded += it.expanded
        r.generated += it.generated
        r.max_stored = max(r.max_stored, it.max_stored)
        r.extra["iterations"] = limit - start_depth + 1
        if it.found:
            r.status, r.path, r.cost = "found", it.path, it.cost
            break
        if it.status == "node_limit":
            r.status = "node_limit"
            break
        if it.status == "failure":
            break
    return r


# ---------------------------------------------------------------- measurement
def measure(fn, *args, memory=True, timing=True, **kw):
    """Run twice: once for wall time, once under tracemalloc for peak memory (tracemalloc slows code)."""
    res = None
    if timing:
        t0 = time.perf_counter()
        res = fn(*args, **kw)
        res.runtime = time.perf_counter() - t0
    if memory:
        tracemalloc.start()
        t0 = time.perf_counter()
        res2 = fn(*args, **kw)
        t1 = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if res is None:
            res = res2
            res.runtime = t1
        res.peak_kb = peak / 1024
    return res


def calibrate_budget(city):
    """Toll budget = half of the tolls paid on the best route without a budget (so the twist binds),
    raised one unit at a time if that would make the city unsolvable."""
    from heuristics import make_pdr
    p = DeliveryProblem(city, use_budget=False)
    h = make_pdr(p)
    r = astar(p, h)
    if not r.found:
        return 0
    paid = sum(city.toll_arr[s[0]] for s in r.path[1:])
    b = int(paid // 2)
    while b < paid and not astar(DeliveryProblem(city, budget=b), h).found:
        b += 1
    return b
