"""Task 2 - Fleet scheduling as a CSP.

Variable  X_p = (vehicle, slot) for every parcel p.
Constraints
  (a) window     : slot in [e_p, l_p]                                         (unary)
  (b) class      : class_p in capabilities(vehicle)                           (unary)
  (c) capacity   : |{p : X_p = (v, t)}| <= capacity                           (n-ary, per trip)
  (d) travel time: the trip of (v, t) - depot -> its parcels (nearest-neighbour order) -> depot,
                   priced with cost(a, b) from the OEL planner, plus service time - fits in one slot
  (e) depot dock : at most charging_bays * DOCK_TURNS vehicles start a trip in the same slot
  (f) toll budget: (twist toll_gates_budget) the tolls of the round trips of the parcels given to a
                   vehicle stay within that vehicle's daily toll budget
Solvers: backtracking + MRV + forward checking (daily instance), min-conflicts (stress instance).
"""
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from core import depot_component, seed_from

DOCK_TURNS = 3          # one bay serves three vehicles per slot (load + charge takes a third of a slot)
SLOT_LEN = 450.0        # length of one time slot in cost units (the longest single round trip is ~400)
SERVICE_TIME = 4.0      # hand-over time per stop, in cost units
TOLL_FACTOR = 1.2       # daily toll budget per vehicle = factor * (total round-trip tolls / fleet)


@dataclass
class Parcel:
    pid: int
    dest: tuple
    cls: str
    win: tuple          # (first slot, last slot)
    toll: int = 0       # tolls on the depot -> dest -> depot round trip


def generate_parcels(city, ext, n, seed_label, horizon=None):
    rng = np.random.default_rng(seed_from("parcels", seed_label))
    cells = [c for c in depot_component(city) if c != city.start]
    H = horizon or ext["horizon_slots"]
    w = ext["time_window_width_slots"]
    classes = ext["special_parcel_classes"]
    out = []
    for pid in range(n):
        dest = cells[int(rng.integers(len(cells)))]
        u = rng.random()
        cls = classes[0] if u < 0.12 else (classes[1] if u < 0.35 else "standard")
        e = int(rng.integers(0, H - w + 1))
        out.append(Parcel(pid, dest, cls, (e, e + w - 1)))
    return out


class FleetCSP:
    def __init__(self, city, ext, parcels, slot_len, vehicles=None, slots=None, toll_budget=None,
                 relax_windows=False):
        self.city = city
        self.depot = city.start
        self.parcels = parcels
        self.P = len(parcels)
        self.cap = ext["vehicle_capacity"]
        self.caps = ext["vehicle_capabilities"]
        self.vehicles = list(range(ext["fleet_size"])) if vehicles is None else list(vehicles)
        self.slots = list(range(ext["horizon_slots"])) if slots is None else list(slots)
        self.dock = ext["charging_bays"] * DOCK_TURNS
        self.slot_len = slot_len
        # cost(a, b) from the OEL planner (Dijkstra on the directed, tolled city) for all parcel nodes
        nodes = [self.depot] + [p.dest for p in parcels]
        self.dist = {}
        for a in set(nodes):
            d, tl, _ = city.dist_from(city.cid(a))
            self.dist[a] = (d, tl)
        for p in parcels:
            p.toll = self.dist[self.depot][1][city.cid(p.dest)] + self.dist[p.dest][1][city.cid(self.depot)]
        total_toll = sum(p.toll for p in parcels)
        self.toll_budget = toll_budget if toll_budget is not None else \
            max(4, int(math.ceil(TOLL_FACTOR * total_toll / max(1, len(self.vehicles)))))
        self.domains0 = []
        for p in parcels:
            ts = self.slots if relax_windows else [t for t in self.slots if p.win[0] <= t <= p.win[1]]
            vs = [v for v in self.vehicles if p.cls in self.caps[v]]
            self.domains0.append([(v, t) for t in ts for v in vs])
        self._trip_cache = {}

    # ---------------------------------------------------------------- helpers
    def c(self, a, b):
        return self.dist[a][0][self.city.cid(b)]

    def trip_time(self, members):
        """Nearest-neighbour tour depot -> parcels -> depot plus service time (constraint d)."""
        key = tuple(sorted(members))
        hit = self._trip_cache.get(key)
        if hit is not None:
            return hit
        left = {self.parcels[i].dest for i in key}
        pos, total = self.depot, 0.0
        while left:
            nxt = min(left, key=lambda d: (self.c(pos, d), d))
            total += self.c(pos, nxt)
            pos = nxt
            left.discard(nxt)
        total += self.c(pos, self.depot) + SERVICE_TIME * len(key)
        self._trip_cache[key] = total
        return total

    def constraint_table(self):
        return [
            {"id": "a", "rule": "time window", "scope": "X_p", "check": "t_p in [e_p, l_p]", "type": "unary"},
            {"id": "b", "rule": "special class", "scope": "X_p", "check": "class_p in caps(v_p)", "type": "unary"},
            {"id": "c", "rule": "capacity", "scope": "all p with X_p=(v,t)", "check": f"count <= {self.cap}",
             "type": "n-ary"},
            {"id": "d", "rule": "travel time", "scope": "all p with X_p=(v,t)",
             "check": f"NN-tour cost(OEL cost(a,b)) + {SERVICE_TIME:g}/stop <= {self.slot_len:g}", "type": "n-ary"},
            {"id": "e", "rule": "depot dock", "scope": "all p with t_p=t",
             "check": f"#vehicles active in t <= {self.dock}", "type": "n-ary"},
            {"id": "f", "rule": "toll budget (twist)", "scope": "all p with v_p=v",
             "check": f"sum toll_p <= {self.toll_budget}", "type": "n-ary"}]

    # ---------------------------------------------------------------- solution checking
    def violations(self, assign):
        groups = defaultdict(list)
        tolls = defaultdict(int)
        active = defaultdict(set)
        bad = 0
        for p, (v, t) in assign.items():
            groups[(v, t)].append(p)
            tolls[v] += self.parcels[p].toll
            active[t].add(v)
            if (v, t) not in self.domains0[p]:
                bad += 1
        for key, g in groups.items():
            bad += len(g) > self.cap
            bad += self.trip_time(g) > self.slot_len + 1e-9
        bad += sum(1 for v in tolls if tolls[v] > self.toll_budget)
        bad += sum(1 for t in active if len(active[t]) > self.dock)
        return bad


class _State:
    def __init__(self):
        self.groups = defaultdict(list)
        self.tolls = defaultdict(int)
        self.active = defaultdict(int)     # slot -> number of vehicles with at least one parcel


def backtracking(csp, max_assign=300_000, time_limit=60.0, use_mrv=True, use_fc=True):
    """Backtracking search with MRV variable ordering, least-added-time value ordering and forward checking."""
    st = _State()
    domains = [set(d) for d in csp.domains0]
    assign = {}
    stats = {"assignments": 0, "backtracks": 0, "status": "solved"}
    t0 = time.perf_counter()
    if any(not d for d in domains):
        stats["status"] = "infeasible (empty domain)"
        return None, stats

    def ok(p, val):
        v, t = val
        g = st.groups[(v, t)]
        if len(g) + 1 > csp.cap:
            return False
        if st.tolls[v] + csp.parcels[p].toll > csp.toll_budget:
            return False
        if not g and st.active[t] + 1 > csp.dock:
            return False
        return csp.trip_time(g + [p]) <= csp.slot_len + 1e-9

    def place(p, val, sign):
        v, t = val
        g = st.groups[(v, t)]
        if sign > 0:
            if not g:
                st.active[t] += 1
            g.append(p)
            st.tolls[v] += csp.parcels[p].toll
        else:
            g.remove(p)
            if not g:
                st.active[t] -= 1
            st.tolls[v] -= csp.parcels[p].toll

    def select():
        unassigned = [p for p in range(csp.P) if p not in assign]
        if not use_mrv:
            return unassigned[0]
        # MRV; ties: parcel with the larger toll, then the earlier deadline
        return min(unassigned, key=lambda p: (len(domains[p]), -csp.parcels[p].toll, csp.parcels[p].win[1]))

    def order(p):
        def added(val):
            g = st.groups[val]
            return csp.trip_time(g + [p]) - (csp.trip_time(g) if g else 0.0)
        return sorted(domains[p], key=lambda val: (added(val), val[1]))

    def forward_check(p, val):
        v, t = val
        pruned = []
        for q in range(csp.P):
            if q in assign:
                continue
            dq = domains[q]
            for w in list(dq):
                if (w[0] == v or w[1] == t) and not ok(q, w):
                    dq.discard(w)
                    pruned.append((q, w))
            if not dq:
                return pruned, False
        return pruned, True

    def recurse():
        if len(assign) == csp.P:
            return True
        if stats["assignments"] >= max_assign or time.perf_counter() - t0 > time_limit:
            stats["status"] = "limit reached"
            return False
        p = select()
        for val in order(p):
            if not ok(p, val):
                continue
            stats["assignments"] += 1
            assign[p] = val
            place(p, val, +1)
            pruned, alive = forward_check(p, val) if use_fc else ([], True)
            if alive and recurse():
                return True
            for q, w in pruned:
                domains[q].add(w)
            place(p, val, -1)
            del assign[p]
            stats["backtracks"] += 1
            if stats["status"] == "limit reached":
                return False
        return False

    import sys
    sys.setrecursionlimit(max(10_000, 4 * csp.P + 100))
    solved = recurse()
    stats["time_s"] = time.perf_counter() - t0
    if not solved:
        if stats["status"] == "solved":
            stats["status"] = "no solution"
        return None, stats
    return dict(assign), stats


def min_conflicts(csp, max_steps=100_000, seed=0, time_limit=60.0, noise=0.05):
    """Min-conflicts local search on complete assignments (domains already respect rules a and b)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    groups = defaultdict(list)
    tolls = defaultdict(int)
    active = defaultdict(set)
    assign = {}
    stats = {"assignments": 0, "steps": 0, "status": "solved"}

    def conflicts(p, val):
        """Weighted number of violated constraints p takes part in if p is (re)placed at val.
        Overflows are graded so that the search can see progress inside a violated constraint."""
        v, t = val
        g = [q for q in groups[val] if q != p]
        n = 0.0
        if len(g) + 1 > csp.cap:
            n += len(g) + 1 - csp.cap
        tt = csp.trip_time(g + [p])
        if tt > csp.slot_len + 1e-9:
            n += 1.0 + (tt - csp.slot_len) / csp.slot_len
        tv = tolls[v] - (csp.parcels[p].toll if assign.get(p, (None,))[0] == v else 0)
        if tv + csp.parcels[p].toll > csp.toll_budget:
            n += 1.0 + (tv + csp.parcels[p].toll - csp.toll_budget) / csp.toll_budget
        others = set(active[t])
        cur = assign.get(p)
        if cur is not None and cur[1] == t and groups[cur] == [p]:
            others.discard(cur[0])          # p alone made its vehicle active in t
        excess = len(others | {v}) - csp.dock
        if excess > 0:
            # shared by the members of the trip: small trips feel more pressure to leave the slot
            n += 1.0 + excess / (len(g) + 1)
        return n

    def put(p, val):
        old = assign.get(p)
        if old is not None:
            groups[old].remove(p)
            tolls[old[0]] -= csp.parcels[p].toll
            if not groups[old]:
                active[old[1]].discard(old[0])
        assign[p] = val
        groups[val].append(p)
        tolls[val[0]] += csp.parcels[p].toll
        active[val[1]].add(val[0])
        stats["assignments"] += 1

    # greedy initial assignment, random variable order
    for p in rng.permutation(csp.P):
        p = int(p)
        dom = csp.domains0[p]
        if not dom:
            stats["status"] = "infeasible (empty domain)"
            return None, stats
        scores = [conflicts(p, val) for val in dom]
        best = min(scores)
        put(p, dom[int(rng.choice([i for i, s in enumerate(scores) if s == best]))])
    history = []
    while True:
        conflicted = [p for p in range(csp.P) if conflicts(p, assign[p]) > 0]
        history.append(len(conflicted))
        if not conflicted:
            break
        if stats["steps"] >= max_steps or time.perf_counter() - t0 > time_limit:
            stats["status"] = "limit reached"
            break
        p = int(rng.choice(conflicted))
        dom = csp.domains0[p]
        if rng.random() < noise:          # random walk step to leave plateaus
            put(p, dom[int(rng.integers(len(dom)))])
        else:
            scores = [conflicts(p, val) for val in dom]
            best = min(scores)
            put(p, dom[int(rng.choice([i for i, s in enumerate(scores) if s <= best + 1e-12]))])
        stats["steps"] += 1
    stats["time_s"] = time.perf_counter() - t0
    stats["final_conflicted"] = history[-1]
    stats["history"] = history
    return (dict(assign) if stats["status"] == "solved" else dict(assign)), stats


def schedule_rows(csp, assign):
    """Per trip summary used by the dashboard and the report."""
    groups = defaultdict(list)
    for p, val in assign.items():
        groups[val].append(p)
    rows = []
    for (v, t), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append({"slot": t, "vehicle": v, "parcels": len(g), "trip_time": round(csp.trip_time(g), 1),
                     "classes": ",".join(sorted({csp.parcels[p].cls for p in g})),
                     "tolls": sum(csp.parcels[p].toll for p in g)})
    return rows
