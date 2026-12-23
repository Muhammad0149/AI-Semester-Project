"""Task 4.1 - the daily control-tower loop.

For every simulated day:  schedule (CSP)  ->  route every trip (OEL planner, risk-aware costs in C2)
->  vehicles move (slips, random delays, the rival)  ->  reschedule when a disruption event fires.

Configurations
  C0  OEL planner only: parcels are handed out round-robin to capable vehicles, trips run back to back,
      no time windows, no dock or travel-time checks, plain costs.
  C1  C0 + CSP scheduling (backtracking + MRV + forward checking, min-conflicts fallback).
  C2  C1 + risk-aware costs  c' = c (1 + lambda P(delay))  from the Bayesian network.
"""
import math
from collections import defaultdict

import numpy as np

import csp as C
from core import INF, RUSH_SLOTS, manhattan, plan, road_segments, seed_from
from rival import GameContext, rival_decide, vehicle_decide

INTERCEPT_PENALTY = 15.0     # time lost when the rival catches a vehicle
MAX_TRIP_STEPS = 600
PATIENCE = 8                 # evasive moves in a row before the vehicle stops dodging
COOLDOWN = 15                # moves it then follows its route regardless of the rival


class Day:
    """Everything random about one day (identical for C0, C1 and C2 so the comparison is paired)."""

    def __init__(self, day, city, ext):
        rng = np.random.default_rng(seed_from("day", day))
        self.day = day
        self.weather = ["clear", "rain", "storm"][int(rng.choice(3, p=[0.6, 0.3, 0.1]))]
        free = np.argwhere(np.isfinite(city.base_map))
        self.event = None
        if rng.random() < 0.6:
            c = tuple(int(x) for x in free[int(rng.integers(len(free)))])
            s0 = int(rng.integers(0, ext["horizon_slots"] - 2))
            self.event = {"center": c, "radius": 5, "slots": (s0, s0 + 2)}
        self.vehicle_cond = ["poor" if rng.random() < 0.2 else "good" for _ in range(ext["fleet_size"])]
        self.parcels = C.generate_parcels(city, ext, ext["parcels_per_day"], f"day{day}")
        self.exec_seed = seed_from("exec", day)


class Sim:
    def __init__(self, city, ext, risk, cfg, day, slot_len=None, record=False, verbose=False):
        self.city0 = city
        self.city = city                    # current true city (changes on a road closure)
        self.ext = ext
        self.risk = risk
        self.cfg = cfg
        self.day = day
        self.L = slot_len or C.SLOT_LEN
        self.H = ext["horizon_slots"]
        self.depot = city.start
        self.rng = np.random.default_rng(day.exec_seed)
        self.parcels = {p.pid: p for p in day.parcels}
        self.done = {}                      # pid -> (time, on_time)
        self.failed = set()
        self.started = set()
        self.broken = set()
        self.free_at = defaultdict(float)
        self.route_cost = 0.0
        self.interceptions = 0
        self.replans = 0
        self.slips = 0
        self.reschedules = 0
        self.swarm_slot = None
        self.rival_extra = 0
        self.outage = set()
        self.events = []
        self.record = record
        self.trips_log = []
        self.schedule_log = []
        self.verbose = verbose
        cells = [i for i in range(city.n * city.n) if city.adj[i]]
        far = [i for i in cells if manhattan(city.rc(i), self.depot) >= 10]
        self.rival = city.rc(int(self.rng.choice(far)))
        self._plan_cities = {}
        self.trips = {}                     # (v, t) -> [pid]   (C1/C2)
        self.queues = defaultdict(list)     # v -> [[pid,...], ...] (C0)

    # ------------------------------------------------------------------ scheduling
    def alive(self):
        return [v for v in range(self.ext["fleet_size"]) if v not in self.broken]

    def pending(self):
        return [p for pid, p in self.parcels.items()
                if pid not in self.done and pid not in self.failed and pid not in self.started]

    def schedule(self, t_from):
        pend = self.pending()
        if self.cfg == "C0":
            self.queues = defaultdict(list)
            per_v = defaultdict(list)
            alive = self.alive()
            k = 0
            for p in sorted(pend, key=lambda p: p.pid):
                capable = [v for v in alive if p.cls in self.ext["vehicle_capabilities"][v]]
                if not capable:
                    self.failed.add(p.pid)
                    continue
                per_v[capable[k % len(capable)]].append(p.pid)
                k += 1
            cap = self.ext["vehicle_capacity"]
            for v, ids in per_v.items():
                self.queues[v] = [ids[i:i + cap] for i in range(0, len(ids), cap)]
            return {"method": "round-robin", "assignments": len(pend)}
        slots = [t for t in range(t_from, self.H) if t not in self.outage]
        relax = any(p.win[1] < t_from for p in pend)
        parcels = [C.Parcel(i, p.dest, p.cls, p.win) for i, p in enumerate(pend)]
        if relax:   # windows already missed: allow any remaining slot (those parcels will be late)
            for q in parcels:
                if q.win[1] < t_from:
                    q.win = (t_from, self.H - 1)
        csp = C.FleetCSP(self.city, self.ext, parcels, self.L, vehicles=self.alive(), slots=slots)
        assign, st = C.backtracking(csp, max_assign=50_000, time_limit=10)
        method = "backtracking"
        if assign is None:
            assign, st = C.min_conflicts(csp, max_steps=20_000, seed=self.day.day, time_limit=15)
            method = "min-conflicts"
            if assign is None:
                assign = {}
            elif st.get("status") != "solved":
                # over-constrained (e.g. fewer vehicles than the parcels need): drop parcels one by one,
                # each time the one whose removal removes most violations, until the schedule is valid
                dropped = 0
                while assign and csp.violations(assign) > 0:
                    base = csp.violations(assign)
                    best_p, best_v = None, base
                    for q in list(assign):
                        val = assign.pop(q)
                        b = csp.violations(assign)
                        assign[q] = val
                        if b < best_v:
                            best_p, best_v = q, b
                    if best_p is None:          # no single removal helps: drop the latest-window parcel
                        best_p = max(assign, key=lambda q: parcels[q].win[1])
                    del assign[best_p]
                    dropped += 1
                method = f"min-conflicts + repair (dropped {dropped})"
                st["dropped"] = dropped
        self.trips = defaultdict(list)
        for i, (v, t) in assign.items():
            self.trips[(v, t)].append(pend[i].pid)
        for p in pend:
            if not any(p.pid in g for g in self.trips.values()):
                self.failed.add(p.pid)
        if self.record:
            self.schedule_log.append({"from_slot": t_from, "method": method,
                                      "trips": {f"{v},{t}": g for (v, t), g in self.trips.items()}})
        return {"method": method, "assignments": st.get("assignments", 0), "status": st.get("status")}

    # ------------------------------------------------------------------ disruptions
    def disrupt(self, ev, t):
        kind, target = ev["type"], ev["target"]
        if kind == "vehicle_breakdown":
            self.broken.add(target)
        elif kind == "road_closure":
            seg = road_segments(self.city0)[target]
            bm = self.city.base_map.copy()
            for r, c in seg:
                bm[r, c] = INF
            self.city = self.city.with_base_map(bm, name="closure")
            self._plan_cities = {}
            for pid, p in self.parcels.items():
                if p.dest in seg and pid not in self.done:
                    self.failed.add(pid)
        elif kind == "rival_swarm":
            self.swarm_slot = t
            self.rival_extra = target
        elif kind == "depot_outage":
            self.outage |= set(range(t, min(self.H, t + target)))
        elif kind == "rush_parcel":
            rng = np.random.default_rng(seed_from("rush", self.day.day))
            extra = C.generate_parcels(self.city, self.ext, target, f"rush{self.day.day}")
            nid = max(self.parcels) + 1
            for p in extra:
                w = self.ext["time_window_width_slots"]
                p.pid, p.win = nid, (t, min(self.H - 1, t + w - 1))
                self.parcels[nid] = p
                nid += 1
        self.events.append({"slot": t, "type": kind, "target": target})
        info = self.schedule(t)
        self.reschedules += 1
        self.events[-1]["reschedule"] = info

    # ------------------------------------------------------------------ routing
    def plan_city(self, t, v):
        if self.cfg != "C2":
            return self.city
        key = (t, self.day.vehicle_cond[v])
        if key not in self._plan_cities:
            P = self.risk.risk_map(self.city, self.day.weather, t, self.day.event, self.day.vehicle_cond[v])
            self._plan_cities[key] = self.city.with_base_map(
                self.risk.risk_aware_map(self.city, P, self.ext["risk_lambda"]), name="risk-aware")
        return self._plan_cities[key]

    def true_risk(self, t, v):
        key = ("true", t, self.day.vehicle_cond[v])
        if key not in self._plan_cities:
            self._plan_cities[key] = self.risk.risk_map(self.city, self.day.weather, t, self.day.event,
                                                         self.day.vehicle_cond[v])
        return self._plan_cities[key]

    def drive(self, v, t, start_time, goals_pids, to_depot=False):
        """Drive one leg (deliveries, or the way back to the depot). Returns the clock at the end."""
        city = self.city
        pc = self.plan_city(t, v)
        P = self.true_risk(t, v)
        rng = self.rng
        pos, clock = (self.depot if not to_depot else self._pos), start_time
        if to_depot:
            remaining = {self.depot}
        else:
            remaining = {self.parcels[pid].dest for pid in goals_pids}
        by_dest = defaultdict(list)
        for pid in goals_pids:
            by_dest[self.parcels[pid].dest].append(pid)
        route, _ = plan(pos, list(remaining), pc)
        if route is None:
            for pid in goals_pids:
                self.failed.add(pid)
            self._pos = pos
            return clock
        ctx = GameContext(city, list(remaining), start=pos)
        ctx.replan(city.cid(pos), 0)
        mask = 0
        path = [pos]
        rival_path = [self.rival]
        i, steps = 0, 0
        streak = cooldown = 0
        onboard = len(goals_pids)
        while remaining and steps < MAX_TRIP_STEPS:
            steps += 1
            if i + 1 >= len(route):
                route, _ = plan(pos, list(remaining), pc)
                self.replans += 1
                i = 0
                if route is None or len(route) < 2:
                    break
            nxt = route[i + 1]
            deviate = False
            if cooldown > 0:
                cooldown -= 1
            elif manhattan(pos, self.rival) <= 3:          # adversarial look-ahead near the rival
                s = (city.cid(pos), city.cid(self.rival), mask, ctx.budget0, 99)
                m, _ = vehicle_decide(ctx, s, 4)
                if m is not None and city.rc(m[0]) != nxt:
                    nxt, deviate = city.rc(m[0]), True
                    streak += 1
                    if streak >= PATIENCE:                  # stand-off: stop dodging, push through
                        cooldown, streak = COOLDOWN, 0
                else:
                    streak = 0
            else:
                streak = 0
            if rng.random() < 0.1 * (self.ext.get("slip_scale", 1.0)):   # slip (instance p = 0.10)
                alts = [city.rc(j) for j, _, _, _ in city.adj[city.cid(pos)] if city.rc(j) != nxt]
                if alts:
                    nxt = alts[int(rng.integers(len(alts)))]
                    deviate = True
                    self.slips += 1
            j = city.cid(nxt)
            base = city.base_list[j]
            if not math.isfinite(base):
                route, _ = plan(pos, list(remaining), pc)
                self.replans += 1
                i = 0
                continue
            clock += base * (2.0 if rng.random() < (P[nxt] if np.isfinite(P[nxt]) else 0) else 1.0)
            self.route_cost += base * (1 + city.alpha * onboard) + city.toll_arr[j]
            pos = nxt
            path.append(pos)
            if pos in remaining:
                remaining.discard(pos)
                for pid in by_dest.get(pos, []):
                    p = self.parcels[pid]
                    on_time = p.win[0] * self.L <= clock <= (p.win[1] + 1) * self.L
                    self.done[pid] = (clock, on_time)
                    onboard -= 1
                mask = sum(1 << k for k, s in enumerate(ctx.stops) if s not in remaining)
            # the rival answers (extra moves during a swarm)
            for _ in range(1 + (self.rival_extra if self.swarm_slot == t else 0)):
                s = (city.cid(pos), city.cid(self.rival), mask, ctx.budget0, 99)
                rj, _ = rival_decide(ctx, s, 3, "interceptor")
                self.rival = city.rc(rj)
                rival_path.append(self.rival)
                if self.rival == pos:
                    self.interceptions += 1
                    clock += INTERCEPT_PENALTY
                    cells = [k for k in range(city.n * city.n) if city.adj[k] and
                             manhattan(city.rc(k), pos) >= 10]
                    self.rival = city.rc(int(rng.choice(cells)))
                    break
            if deviate:
                if remaining:
                    route, _ = plan(pos, list(remaining), pc)
                    self.replans += 1
                    i = 0
                    if route is None:
                        break
                    ctx.replan(city.cid(pos), mask)
                continue
            i += 1
        for pid in goals_pids:
            if pid not in self.done:
                self.failed.add(pid)
        self._pos = pos
        if self.record:
            self.trips_log.append({"vehicle": v, "slot": t, "start": start_time, "end": clock,
                                   "parcels": list(goals_pids), "path": path, "rival": rival_path,
                                   "to_depot": to_depot})
        return clock

    def run_trip(self, v, t, pids, start_time):
        for pid in pids:
            self.started.add(pid)
        live = [pid for pid in pids if pid not in self.failed]
        clock = self.drive(v, t, start_time, live) if live else start_time
        if live:
            clock = self.drive(v, t, clock, [], to_depot=True)
        self.free_at[v] = clock

    # ------------------------------------------------------------------ the day
    def run(self):
        self.schedule(0)
        events = {e["slot"]: e for e in self.ext["disruptions"]}
        for t in range(self.H):
            if t in events:
                self.disrupt(events[t], t)
            if t in self.outage:
                continue
            slot_start, slot_end = t * self.L, (t + 1) * self.L
            for v in self.alive():
                if self.cfg == "C0":
                    while self.queues.get(v) and self.free_at[v] < slot_end:
                        trip = self.queues[v].pop(0)
                        self.run_trip(v, t, trip, max(self.free_at[v], 0.0))
                else:
                    trip = self.trips.get((v, t))
                    if trip:
                        self.run_trip(v, t, trip, max(slot_start, self.free_at[v]))
        for pid in self.parcels:        # whatever is left at the end of the day is a failure
            if pid not in self.done:
                self.failed.add(pid)
        n = len(self.parcels)
        on_time = sum(1 for pid, (_, ok) in self.done.items() if ok)
        return {"day": self.day.day, "config": self.cfg, "parcels": n, "delivered": len(self.done),
                "on_time": on_time, "on_time_rate": round(on_time / n, 3), "route_cost": round(self.route_cost, 1),
                "interceptions": self.interceptions, "replans": self.replans, "slips": self.slips,
                "reschedules": self.reschedules, "weather": self.day.weather}


def run_day(day_idx, cfg, city, ext, risk, record=False, slot_len=None):
    day = Day(day_idx, city, ext)
    sim = Sim(city, ext, risk, cfg, day, slot_len=slot_len, record=record)
    out = sim.run()
    return (out, sim) if record else out


def reschedule_after(event, target, slot, city, ext, day_idx=0):
    """Used by the dispatcher tool `reschedule`: replay day `day_idx` up to `slot`, apply the event and
    solve the CSP again for the parcels that are still waiting."""
    day = Day(day_idx, city, ext)
    sim = Sim(city, ext, None, "C1", day)
    sim.schedule(0)
    for t in range(slot):          # trips before the event are assumed done on time
        for (v, s), pids in list(sim.trips.items()):
            if s == t:
                for pid in pids:
                    sim.done[pid] = (t * sim.L, True)
    before = len(sim.trips)
    import time as _t
    t0 = _t.perf_counter()
    sim.disrupt({"type": event, "target": target}, slot)
    info = sim.events[-1]["reschedule"]
    trips_after = {k: v for k, v in sim.trips.items()}
    return {"event": event, "target": target, "slot": slot, "method": info["method"],
            "assignments_tried": info["assignments"], "solver_status": info.get("status"),
            "trips_before": before, "trips_after": len(trips_after),
            "parcels_rescheduled": sum(len(v) for v in trips_after.values()),
            "parcels_dropped": len(sim.failed), "time_s": round(_t.perf_counter() - t0, 3),
            "vehicles_in_use": sorted({v for v, _ in trips_after})}
