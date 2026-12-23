"""Glue between the OEL code and the project. Every project task calls plan() and cost() from here.

The OEL code is reused unchanged: oel_core/ holds a copy of the OEL modules (City with the twists,
DeliveryProblem, the search algorithms and the own heuristic PDT), so this repository runs on its own.  The project adds the fleet, the rival, the CSP, the Bayesian network and the dispatcher.
"""
import sys
from pathlib import Path

OEL_DIR = Path(__file__).resolve().parent / "oel_core"
if str(OEL_DIR) not in sys.path:
    sys.path.insert(0, str(OEL_DIR))

import numpy as np  # noqa: E402

from city import CMS_IDS, COURSE, MEMBERS, STAMP, STAMP_LONG, City, load_instance, seed_from  # noqa: E402,F401
from heuristics import make_pdr  # noqa: E402
from oel_instance import make_project_extension  # noqa: E402
from search import DeliveryProblem, astar  # noqa: E402

INF = float("inf")
RUSH_SLOTS = (1, 2, 7, 8)          # morning and evening peaks inside the 10-slot day
REGIONS = ("north", "south", "east", "west", "center", "depot")


def load_project(overrides=None):
    """OEL city (with its twists) + project extension.  Overrides starting with 'ext.' change the
    project settings (e.g. ext.fleet_size=3, ext.risk_lambda=1.2); the rest go to the OEL city."""
    ov = dict(overrides or {})
    ext_ov = {k[4:]: v for k, v in ov.items() if k.startswith("ext.")}
    city_ov = {k: v for k, v in ov.items() if not k.startswith("ext.")}
    inst, city = load_instance(city_ov)
    ext = make_project_extension(CMS_IDS)
    for k, v in ext_ov.items():
        ext[k] = v
    if "fleet_size" in ext_ov:  # keep the capability list consistent with a changed fleet size
        caps = ext["vehicle_capabilities"]
        ext["vehicle_capabilities"] = [caps[i % len(caps)] for i in range(int(ext["fleet_size"]))]
    return inst, city, ext


# ------------------------------------------------------------------ the two OEL entry points
def plan(start, goals, city):
    """Route from `start` through every cell in `goals` (any order), using the OEL A* with the own
    heuristic.  The budget twist is handled by the scheduler (CSP rule f), so the route search drops it.
    Returns (list of cells, cost)."""
    goals = [tuple(g) for g in goals if tuple(g) != tuple(start)]
    goals = list(dict.fromkeys(goals))
    if not goals:
        return [tuple(start)], 0.0
    p = DeliveryProblem(city, start=start, stops=goals, use_budget=False)
    r = astar(p, make_pdr(p))
    if not r.found:
        return None, INF
    return [city.rc(s[0]) for s in r.path], r.cost


def cost(a, b, city):
    """Cheapest travel cost from cell a to cell b (one-way streets respected, tolls included)."""
    d, _, _ = city.dist_from(city.cid(a))
    return d[city.cid(b)]


def toll_between(a, b, city):
    _, tl, _ = city.dist_from(city.cid(a))
    return tl[city.cid(b)]


def depot_component(city):
    """Cells the depot can reach and return from (destinations are drawn from these)."""
    d = city.cid(city.start)
    both = city.reach(d) & city.reach(d, reverse=True)
    return sorted(city.rc(i) for i in both)


def region_of(cell, city):
    r, c = cell
    n = city.n
    dr, dc = r - city.start[0], c - city.start[1]
    if abs(dr) <= 4 and abs(dc) <= 4:
        return "depot"
    third = n / 3
    if third <= r < 2 * third and third <= c < 2 * third:
        return "center"
    if abs(dc) >= abs(dr):
        return "east" if dc > 0 else "west"
    return "south" if dr > 0 else "north"


def region_cells(region, city):
    return [(r, c) for r in range(city.n) for c in range(city.n)
            if np.isfinite(city.base_map[r, c]) and region_of((r, c), city) == region]


def road_segments(city, length=6):
    """Four road segments next to the depot (index = disruption target): 0 west, 1 east, 2 north, 3 south.
    They start two cells away from the depot so the depot itself is never sealed off."""
    r0, c0 = city.start
    segs = []
    for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        seg = []
        for k in range(2, 2 + length):
            r, c = r0 + dr * k, c0 + dc * k
            if 0 <= r < city.n and 0 <= c < city.n and np.isfinite(city.base_map[r, c]):
                seg.append((r, c))
        segs.append(seg)
    return segs


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
