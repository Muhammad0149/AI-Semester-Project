"""Control-tower web frontend: a local server with a top-down map of the whole fleet.

    python webapp.py                  # starts http://127.0.0.1:8010 and opens it in the browser
    python webapp.py --llm claude     # dispatcher through Claude (needs your own sign-in or API key)
    python webapp.py --port 8020 --no-browser

All values come from this repo's own instance (oel_instance.py with our CMS ID, --project extension).
The browser only draws: days, schedules, risk queries, rival games and dispatcher calls run here in Python.
"""
import argparse
import csv
import json
import math
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from core import CMS_IDS, RUSH_SLOTS, STAMP_LONG, load_project, road_segments
from dispatcher import ControlTowerTools, make_backend, tool_specs
from oel_instance import make_instance
from rival import DEFAULT_WEIGHTS, GameContext, alphabeta, minimax, play_encounter
from risk import RiskModel
from simulation import reschedule_after, run_day

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
EXT_KEYS = ("fleet_size", "vehicle_capacity", "parcels_per_day", "horizon_slots", "time_window_width_slots",
            "charging_bays", "risk_lambda", "slip_scale")
LOCK = threading.Lock()
STATE = {"risk": None, "projects": {}, "llm": "offline", "backends": {}}


# ------------------------------------------------------------------ model access (cached)
def risk_model():
    with LOCK:
        if STATE["risk"] is None:
            STATE["risk"] = RiskModel(5000)
        return STATE["risk"]


def project(ov):
    """load_project with the panel's overrides; cached because building the city takes a moment."""
    key = json.dumps(ov, sort_keys=True)
    with LOCK:
        if key not in STATE["projects"]:
            STATE["projects"][key] = load_project(ov)
        return STATE["projects"][key]


def overrides(prm):
    """Panel values -> load_project overrides (ext.* keys; terrain.* for the city)."""
    ov = {}
    for k in EXT_KEYS:
        if k in prm and prm[k] not in ("", None):
            v = prm[k]
            ov["ext." + k] = float(v) if k in ("risk_lambda", "slip_scale") else int(v)
    if prm.get("disruptions") is not None:
        ov["ext.disruptions"] = [{"slot": int(e["slot"]), "type": e["type"], "target": int(e["target"])}
                                 for e in prm["disruptions"]]
    for k, v in (prm.get("terrain") or {}).items():
        ov.setdefault("terrain", {})[k] = float(v)
    return ov


def tuned_weights():
    """Weights that won the Task 1 tuning (results/T1_weight_tuning.csv), else the defaults."""
    f = ROOT / "results" / "T1_weight_tuning.csv"
    try:
        R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
        best = R.get("t1_best_weights")
        rows = list(csv.DictReader(line for line in f.read_text(encoding="utf-8").splitlines()
                                   if not line.startswith("# ")))
        row = next(r for r in rows if r["weights"] == best)
        return best, {k: float(row[k]) for k in DEFAULT_WEIGHTS}
    except Exception:
        return "default", dict(DEFAULT_WEIGHTS)


def city_json(city):
    return {"n": city.n, "grid": city.grid.tolist(), "start": list(city.start), "stops": [list(s) for s in city.stops],
            "oneway_rows": city.oneway_rows, "oneway_cols": city.oneway_cols,
            "tolls": [[r, c, f] for (r, c), f in city.tolls.items()], "budget": city.budget,
            "terrain": city.terrain_cost, "segments": [[list(c) for c in s] for s in road_segments(city)]}


def defaults():
    inst, city, ext = project({})
    return {"instance": inst, "ext": {k: ext[k] for k in ext if k != "vehicle_capabilities"} |
            {"vehicle_capabilities": ext["vehicle_capabilities"]},
            "panel": {"fleet_size": ext["fleet_size"], "vehicle_capacity": ext["vehicle_capacity"],
                      "parcels_per_day": ext["parcels_per_day"], "horizon_slots": ext["horizon_slots"],
                      "time_window_width_slots": ext["time_window_width_slots"],
                      "charging_bays": ext["charging_bays"], "risk_lambda": ext["risk_lambda"], "slip_scale": 1.0,
                      "disruptions": ext["disruptions"], "use_disruptions": True,
                      "terrain": {k: float(v) for k, v in inst["terrain_cost"].items()}},
            "city": city_json(city), "stamp": STAMP_LONG, "rush_slots": list(RUSH_SLOTS),
            "weights": tuned_weights()[0]}


# ------------------------------------------------------------------ handlers
def api_day(prm):
    ov = overrides(prm)
    inst, city, ext = project(ov)
    e = dict(ext)
    if not prm.get("use_disruptions", True):
        e["disruptions"] = []
    for ev in e["disruptions"]:
        if not 0 <= ev["slot"] < ext["horizon_slots"]:
            raise ValueError(f"disruption slot {ev['slot']} is outside the day (0 to {ext['horizon_slots'] - 1})")
        if ev["type"] == "vehicle_breakdown" and not 0 <= ev["target"] < ext["fleet_size"]:
            raise ValueError(f"breakdown target {ev['target']}: vehicles are 0 to {ext['fleet_size'] - 1}")
        if ev["type"] == "road_closure" and not 0 <= ev["target"] <= 3:
            raise ValueError("road closure target must be 0 (west), 1 (east), 2 (north) or 3 (south)")
    out, sim = run_day(int(prm.get("day", 0)), prm.get("config", "C2"), city, e, risk_model(), record=True)
    parcels = []
    for pid, p in sim.parcels.items():
        d = sim.done.get(pid)
        parcels.append({"pid": pid, "dest": list(p.dest), "cls": p.cls, "win": list(p.win),
                        "done": None if d is None else round(d[0], 1), "on_time": None if d is None else bool(d[1]),
                        "failed": pid in sim.failed and d is None})
    trips = [{"vehicle": t["vehicle"], "slot": t["slot"], "start": round(t["start"], 1), "end": round(t["end"], 1),
              "parcels": t["parcels"], "path": [list(c) for c in t["path"]],
              "rival": [list(c) for c in t["rival"]], "to_depot": t["to_depot"]} for t in sim.trips_log]
    events = [{"slot": ev["slot"], "type": ev["type"], "target": ev["target"],
               "method": (ev.get("reschedule") or {}).get("method", "-")} for ev in sim.events]
    day = sim.day
    return {"summary": out, "trips": trips, "events": events, "parcels": parcels, "slot_len": sim.L,
            "horizon": sim.H, "weather": day.weather, "vehicle_cond": day.vehicle_cond,
            "event": None if day.event is None else {"center": list(day.event["center"]),
                                                     "radius": day.event["radius"], "slots": list(day.event["slots"])},
            "schedule_log": sim.schedule_log, "capabilities": ext["vehicle_capabilities"],
            "fleet": ext["fleet_size"], "city": city_json(city), "config": prm.get("config", "C2"),
            "disruptions": e["disruptions"]}


def api_risk(prm):
    inst, city, ext = project(overrides(prm))
    rm = risk_model()
    ev = {"Weather": prm["weather"], "RushHour": "yes" if prm["rush"] else "no",
          "PublicEvent": "yes" if prm["event"] else "no"}
    if prm.get("vehicle") in ("good", "poor"):
        ev["VehicleCondition"] = prm["vehicle"]
    p_delay = rm.exact("Delay", "yes", ev)
    p_cong = rm.exact("Congestion", "high", {k: v for k, v in ev.items() if k != "VehicleCondition"})
    lam = float(prm.get("risk_lambda", ext["risk_lambda"]))
    P = rm.risk_map(city, prm["weather"], int(prm.get("slot", 0)), prm.get("day_event"))
    grid = [[None if not math.isfinite(x) else round(float(x), 3) for x in row] for row in P]
    return {"p_delay": round(float(p_delay), 4), "p_congestion": round(float(p_cong), 4),
            "multiplier": round(1 + lam * float(p_delay), 3), "lambda": lam, "map": grid}


def api_rival(prm):
    inst, city, ext = project(overrides(prm))
    name, w = tuned_weights()
    depth, r_depth = int(prm.get("depth", 4)), int(prm.get("r_depth", inst["adversary_search_depth"]))
    slip = float(prm.get("slip", inst["slip_probability"]))
    kind = prm.get("kind", inst["adversary"])
    out = play_encounter(city, w, seed=int(prm.get("seed", 0)), v_depth=depth, r_depth=r_depth, slip=slip,
                         kind=kind, record=True)
    # Minimax vs Alpha-Beta from the game's first position (same root value, fewer nodes)
    start, goal = out["start"], out["goal"]
    ctx = GameContext(city, [goal], w, start=start)
    v, r = city.cid(start), city.cid(out["trace"][0][1])
    s = (v, r, 0, city.budget or 0, 99)
    rows = []
    for d in range(1, int(prm.get("max_depth", 5)) + 1):
        ctx.nodes = 0
        vm, _ = minimax(ctx, s, d, True, s[0])
        nm = ctx.nodes
        ctx.nodes = 0
        va, _ = alphabeta(ctx, s, d, -math.inf, math.inf, True, s[0], order=True)
        rows.append({"depth": d, "minimax": nm, "alphabeta": ctx.nodes,
                     "pruned_pct": round(100 * (1 - ctx.nodes / max(1, nm)), 1),
                     "same_value": bool(vm == va or abs(vm - va) < 1e-9)})
    return {"outcome": out["outcome"], "moves": out["moves"], "slips": out["slips"], "replans": out["replans"],
            "mean_nodes": round(out["mean_nodes"], 1), "start": list(start), "goal": list(goal),
            "trace": [[list(a), list(b)] for a, b in out["trace"]], "weights": name, "kind": kind,
            "depth": depth, "r_depth": r_depth, "slip": slip, "nodes": rows}


def api_dispatch(prm):
    ov = overrides(prm)
    inst, city, ext = project(ov)
    rm = risk_model()
    tools = ControlTowerTools(city, ext, rm, run_day_fn=lambda d, c: run_day(d, c, city, ext, rm),
                              reschedule_fn=lambda e, t, s: reschedule_after(e, t, s, city, ext))
    specs = tool_specs(len(city.stops), ext["horizon_slots"], ext["fleet_size"])
    key = (STATE["llm"], json.dumps(ov, sort_keys=True))
    if key not in STATE["backends"]:
        STATE["backends"][key] = make_backend(STATE["llm"], city, ext)
    backend = STATE["backends"][key]
    log = []
    try:
        answer = backend.run(prm["text"], tools, specs, log)
    except Exception as e:
        answer = f"error: {e}"
    return {"backend": backend.name, "answer": answer, "calls": log}


ROUTES = {"/api/day": api_day, "/api/risk": api_risk, "/api/rival": api_rival, "/api/dispatch": api_dispatch}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, obj, status=200):
        def conv(o):
            if isinstance(o, (np.integer, np.floating, np.bool_)):
                return o.item()
            if isinstance(o, (set, tuple)):
                return list(o)
            return str(o)
        data = json.dumps(obj, default=conv).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/defaults":
            d = defaults()
            d["llm"] = STATE["llm"]
            self.send_json(d)
            return
        if path == "/api/results":
            f = ROOT / "results" / "results.json"
            self.send_json(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})
            return
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (WEB / rel).resolve()
        if WEB not in f.parents or not f.is_file():
            self.send_error(404)
            return
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(f))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            self.send_json(fn(json.loads(self.rfile.read(n) or b"{}")))
        except Exception as e:  # shown in the page, the server keeps running
            msg = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            self.send_json({"error": msg}, status=400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--llm", default="offline", choices=["offline", "claude"],
                    help="dispatcher backend; claude needs your own Anthropic sign-in or API key")
    a = ap.parse_args()
    STATE["llm"] = a.llm
    print("Fitting the risk network (a few seconds) ...")
    risk_model()
    project({})
    make_instance(CMS_IDS)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Control tower running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
