"""Reproduces every table and figure of the semester-project report.

    python run_all.py                    # everything (Tasks 1-4)
    python run_all.py --quick            # fewer games / days for a fast check
    python run_all.py --llm claude       # dispatcher test with Claude (needs `ant auth login` or ANTHROPIC_API_KEY)
    python run_all.py --set ext.risk_lambda=1.2 --set terrain.mud=4   # viva: change a parameter and rerun
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

import csp as C
from cli import parse_overrides
from core import STAMP, STAMP_LONG, load_project, plan
from dispatcher import ControlTowerTools, TEST_REQUESTS, evaluate, evaluate_guards, make_backend, tool_specs
from rival import DEFAULT_WEIGHTS, ENCOUNTER_AHEAD, node_count_table, play_encounter, wilson
from risk import ORDER, PARENTS, STATES, RiskModel, queries
from simulation import reschedule_after, run_day

OUT = Path("results")


class Log:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.f.write(s + "\n")
        self.f.flush()


def ci95(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()) if len(xs) else float("nan"), 0.0
    return float(xs.mean()), float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)))


def fmt(xs, d=2):
    m, h = ci95(xs)
    return f"{m:.{d}f} ± {h:.{d}f}"


def write_table(log, name, rows, title):
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        f.write(f"# {STAMP_LONG}\n")
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    md = [f"**{title}**", "", f"_{STAMP_LONG}_", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"\n== {title} ==   [{STAMP}]")
    widths = [max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols]
    log("  ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        log("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def savefig(fig, name):
    from viz import save
    save(fig, OUT / name)


# ============================================================================ Task 1
def task1(log, city, inst, R, quick):
    import matplotlib.pyplot as plt
    from viz import draw_city
    depth_rows = node_count_table(city, city.stops, DEFAULT_WEIGHTS, depths=(1, 2, 3, 4, 5, 6),
                                  n_positions=6 if quick else 12)
    for r in depth_rows:
        r["pruned_%"] = float(r["pruned_%"])
    write_table(log, "T1_nodes_per_depth", depth_rows, "T1 Nodes searched per decision: Minimax vs Alpha-Beta")
    R["t1_nodes"] = depth_rows

    candidates = {
        "A default": DEFAULT_WEIGHTS,
        "B route-greedy": {"route": 8.0, "rival_dist": 0.5, "budget": 0.5, "delivered": 3.0, "mobility": 0.2, "danger": 1.0},
        "C cautious": {"route": 3.0, "rival_dist": 3.0, "budget": 0.5, "delivered": 3.0, "mobility": 1.0, "danger": 8.0},
        "D balanced": {"route": 5.0, "rival_dist": 2.0, "budget": 0.3, "delivered": 4.0, "mobility": 1.0, "danger": 6.0},
        "E very cautious": {"route": 2.0, "rival_dist": 4.0, "budget": 0.5, "delivered": 2.0, "mobility": 2.0, "danger": 10.0},
        "F no rival features": {"route": 4.0, "rival_dist": 0.0, "budget": 0.5, "delivered": 3.0, "mobility": 0.5, "danger": 0.0},
    }
    n_tune = 20 if quick else 40
    route, _ = plan(city.start, city.stops, city)
    kw = dict(kind=inst["adversary"], r_depth=inst["adversary_search_depth"], slip=inst["slip_probability"],
              route=route)
    tune_rows = []
    best, best_score = None, -1e9
    for name, w in candidates.items():
        res = [play_encounter(city, w, seed=100 + g, **kw) for g in range(n_tune)]
        wins = sum(r["outcome"] == "win" for r in res)
        losses = sum(r["outcome"] == "loss" for r in res)
        score = wins - losses
        tune_rows.append({"weights": name, **{k: w[k] for k in DEFAULT_WEIGHTS}, "games": n_tune, "wins": wins,
                          "draws": n_tune - wins - losses, "losses": losses, "score(w-l)": score})
        if score > best_score:
            best, best_score = name, score
    write_table(log, "T1_weight_tuning", tune_rows, f"T1 Weight tuning ({n_tune} tuning games per weight set, seeds 100+)")
    R["t1_tuning"] = tune_rows
    R["t1_best_weights"] = best

    n_final = 30 if quick else 60
    final_rows = []
    setups = [(4, inst["slip_probability"])] if quick else [(2, inst["slip_probability"]), (4, inst["slip_probability"]),
                                                           (6, inst["slip_probability"]), (4, 0.0)]
    for vd, sp in setups:
        kw2 = dict(kw, slip=sp)
        res = [play_encounter(city, candidates[best], seed=5000 + g, v_depth=vd, **kw2) for g in range(n_final)]
        row = {"vehicle_depth": vd, "slip_p": sp, "games": n_final}
        for o in ("win", "draw", "loss"):
            k = sum(r["outcome"] == o for r in res)
            p, lo, hi = wilson(k, n_final)
            row[o + ("es" if o == "loss" else "s")] = k
            row[o + "_rate (95% CI)"] = f"{p:.2f} [{lo:.2f}, {hi:.2f}]"
        row["losses_within_2_moves_of_slip"] = sum(r["loss_after_slip"] for r in res)
        row["slips/game"] = fmt([r["slips"] for r in res])
        row["replans/game"] = fmt([r["replans"] for r in res])
        row["games_with_replan_%"] = round(100 * np.mean([r["replans"] > 0 for r in res]), 1)
        row["nodes/decision"] = fmt([r["mean_nodes"] for r in res], 0)
        final_rows.append(row)
    write_table(log, "T1_games", final_rows,
                f"T1 {n_final} test games per setting (weights {best}; rival {inst['adversary']} depth "
                f"{inst['adversary_search_depth']}; target {ENCOUNTER_AHEAD} moves ahead; seeds 5000+)")
    R["t1_games"] = final_rows

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    d = [r["depth"] for r in depth_rows]
    ax.semilogy(d, [r["minimax_nodes"] for r in depth_rows], "o-", label="Minimax")
    ax.semilogy(d, [r["alphabeta_nodes_unordered"] for r in depth_rows], "s-", label="Alpha-Beta")
    ax.semilogy(d, [r["alphabeta_nodes_ordered"] for r in depth_rows], "^-", label="Alpha-Beta + ordering")
    ax.set_xlabel("search depth (plies)")
    ax.set_ylabel("nodes per decision (log)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Adversarial search cost", fontsize=9)
    savefig(fig, "fig_t1_nodes.png")

    picks = {}
    for g in range(5000, 5000 + n_final):
        out = play_encounter(city, candidates[best], seed=g, record=True, **kw)
        picks.setdefault(out["outcome"], (g, out))
        if len(picks) == 3:
            break
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 4.4), squeeze=False)
    for ax, oc in zip(axes[0], [o for o in ("win", "draw", "loss") if o in picks]):
        g, out = picks[oc]
        draw_city(ax, city, title=f"seed {g}: {out['outcome']} in {out['moves']} moves, {out['slips']} slips")
        v = np.array([t[0] for t in out["trace"]])
        r = np.array([t[1] for t in out["trace"]])
        ax.plot(v[:, 1], v[:, 0], color="#d62728", lw=2.2, marker=".", label="vehicle")
        ax.plot(r[:, 1], r[:, 0], color="black", lw=1.5, ls="--", marker=".", label="rival")
        ax.scatter([out["goal"][1]], [out["goal"][0]], marker="P", s=120, c="#00a000", zorder=7, label="target")
        cy, cx = out["start"]
        ax.add_patch(plt.Rectangle((cx - 3.5, cy - 3.5), 7, 7, fill=False, ec="blue", lw=1.2))
        ax.set_xlim(cx - 7.5, cx + 7.5)
        ax.set_ylim(cy + 7.5, cy - 7.5)
        ax.legend(fontsize=6, loc="lower left")
    savefig(fig, "fig_t1_game.png")


# ============================================================================ Task 2
def task2(log, city, ext, R):
    import matplotlib.pyplot as plt
    daily = C.generate_parcels(city, ext, ext["parcels_per_day"], "day0")
    stress = C.generate_parcels(city, ext, ext["stress_test_parcels"], "stress")
    csp_d = C.FleetCSP(city, ext, daily, C.SLOT_LEN)
    write_table(log, "T2_constraints", csp_d.constraint_table(), "T2 CSP constraints")
    R["t2_constraints"] = csp_d.constraint_table()
    rows = []
    mc_hist = None
    best_sched = None
    variants = [("daily", daily, C.TOLL_FACTOR), ("stress", stress, C.TOLL_FACTOR),
                ("daily (tight toll budget)", daily, 1.0), ("stress (tight toll budget)", stress, 1.0)]
    for label, parcels, tf in variants:
        old = C.TOLL_FACTOR
        C.TOLL_FACTOR = tf
        ps = [C.Parcel(p.pid, p.dest, p.cls, p.win) for p in parcels]
        csp = C.FleetCSP(city, ext, ps, C.SLOT_LEN)
        C.TOLL_FACTOR = old
        methods = [("backtracking + MRV + FC", lambda: C.backtracking(csp, max_assign=200_000, time_limit=30)),
                   ("min-conflicts", lambda: C.min_conflicts(csp, max_steps=50_000, seed=1, time_limit=30))]
        if label == "daily":
            methods.insert(1, ("plain backtracking (no MRV, no FC)",
                               lambda: C.backtracking(csp, max_assign=200_000, time_limit=30, use_mrv=False, use_fc=False)))
        for mname, fn in methods:
            t0 = time.perf_counter()
            a, st = fn()
            dt = time.perf_counter() - t0
            viol = csp.violations(a) if a else None
            solved = a is not None and viol == 0
            rows.append({"instance": label, "parcels": csp.P, "toll_budget/vehicle": csp.toll_budget, "method": mname,
                         "assignments_tried": st["assignments"], "backtracks/steps": st.get("backtracks", st.get("steps")),
                         "time_s": round(dt, 3), "solved": solved,
                         "violated_constraints": "-" if a is None else viol})
            if mname == "min-conflicts" and label == "stress":
                mc_hist = st.get("history")
            if label == "daily" and mname.startswith("backtracking") and solved:
                best_sched = C.schedule_rows(csp, a)
    write_table(log, "T2_solvers", rows, "T2 Solvers on the daily and stress-test instances")
    R["t2_solvers"] = rows
    if best_sched:
        write_table(log, "T2_daily_schedule", best_sched, "T2 Daily schedule found by backtracking (one row per trip)")
        R["t2_schedule"] = best_sched
        M = np.zeros((ext["fleet_size"], ext["horizon_slots"]))
        for r in best_sched:
            M[r["vehicle"], r["slot"]] = r["parcels"]
        fig, ax = plt.subplots(figsize=(5.6, 2.6))
        im = ax.imshow(M, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(M):
            if v:
                ax.text(j, i, int(v), ha="center", va="center", fontsize=8)
        ax.set_xlabel("time slot")
        ax.set_ylabel("vehicle")
        ax.set_yticks(range(ext["fleet_size"]))
        ax.set_title("Daily schedule: parcels per vehicle and slot", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.subplots_adjust(bottom=0.27)   # room for the stamp under the axis label
        savefig(fig, "fig_t2_schedule.png")
    if mc_hist:
        fig, ax = plt.subplots(figsize=(4.6, 3))
        ax.plot(mc_hist)
        ax.set_xlabel("min-conflicts step")
        ax.set_ylabel("conflicted parcels")
        ax.set_title("Min-conflicts on the stress instance", fontsize=9)
        ax.grid(alpha=0.3)
        savefig(fig, "fig_t2_minconflicts.png")


# ============================================================================ Task 3
def task3(log, city, ext, risk, R):
    import matplotlib.pyplot as plt
    from viz import draw_city, draw_route
    # graph
    pos = {"Weather": (0, 2), "RushHour": (1.2, 2), "PublicEvent": (2.4, 2), "VehicleCondition": (3.1, 1),
           "Congestion": (1.2, 1), "Delay": (1.9, 0)}
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    boxes = {}
    for nme, (x, y) in pos.items():
        boxes[nme] = ax.text(x, y, nme, ha="center", va="center", fontsize=8, zorder=3,
                             bbox=dict(boxstyle="round,pad=0.4", fc="#dbe9f6" if PARENTS[nme] else "#fde7c8", ec="k"))
    fig.canvas.draw()
    for c in ORDER:
        for p in PARENTS[c]:
            rad = 0.35 if (p, c) == ("Weather", "Delay") else 0.0   # bend around Congestion
            ax.annotate("", xy=pos[c], xytext=pos[p], zorder=2,
                        arrowprops=dict(arrowstyle="-|>", lw=1.2, connectionstyle=f"arc3,rad={rad}",
                                        patchA=boxes[p].get_bbox_patch(), patchB=boxes[c].get_bbox_patch(),
                                        shrinkA=2, shrinkB=2))
    ax.set_xlim(-0.6, 4.0)
    ax.set_ylim(-0.5, 2.5)
    ax.axis("off")
    ax.set_title("Bayesian network (tables estimated from 5,000 simulated trips)", fontsize=9)
    savefig(fig, "fig_t3_bn.png")
    # CPTs
    import itertools
    cpt_md = [f"_{STAMP_LONG}_", ""]
    R["t3_cpts"] = {}
    for node in ORDER:
        par = PARENTS[node]
        combos = list(itertools.product(*[STATES[p] for p in par])) or [()]
        rows = []
        for j, combo in enumerate(combos):
            row = {p: v for p, v in zip(par, combo)}
            for i, s in enumerate(STATES[node]):
                row[f"P({node}={s})"] = round(float(risk.cpts[node][i, j]), 3)
            row["count"] = int(risk.counts[node][:, j].sum())
            rows.append(row)
        R["t3_cpts"][node] = rows
        write_table(log, f"T3_cpt_{node}", rows, f"T3 CPT {node}")
    # queries: exact vs own rejection sampling (30 independent runs per sample size)
    qrows = []
    for label, tg, v, ev in queries():
        ex = risk.exact(tg, v, ev)
        row = {"query": label, "exact (VE)": round(ex, 4)}
        for n in (1000, 100_000):
            ests, acc = [], []
            for seed in range(30):
                e, k = risk.rejection(tg, v, ev, n, seed=seed + n)
                ests.append(e)
                acc.append(k)
            m, h = ci95(ests)
            row[f"RS n={n:,}"] = f"{m:.4f} ± {h:.4f}"
            row[f"sd one run n={n:,}"] = round(float(np.std(ests, ddof=1)), 4)
            row[f"|err| n={n:,}"] = round(float(np.mean([abs(e - ex) for e in ests])), 4)
            row[f"accepted n={n:,}"] = int(np.mean(acc))
        qrows.append(row)
    write_table(log, "T3_queries", qrows, "T3 Exact inference (pgmpy) vs own rejection sampling (mean ± 95% CI over 30 runs)")
    R["t3_queries"] = qrows

    # risk-aware route example: rainy evening rush hour with a public event on the plain route
    base_path, base_cost = plan(city.start, city.stops, city)
    lam = ext["risk_lambda"]
    found = None
    for weather in ("rain", "storm"):
        for k in range(3, len(base_path) - 3, 2):     # put the public event on the plain route
            mid = base_path[k]
            event = {"center": mid, "radius": 5, "slots": (6, 8)}
            P = risk.risk_map(city, weather, 7, event)
            rcity = city.with_base_map(risk.risk_aware_map(city, P, lam), name="risk-aware")
            risk_path, risk_cost = plan(city.start, city.stops, rcity)
            if risk_path != base_path:
                found = (weather, mid, P, rcity, risk_path)
                break
        if found:
            break
    if found is None:
        weather, mid = "rain", base_path[len(base_path) // 2]
        P = risk.risk_map(city, weather, 7, {"center": mid, "radius": 5, "slots": (6, 8)})
        rcity = city.with_base_map(risk.risk_aware_map(city, P, lam), name="risk-aware")
        risk_path, _ = plan(city.start, city.stops, rcity)
    else:
        weather, mid, P, rcity, risk_path = found

    def evaluate(path):
        plain = sum(city.base_map[c] for c in path[1:])
        exp_delay = sum(P[c] for c in path[1:])
        rc = sum(rcity.base_map[c] for c in path[1:])
        return plain, exp_delay, rc
    b = evaluate(base_path)
    r = evaluate(risk_path)
    changed = base_path != risk_path
    ex_rows = [{"route": "plain costs (C1)", "moves": len(base_path) - 1, "terrain_cost": round(b[0], 1),
                "risk_aware_cost": round(b[2], 1), "expected_delayed_cells": round(b[1], 2)},
               {"route": "risk-aware costs (C2)", "moves": len(risk_path) - 1, "terrain_cost": round(r[0], 1),
                "risk_aware_cost": round(r[2], 1), "expected_delayed_cells": round(r[1], 2)}]
    write_table(log, "T3_route_change", ex_rows,
                f"T3 Route with and without risk ({weather}, slot 7 rush hour, event at {mid}, lambda={lam}); changed={changed}")
    R["t3_route_change"] = {"rows": ex_rows, "changed": changed, "weather": weather,
                            "event": {"center": list(mid), "radius": 5, "slots": [6, 8]}}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    draw_city(axes[0], city, title="Plain costs vs risk-aware costs")
    draw_route(axes[0], base_path, "#1f77b4", f"plain ({b[0]:.0f})", offset=-0.12)
    draw_route(axes[0], risk_path, "#d62728", f"risk-aware ({r[0]:.0f})", offset=0.12)
    axes[0].legend(fontsize=7, loc="lower left")
    draw_city(axes[1], city, show_oneway=False, risk=P, title=f"P(delay): {weather}, slot 7 (rush), public event")
    draw_route(axes[1], base_path, "#1f77b4", "plain", offset=-0.12)
    draw_route(axes[1], risk_path, "#00a000", "risk-aware", offset=0.12)
    axes[1].add_patch(plt.Circle((mid[1], mid[0]), 5, fill=False, ec="purple", ls=":", lw=1.5))
    savefig(fig, "fig_t3_route_change.png")


# ============================================================================ Task 4
def task4(log, city, ext, risk, R, n_days, llm):
    import matplotlib.pyplot as plt
    res = {c: [] for c in ("C0", "C1", "C2")}
    day_rows = []
    for d in range(n_days):
        for cfg in res:
            out = run_day(d, cfg, city, ext, risk)
            res[cfg].append(out)
            day_rows.append(out)
        log(f"  day {d}: " + "  ".join(f"{c} on-time {res[c][-1]['on_time_rate']:.2f} cost {res[c][-1]['route_cost']:.0f} "
                                       f"int {res[c][-1]['interceptions']}" for c in res) + f"   [{STAMP}]")
    write_table(log, "T4_days", day_rows, f"T4 Per-day results ({n_days} days x 3 configurations)")
    rows = []
    for cfg, outs in res.items():
        rows.append({"config": cfg, "days": len(outs),
                     "on_time_rate": fmt([o["on_time_rate"] for o in outs], 3),
                     "total_route_cost": fmt([o["route_cost"] for o in outs], 0),
                     "rival_interceptions": fmt([o["interceptions"] for o in outs], 2),
                     "replans": fmt([o["replans"] for o in outs], 0),
                     "delivered": fmt([o["delivered"] for o in outs], 1)})
    write_table(log, "T4_configs", rows, f"T4 C0 vs C1 vs C2 over {n_days} days (mean ± 95% CI)")
    R["t4_configs"] = rows
    paired = []
    for a, b in (("C1", "C0"), ("C2", "C1"), ("C2", "C0")):
        for key in ("on_time_rate", "route_cost", "interceptions"):
            diff = [x[key] - y[key] for x, y in zip(res[a], res[b])]
            m, h = ci95(diff)
            p = stats.ttest_rel([x[key] for x in res[a]], [y[key] for y in res[b]]).pvalue if n_days > 1 else float("nan")
            paired.append({"comparison": f"{a} - {b}", "metric": key, "mean_diff": round(m, 3),
                           "95% CI": f"[{m - h:.3f}, {m + h:.3f}]", "paired t p-value": round(float(p), 4)})
    write_table(log, "T4_paired", paired, "T4 Paired differences between configurations (same days)")
    R["t4_paired"] = paired
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (key, lab) in zip(axes, (("on_time_rate", "on-time rate"), ("route_cost", "total route cost"),
                                     ("interceptions", "rival interceptions"))):
        ms = [ci95([o[key] for o in res[c]]) for c in res]
        ax.bar(list(res), [m for m, _ in ms], yerr=[h for _, h in ms], capsize=4,
               color=["#9e9e9e", "#1f77b4", "#d62728"])
        ax.set_title(lab, fontsize=9)
    fig.suptitle(f"Configurations over {n_days} simulated days (mean, 95% CI)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    savefig(fig, "fig_t4_configs.png")

    # one disruption day in detail
    out, sim = run_day(0, "C2", city, ext, risk, record=True)
    ev_rows = [{"slot": e["slot"], "event": e["type"], "target": e["target"],
                "rescheduled_with": e["reschedule"]["method"], "assignments": e["reschedule"]["assignments"],
                "status": e["reschedule"].get("status")}
               for e in sim.events]
    write_table(log, "T4_disruptions_day0", ev_rows, "T4 Disruptions on day 0 (C2) and the rescheduling they caused")
    R["t4_disruptions"] = ev_rows
    e2 = dict(ext)
    e2["disruptions"] = []
    normal = run_day(0, "C2", city, e2, risk)
    R["t4_normal_vs_disrupted_day0"] = {"normal": normal, "disrupted": out}

    # dispatcher
    tools = ControlTowerTools(city, ext, risk, run_day_fn=lambda d, c: run_day(d, c, city, ext, risk),
                              reschedule_fn=lambda e, t, s: reschedule_after(e, t, s, city, ext))
    specs = tool_specs(len(city.stops), ext["horizon_slots"], ext["fleet_size"])
    backend = make_backend(llm, city, ext)
    drows, dlogs = evaluate(backend, tools, specs)
    for r in drows:
        r["backend"] = backend.name
    write_table(log, "T4_dispatcher", drows, f"T4 Dispatcher test, 10 requests (backend: {backend.name})")
    (OUT / "dispatcher_log.json").write_text(json.dumps({"stamp": STAMP_LONG, "backend": backend.name,
                                                          "log": dlogs}, indent=2, default=str), encoding="utf-8")
    R["t4_dispatcher"] = {"backend": backend.name, "rows": drows}
    grows, glogs = evaluate_guards(backend, tools, specs)
    write_table(log, "T4_guardrails", grows, f"T4 Dispatcher guardrail tests (backend: {backend.name})")
    (OUT / "guardrail_log.json").write_text(json.dumps({"stamp": STAMP_LONG, "backend": backend.name,
                                                         "log": glogs}, indent=2, default=str), encoding="utf-8")
    R["t4_guardrails"] = {"backend": backend.name, "rows": grows,
                          "passed": sum(r["passed"] for r in grows), "total": len(grows)}

    # dashboard image (same drawing code as the interactive dashboard)
    from dashboard import render_static
    lines = []
    for lg in dlogs[:4]:
        for c in lg["calls"]:
            lines.append(f"> {lg['request']}\n  {c['tool']}({json.dumps(c['args'])}) -> "
                         f"{json.dumps(c.get('result', c['issues']))[:120]}")
    render_static(OUT / "fig_dashboard.png", city, ext, risk, sim, out, 7, lines)


def main():
    global OUT
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--llm", default="auto", choices=["auto", "claude", "offline"])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default="results")
    ap.add_argument("--screenshot", action="store_true", help="also open the dashboard and save a screenshot")
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(exist_ok=True)
    log = Log(OUT / "console_log.txt")
    t0 = time.time()
    log("=" * 80)
    log(f"CS-370 Semester Project - Smart City Delivery Control Tower   |   {STAMP_LONG}")
    log("=" * 80)
    ov = parse_overrides(a.set)
    inst, city, ext = load_project(ov)
    log("Instance:", json.dumps(inst))
    log("Project extension:", json.dumps(ext))
    R = {"stamp": STAMP_LONG, "instance": inst, "extension": ext, "overrides": {k: str(v) for k, v in ov.items()},
         "slot_len": C.SLOT_LEN, "dock_per_slot": ext["charging_bays"] * C.DOCK_TURNS}
    risk = RiskModel(5000)
    task1(log, city, inst, R, a.quick)
    task2(log, city, ext, R)
    task3(log, city, ext, risk, R)
    task4(log, city, ext, risk, R, 3 if a.quick else a.days, a.llm)
    R["total_runtime_s"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=str), encoding="utf-8")
    if a.screenshot:
        try:
            subprocess.run([sys.executable, "dashboard.py", "--screenshot", str(OUT / "fig_dashboard_screen.png"),
                            "--llm", a.llm], timeout=300, check=False)
        except Exception as e:  # headless machines
            log("dashboard screenshot skipped:", e)
    log(f"\nDone in {R['total_runtime_s']} s. Tables and figures are in {OUT}/   [{STAMP}]")


if __name__ == "__main__":
    sys.exit(main())
