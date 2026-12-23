# CS-370 AI — Semester Project: Smart City Delivery Control Tower

**Muhammad Bin Aaqil · CMS ID 000000466455 · BESE 29 C**

A control tower that runs a four-vehicle delivery fleet for one day in the OEL city (instance `94656f99`,
38×38 grid, one-way streets, toll budget, payload drag). It brings together four AI components:

| Task | Component | File |
|---|---|---|
| 1 | Rival game: vehicle vs. interceptor in a 7×7 window, Minimax and Alpha-Beta, 6-feature evaluation, slips and replanning | `rival.py` |
| 2 | Fleet scheduling CSP, constraints (a)–(f) with (f) = toll budget; backtracking + MRV + forward checking, and min-conflicts | `csp.py` |
| 3 | Bayesian network of delay causes (6 nodes), CPTs learned from 5,000 simulated trips, exact queries with pgmpy, own rejection sampling, risk-aware costs `c·(1 + λ·P(delay))` | `risk.py` |
| 4 | Daily loop (schedule → risk-aware routes → rival → slips → disruptions → rescheduling), C0/C1/C2 comparison, LLM dispatcher with 4 tools, tkinter dashboard | `simulation.py`, `dispatcher.py`, `dashboard.py` |

The search, CSP and game-tree code is written from scratch. pgmpy is used only to hold the Bayesian network
and run exact inference. `oel_core/` is a copy of the OEL modules (grid, A*, PDT heuristic) so this repository
runs on its own. Every table, figure and console line carries the stamp
`Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py              # all four tasks, 10 days x 3 configurations (about 1-2 minutes)
python run_all.py --quick      # fewer games and 3 days, for a fast check
python dashboard.py            # the control-tower dashboard
```

Output goes to `results/`: CSV and Markdown tables (`T1_*` … `T4_*`), figures (`fig_*.png`),
`results.json`, `dispatcher_log.json` and `console_log.txt`.

`python run_all.py --screenshot` also opens the dashboard for a moment and saves
`results/fig_dashboard_screen.png`. It copies only the dashboard window's own pixels (Windows), never the
rest of the screen.

## Changing a parameter (viva)

```bash
python run_all.py --set ext.risk_lambda=1.2       # risk weight lambda
python run_all.py --set ext.fleet_size=3          # smaller fleet
python run_all.py --set ext.vehicle_capacity=5    # capacity
python run_all.py --set terrain.mud=4             # OEL city parameters work too
python run_all.py --set budget=6 --days 5         # toll budget, fewer days
```

Keys starting with `ext.` change the project extension; the rest change the OEL city (same keys as the
OEL repository). Other options: `--days N` (default 10), `--quick`, `--out DIR`, `--llm auto|claude|offline`.

## The LLM dispatcher

The dispatcher turns a plain-English request into one of four tool calls — `plan_route`, `simulate`,
`reschedule`, `query_risk` — and validates every argument before running it (unknown stops, vehicles, slots
or regions are rejected and logged as failures).

Two backends:

* **offline-rules** (default): keyword rules, no network. This is **not** an LLM; it is a baseline that makes
  the run reproducible without credentials. The logged results in `results/` come from this backend.
* **Claude** (`claude-opus-5-5`, Anthropic SDK, tool use): `pip install anthropic`, then sign in with
  `ant auth login` (or set `ANTHROPIC_API_KEY`) and run

  ```bash
  python run_all.py --llm claude
  python dashboard.py --llm claude
  ```

  With `--llm auto` (the default) Claude is used only if `ANTHROPIC_API_KEY` is set.

## What is where

| File | Contents |
|---|---|
| `core.py` | Loads the OEL city + project extension, route planner (A* + PDT), regions, road segments. |
| `rival.py` | Game state, evaluation features, Minimax, Alpha-Beta, the rival's policy, the encounter game. |
| `csp.py` | Parcels, `FleetCSP`, backtracking (MRV, FC), min-conflicts. |
| `risk.py` | Trip simulator (hidden ground truth), CPT estimation, pgmpy model, rejection sampling, risk maps. |
| `simulation.py` | One day of operations for C0/C1/C2, disruptions and rescheduling. |
| `dispatcher.py` | Tool schemas, validation, Claude and offline backends, the 10 test requests. |
| `dashboard.py` | tkinter dashboard: map and routes, schedule, risk, rival, dispatcher. |
| `run_all.py` | Reproduces every table and figure in the report. |
| `oel_core/` | OEL modules used by the project (copied from the OEL repository). |

## Report

`report/Project_Report_000000466455.pdf` (IEEE format, 8 pages), with its Word source next to it.
To rebuild it from the current `results/`: `pip install python-docx`, then `python report/make_report.py`
(the PDF step needs Microsoft Word on Windows; otherwise only the .docx is written).
