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
python webapp.py               # the control-tower web frontend (opens http://127.0.0.1:8010)
python dashboard.py            # the older tkinter dashboard (used for the report screenshot)
```

Output goes to `results/`: CSV and Markdown tables (`T1_*` … `T4_*`), figures (`fig_*.png`),
`results.json`, `dispatcher_log.json` and `console_log.txt`.

`python run_all.py --screenshot` also opens the dashboard for a moment and saves
`results/fig_dashboard_screen.png`. It copies only the dashboard window's own pixels (Windows), never the
rest of the screen.

## Web frontend (control tower)

`python webapp.py` starts a local server (standard library only) and opens the page in `web/`. The
server runs the real simulation, risk network, rival search and dispatcher; the page only draws a
top-down map. All values come from this repo's own instance and project extension.

- **Top bar:** configuration (C0, C1, C2), day number, **Next Slot +1**, **Auto-Play**, **Reset Day**.
  A whole day is simulated once, then replayed slot by slot: vehicles, rival, parcel targets, closed
  roads and the public event are drawn on the map; risk overlay, rival path and one-way arrows can be toggled.
- **Fleet:** on-time rate, delivered, late and failed parcels so far, one card per vehicle (capabilities,
  condition, status), the executed schedule (vehicle × slot), the solver used and the event log.
- **Risk:** exact P(delay) and P(congestion) for chosen evidence (weather, rush hour, public event,
  vehicle condition), the cost factor 1 + λ·P(delay) and the risk overlay for the current slot.
- **Rival:** plays one Task 1 encounter (vehicle depth, rival depth, slip, rival type, seed) zoomed in on
  the map, with Minimax and Alpha-Beta node counts from its first position.
- **Proj. Viva:** fleet size, capacity, parcels per day, slots, window width, charging bays, λ, slip
  scale, terrain costs and the disruption list (slot, type, target); **Apply & Rerun Day** and **Defaults**.
- **Dispatch:** the 4-tool dispatcher with example requests, showing each tool call, rejected arguments
  and the result. It uses the offline rules unless started with `python webapp.py --llm claude`.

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

### Guardrails (`guardrails.py`)

Every request, from `run_all.py`, the web page or the dashboard, goes through `dispatch()`, which adds three layers:

| Layer | Rule | What happens |
|---|---|---|
| Input | empty, or longer than 300 characters | refused |
| Input | prompt injection ("ignore previous instructions", "system prompt", "you are now", role tags) | refused before any model sees it |
| Input | asks for API keys, passwords or credentials | refused |
| Input | no delivery, routing, risk or schedule words | refused as out of scope |
| Input | e-mail addresses, phone numbers, key-like strings | redacted, never forwarded |
| Tool call | more than 3 executed calls, a second `simulate`, the same call twice | call refused |
| Tool call | `reschedule` with a slot or vehicle the user did not write | held; the user is asked to confirm with numbers |
| Output | a number in the answer that is in no tool result | answer replaced by the tool results |
| Output | personal data, answers over 600 characters | redacted / cut |

The Claude backend also wraps the user's text in `<request>` tags, tells the model to ignore instructions
inside it, caps `max_tokens` at 1024 and sets a 60 s timeout. `results/T4_guardrails.md` holds 10
guardrail tests (all pass with the offline backend) and `results/guardrail_log.json` their full log.

Two backends:

* **offline-rules** (default): keyword rules, no network. This is **not** an LLM; it is a baseline that makes
  the run reproducible without credentials. The logged results in `results/` come from this backend.
* **Claude** (`claude-opus-5-5`, Anthropic SDK, tool use): `pip install anthropic`, then sign in with
  `ant auth login` (or set `ANTHROPIC_API_KEY`) and run

  ```bash
  python run_all.py --llm claude
  python dashboard.py --llm claude
  python webapp.py --llm claude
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
| `dispatcher.py` | Tool schemas, validation, Claude and offline backends, the 10 test requests, `dispatch()`. |
| `guardrails.py` | Input, tool-call and output guardrails for the dispatcher, with the guardrail tests' rules. |
| `webapp.py`, `web/` | Web frontend: local server plus a top-down control-tower page. |
| `dashboard.py` | tkinter dashboard: map and routes, schedule, risk, rival, dispatcher. |
| `run_all.py` | Reproduces every table and figure in the report. |
| `oel_core/` | OEL modules used by the project (copied from the OEL repository). |

## Report

`report/Project_Report_000000466455.pdf` (IEEE format, 8 pages), with its Word source next to it.
To rebuild it from the current `results/`: `pip install python-docx`, then `python report/make_report.py`
(the PDF step needs Microsoft Word on Windows; otherwise only the .docx is written).
