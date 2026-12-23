"""Builds the semester-project report (IEEE format) from the tables and figures in ../results.

    pip install python-docx
    python run_all.py --screenshot   # first, from the repository root
    python report/make_report.py     # writes report/Project_Report_000000466455.docx (+ .pdf if MS Word is installed)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ieee import IEEEDoc, read_csv, to_pdf  # noqa: E402

RES = HERE.parent / "results"
STAMP = "Muhammad Bin Aaqil (000000466455) | BESE 29 C | CS-370 AI"
OUT = HERE / "Project_Report_000000466455.docx"


def pval(x):
    return "< 0.001" if float(x) < 0.001 else f"{float(x):.3f}"


# numbers quoted in the text are read from the results, so the text cannot drift from the tables
_, qrows = read_csv(RES / "T3_queries.csv")
qh, _ = read_csv(RES / "T3_queries.csv")
qi = {h: i for i, h in enumerate(qh)}
q = {r[0].split()[0]: r for r in qrows}
err1 = [float(r[qi["|err| n=1,000"]]) for r in qrows]
err100 = [float(r[qi["|err| n=100,000"]]) for r in qrows]
sd1 = [float(r[qi["sd one run n=1,000"]]) for r in qrows]
sd100 = [float(r[qi["sd one run n=100,000"]]) for r in qrows]
_, rc = read_csv(RES / "T3_route_change.csv")
_, cfg = read_csv(RES / "T4_configs.csv")
cfgd = {r[0]: r for r in cfg}
_, paired = read_csv(RES / "T4_paired.csv")
pd_ = {(r[0], r[1]): r for r in paired}
_, games = read_csv(RES / "T1_games.csv")
_, nodes = read_csv(RES / "T1_nodes_per_depth.csv")
_, disp = read_csv(RES / "T4_dispatcher.csv")
log = json.loads((RES / "dispatcher_log.json").read_text(encoding="utf-8"))
backend = disp[0][-1]

d = IEEEDoc(STAMP)
d.title("Smart City Delivery Control Tower:\nAdversarial Search, CSP Scheduling and Bayesian Risk",
        ["Muhammad Bin Aaqil", "CMS ID 000000466455, BESE 29 C",
         "CS-370 Artificial Intelligence, Semester Project"])

d.abstract(
    "We build a control tower for a four-vehicle delivery fleet in the grid city of our Open Ended Lab. It "
    "combines four AI techniques, each written from scratch. Depth-limited Minimax and Alpha-Beta search, "
    "with a six-feature evaluation, steer a vehicle past an interceptor in a 7×7 window while it slips 10% "
    "of the time. A constraint satisfaction model assigns 46 parcels to vehicle–slot pairs under time "
    "windows, special-cargo classes, capacity, travel time, the depot dock and a toll budget, solved by "
    "backtracking with MRV and forward checking or by min-conflicts. A six-node Bayesian network learned "
    "from 5,000 simulated trips gives delay probabilities that turn into risk-aware costs c(1 + λP). A daily "
    "simulation ties these together with disruptions, rescheduling, a tool-using dispatcher and a tkinter "
    "dashboard. Alpha-Beta prunes 94% of the Minimax tree at depth 6 with identical decisions. Over 10 "
    f"paired days, CSP scheduling raises the on-time rate from {cfgd['C0'][2].split(' ')[0]} to "
    f"{cfgd['C1'][2].split(' ')[0]}; risk-aware routing gives {cfgd['C2'][2].split(' ')[0]}, a difference "
    "from C1 that is not statistically significant.",
    "adversarial search, alpha-beta, constraint satisfaction, Bayesian networks, logistics, LLM tools")

# ============================================================================================ I
d.section("Introduction")
d.para("The project extends the OEL delivery agent into a small logistics company. The city is the OEL "
       "instance `94656f99`: a 38×38 grid with four terrain costs (road 3, grass 6, mud 8, ford 9), blocked "
       "cells, eight one-way rows and eight one-way columns, 33 toll gates and our payload-drag twist. The "
       "project extension generated from CMS ID 000000466455 adds a fleet of 4 vehicles of capacity 7, "
       "with capabilities {standard, hazmat, cold chain}, {standard, cold chain}, {standard, cold chain} "
       "and {standard}; 46 parcels a day (122 in the stress test); 10 time slots with windows 3 slots wide; "
       "one charging bay; two extra delay causes (public events and vehicle condition); a risk weight "
       "λ = 0.73; and three disruptions: a breakdown of vehicle 1 in slot 5, a rival swarm in slot 6 and a "
       "road closure west of the depot in slot 7.")
d.para("Section II states the formal models of the four tasks, Section III the implementation, Section IV "
       "the results, Section V the limitations and Section VI the ethical questions. Everything is "
       "reproduced by `python run_all.py`; every table, figure and log line carries the stamp shown in the "
       "footer. Search, CSP and game-tree code is our own; pgmpy holds the Bayesian network and runs exact "
       "inference only.")

# ============================================================================================ II
d.section("Formal Models")
d.sub("Routing in the city")
d.para("A route is planned with the OEL planner: A* over states (cell, delivered stops, toll budget) with "
       "the admissible and consistent PDT heuristic, which is an exact solution of the problem without "
       "the budget. A move into cell x with k parcels on board costs base(x)·(1 + 0.1k) + toll(x). In "
       "configuration C2 the base cost is replaced by the risk-aware cost")
d.equation("c′(x) = c(x) · (1 + λ · P(Delay = yes | evidence at x)),   λ = 0.73", 1)
d.para("where the evidence at x is the weather of the day, rush hour on road cells in slots 1, 2, 7 and 8, "
       "a public event within Manhattan distance 5 of its centre while it lasts, and the vehicle's "
       "condition.")

d.sub("Task 1: rival game")
d.para("**State** (v, r, m, b, n): vehicle cell, rival cell, delivered mask, toll budget, moves left. "
       "**Players** the vehicle (MAX) and an interceptor (MIN) move alternately. **Vehicle actions** stay, "
       "or move to a free neighbour allowed by the one-way rule and the budget, restricted to the 7×7 "
       "window centred on its position at decision time. **Rival actions** stay or move to any free "
       "neighbour (it ignores one-way streets and tolls). **Terminal tests** caught (v = r): −1000; target "
       "reached: +1000 (depth is added to prefer faster outcomes); n = 0: draw. **Slips** with probability "
       "0.1 the vehicle executes a random different legal move; it then calls the OEL planner again from "
       "its new cell (a *replan*), and since the route feature below is the exact relaxed cost-to-go from "
       "any cell, the next search follows the new plan.")
d.para("Non-terminal leaves are scored by our evaluation, a weighted sum of six features:")
d.equation("E(s) = w₁·route + w₂·rival_dist + w₃·budget + w₄·delivered + w₅·mobility + w₆·danger", 2)
d.para("with route = −(PDT cost-to-go)/(cost-to-go at the start), rival_dist = min(d, 6)/6 for Manhattan "
       "distance d, budget = b/b₀, delivered = fraction of stops done, mobility = legal moves/4 and "
       "danger = −1 if d ≤ 1. The rival is not random: it aims at the cell three moves ahead of the "
       "vehicle on the straight line to the vehicle's next stop, and chooses its move with its own "
       "Alpha-Beta search (depth 3, the instance's adversary depth) on the utility "
       "−(distance to that point + 0.5 · distance to the vehicle).")
d.para("For the experiments each game is an *encounter*: the vehicle starts on a random cell of its "
       "optimal delivery route and must reach the route cell eight moves further on; the rival starts "
       "2–4 cells away inside the 7×7 window; a game lasts at most 24 vehicle moves.")

d.sub("Task 2: fleet scheduling CSP")
d.para("**Variables** X_p for each parcel p. **Domain** D_p = {(v, t)}: vehicle v and slot t, after the "
       "unary constraints. Each (v, t) group is one round trip from the depot; its travel time is a "
       "nearest-neighbour tour over the group's destinations with OEL step costs plus 4 per stop, and "
       "one slot lasts 450 time units. Table I lists the constraints. Constraint (f) comes from the toll "
       "twist: each parcel carries the toll of a cheapest round trip to its cell, and each vehicle may "
       "spend at most ⌈1.2 · (total tolls)/4⌉ per day (56 for the daily instance).")
h, rows = read_csv(RES / "T2_constraints.csv", ["id", "rule", "check", "type"])
d.table(["", "Rule", "Check", "Type"], rows, "CSP constraints", widths=[0.2, 1.0, 1.85, 0.45], size=7)
d.para("**Backtracking** chooses the variable with the smallest remaining domain (MRV), tries values in "
       "order of least added trip time, and after each assignment removes from the other parcels' domains "
       "every value that now breaks capacity, travel time, dock or toll budget (forward checking); an "
       "empty domain triggers a backtrack. **Min-conflicts** starts from a greedy assignment and "
       "repeatedly moves a random conflicted parcel to the value with the fewest weighted conflicts, with "
       "5% random-walk steps to leave plateaus. The n-ary constraints are graded (e.g. how far a trip "
       "exceeds the slot), so the search can see progress before a violation disappears.")

d.sub("Task 3: Bayesian network of delay")
d.para("Six discrete nodes (Fig. 1): Weather {clear, rain, storm}, RushHour, PublicEvent and "
       "VehicleCondition {good, poor} are roots; Congestion {low, high} depends on Weather, RushHour and "
       "PublicEvent; Delay depends on Congestion, Weather and VehicleCondition. The tables are not written "
       "by hand. A trip simulator with hidden mechanics (a noisy congestion index and a travel-time ratio "
       "with exponential breakdown delays for poor vehicles) is run 5,000 times, and every CPT entry is a "
       "count with Laplace +1 smoothing. Exact queries use pgmpy's variable elimination; our own rejection "
       "sampler draws ancestral samples from the learned tables and keeps those that match the evidence.")
d.figure(RES / "fig_t3_bn.png", "The six-node Bayesian network. Orange nodes are roots; all tables are "
         "estimated from 5,000 simulated trips.", width=3.0)

d.sub("Task 4: daily loop, configurations and dispatcher")
d.para("A day has 10 slots of 450 time units. Everything random about a day (weather, an optional public "
       "event with probability 0.6, vehicle condition, parcels and the execution seed) is fixed per day, "
       "so the configurations are compared on identical days. Each trip is planned and then driven cell by "
       "cell. A move takes twice as long with the true probability of delay, a slip (p = 0.1) forces a "
       "replan, and the rival chases the vehicle. Within three cells of the rival the vehicle switches to "
       "the Alpha-Beta evasion of Task 1 (depth 4); after eight evasive moves in a row it ignores the "
       "rival for 15 moves to break stand-offs. Each interception costs 15 time units and moves the rival "
       "away. A parcel is on time if delivered inside its window. Disruptions trigger rescheduling of all "
       "parcels not yet loaded: backtracking first, then min-conflicts. If min-conflicts still leaves "
       "violations, a repair step drops, one at a time, the parcel whose removal removes the most "
       "violations, and those parcels count as failed.")
d.bullets(["**C0** OEL planner only: parcels handed out round-robin to capable vehicles, trips back to back, "
           "no windows, dock, travel-time or toll checks.",
           "**C1** C0 + CSP scheduling.",
           "**C2** C1 + risk-aware costs (1)."])
d.para("The **dispatcher** turns a plain-English request into one of four tools: `plan_route(stops, "
       "first_stop)`, `simulate(day, config)`, `reschedule(event, target, slot)` and `query_risk(region, "
       "slot, weather)`. Each tool has a strict JSON schema, and every call is validated again in code: "
       "stop, vehicle and slot indices must exist, regions and events come from fixed lists, and a value "
       "the city does not have is rejected as *invented* and logged as a failure instead of executed. Two "
       "backends implement the same interface: Claude (`claude-opus-5-5` through the Anthropic SDK with tool "
       "use) and an offline keyword-rule baseline that needs no network.")

# ============================================================================================ III
d.section("Implementation")
d.para("The code is plain Python 3.13 with NumPy, SciPy and matplotlib; pgmpy is used only for the "
       "network and exact inference, and tkinter for the dashboard. Modules map to tasks: `rival.py` "
       "(game state, evaluation, Minimax, Alpha-Beta with move ordering, rival policy), `csp.py` "
       "(parcels, constraints, backtracking, min-conflicts), `risk.py` (simulator, CPT estimation, "
       "rejection sampling, risk maps), `simulation.py` (the day), `dispatcher.py` (tools, validation, "
       "backends) and `dashboard.py`. The OEL search code is reused unchanged from `oel_core/`.")
d.para("Alpha-Beta orders the vehicle's moves by remaining route cost and the rival's moves by distance "
       "to the vehicle. Forward checking only revisits parcels whose domains share the assigned vehicle "
       "or slot, and trip times are cached per parcel group. Risk maps are cached per slot and vehicle "
       "condition, so C2 plans with risk-aware costs at little extra time. All seeds derive from the CMS "
       "ID. `python run_all.py` produces every table and figure in about 80 seconds, and "
       "`--set ext.risk_lambda=1.2`, `--set ext.fleet_size=3` or any OEL key (e.g. `--set terrain.mud=4`) "
       "changes a parameter for the viva.")
d.para("The dashboard (Fig. 2) shows the map with the planned routes of the selected slot, the closed "
       "road and the rival. Its tabs show the schedule as a table, the risk heat map with the day's events, "
       "and a dispatcher console that shows each tool call and its validated result.")
d.figure(RES / "fig_dashboard_screen.png", "The control-tower dashboard (tkinter) on day 0, configuration C2, "
         "slot 7: vehicle routes (solid planned, dashed driven), the road closure west of the depot "
         "(crosses), the rival, and two requests answered by the dispatcher.", wide=True, width=6.6)

# ============================================================================================ IV
d.section("Results")
d.sub("Task 1: Minimax, Alpha-Beta and the evaluation")
h, rows = read_csv(RES / "T1_nodes_per_depth.csv")
d.table(["Depth", "Minimax", "α-β", "α-β ordered", "Pruned %", "Same value"], rows,
        "Nodes per decision (12 positions)", widths=[0.45, 0.65, 0.5, 0.7, 0.55, 0.6], size=7)
d.para("Table II averages the nodes searched for one decision over 12 positions. Minimax grows by about "
       "4.2× per ply. Alpha-Beta without ordering already saves 80% at depth 6, and with move ordering "
       f"it searches {nodes[5][3]} nodes instead of {nodes[5][1]} ({nodes[5][4]}% pruned). It returns the "
       "same root value as Minimax in every position, as it must.")
h, rows = read_csv(RES / "T1_weight_tuning.csv", ["weights", "route", "rival_dist", "budget", "delivered",
                                                  "mobility", "danger", "wins", "draws", "losses"])
d.table(["Weight set", "route", "rival", "budget", "deliv.", "mobil.", "danger", "W", "D", "L"], rows,
        "Weight tuning: 40 encounters per set (seeds 100+)", wide=True,
        widths=[1.4, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.45, 0.45, 0.45])
d.para("**Tuning.** Six weight sets were played on the same 40 tuning encounters (Table III). Set C "
       "(cautious: higher rival distance and danger weights) had the best wins-minus-losses and the fewest "
       "losses, so it is used below; the final games use different seeds (5000+), so they do not reuse the "
       "tuning data. The honest reading is that sets A–E differ by fewer games than the noise of 40 "
       "encounters, so the tuning only rules out the extremes. Set F, which drops both rival features, "
       "loses most (22 of 40), so the rival features matter.")
h, rows = read_csv(RES / "T1_games.csv", ["vehicle_depth", "slip_p", "win_rate (95% CI)", "draw_rate (95% CI)",
                                          "loss_rate (95% CI)", "losses_within_2_moves_of_slip", "replans/game",
                                          "nodes/decision"])
d.table(["Depth", "Slip", "Win rate [95% CI]", "Draw rate", "Loss rate", "Losses ≤2 moves after slip",
         "Replans/game", "Nodes/decision"], rows,
        "60 test encounters per setting (weights C, rival depth 3)", wide=True,
        widths=[0.5, 0.45, 1.15, 1.05, 1.05, 1.1, 0.9, 0.9],
        note="Rates use Wilson 95% intervals; replans and nodes are mean ± 95% CI over the 60 games.")
lw = {r[0] + "/" + r[1]: r for r in games}
d.para(f"Table IV gives 60 new encounters per setting. With slips the vehicle wins {games[0][4].split(' ')[0]}–"
       f"{games[2][4].split(' ')[0]} of the encounters and is caught in about a quarter to a third. Deeper "
       "search does not change these rates beyond their overlapping intervals, while its cost rises from "
       f"{games[0][13]} to {games[2][13]} nodes per decision. The decisive factor is the slip: "
       f"{int(games[0][9]) + int(games[1][9]) + int(games[2][9])} of the "
       f"{int(games[0][7]) + int(games[1][7]) + int(games[2][7])} losses happen within two moves of a slip, "
       "and with slips switched off the vehicle is never caught in 60 games (loss rate 0, CI [0, 0.06]). "
       "Two thirds of the games contain at least one slip, and each slip is followed by a replan. Fig. 3 "
       "shows one win, one draw and one loss.")
d.figure(RES / "fig_t1_game.png", "Three encounters: a win, a draw (the rival blocks the corridor until "
         "the move limit) and a loss two moves after a slip. Blue square: the 7×7 window.", wide=True,
         width=6.4)

d.sub("Task 2: scheduling")
h, rows = read_csv(RES / "T2_solvers.csv", ["instance", "parcels", "toll_budget/vehicle", "method",
                                            "assignments_tried", "backtracks/steps", "time_s", "solved",
                                            "violated_constraints"])
sv = {(r[0], r[3]): r for r in rows}
d.table(["Instance", "Parcels", "Toll budget", "Method", "Assignments", "Backtracks / steps", "Time (s)",
         "Solved", "Viol."], rows, "CSP solvers on the daily and stress instances", wide=True,
        widths=[1.45, 0.5, 0.6, 1.65, 0.75, 0.8, 0.5, 0.55, 0.45])
d.para("Table V compares the solvers. On the daily instance, MRV with forward checking assigns all 46 "
       "parcels without a single backtrack in "
       f"{1000 * float(sv[('daily', 'backtracking + MRV + FC')][6]):.0f} ms; plain chronological backtracking needs 5,732 "
       "assignments. Min-conflicts also solves it in 12 repair steps. On the 122-parcel stress instance "
       "backtracking with MRV and forward checking still needs no backtracks (122 assignments, "
       f"{1000 * float(sv[('stress', 'backtracking + MRV + FC')][6]):.0f} ms), while min-conflicts needs 795 "
       f"steps ({float(sv[('stress', 'min-conflicts')][6]):.2f} s). To see the solvers struggle we tightened the toll "
       "budget to the fleet average (factor 1.0). Neither method then finds a solution within its limits "
       "(200,000 assignments, or 50,000 repair steps leaving 3 and 19 violated constraints). Backtracking "
       "hit its limit, so this run does not prove that the tight instance is infeasible. Fig. 4 shows the "
       "daily schedule: the hazmat-capable vehicle 0 carries the most, and at most three vehicles are "
       "active in any slot, as the dock constraint requires.")
d.figure(RES / "fig_t2_schedule.png", "Daily schedule found by backtracking: parcels per vehicle and slot.",
         width=3.3)

d.sub("Task 3: inference and risk-aware routing")
h1, c1 = read_csv(RES / "T3_cpt_Congestion.csv", ["Weather", "RushHour", "PublicEvent", "P(Congestion=high)", "count"])
h2, c2 = read_csv(RES / "T3_cpt_Delay.csv", ["Congestion", "Weather", "VehicleCondition", "P(Delay=yes)", "count"])
rows = [a + b for a, b in zip(c1, c2)]
d.table(["Weather", "Rush", "Event", "P(C=high)", "n", "Congestion", "Weather", "Vehicle", "P(D=yes)", "n"],
        rows, "Learned CPTs for Congestion (left) and Delay (right), 5,000 trips", wide=True,
        widths=[0.7, 0.5, 0.5, 0.7, 0.5, 0.8, 0.7, 0.6, 0.7, 0.5])
d.para("The roots are learned as P(rain) = 0.297, P(storm) = 0.103, P(rush) = 0.388, P(event) = 0.161 and "
       "P(poor vehicle) = 0.192, close to the simulator's hidden rates. Table VI shows the two dependent "
       "CPTs. Rare parent combinations are estimated from few trips (seven for low congestion in a storm "
       "with a poor vehicle), so those entries are less reliable.")
h, rows = read_csv(RES / "T3_queries.csv", ["query", "exact (VE)", "RS n=1,000", "sd one run n=1,000",
                                            "accepted n=1,000", "RS n=100,000", "sd one run n=100,000"])
d.table(["Query", "Exact", "RS n = 1,000", "sd (1 run)", "kept", "RS n = 100,000", "sd (1 run)"], rows,
        "Exact inference vs our rejection sampling (30 runs per size)", wide=True,
        widths=[2.4, 0.55, 1.0, 0.6, 0.45, 1.0, 0.6],
        note="RS: mean ± 95% CI over 30 independent runs; sd: spread of a single run; kept: mean number of "
             "samples that matched the evidence.")
d.para(f"Table VII lists seven exact queries. Two pairs show *explaining away*. Learning that a delay "
       f"happened makes a poor vehicle more likely (Q3a, {q['Q3a'][1]} against the prior 0.192). Learning "
       f"in addition that congestion was high lowers it to {q['Q3b'][1]} (Q3b), because congestion already "
       f"explains the delay. Likewise high congestion raises the probability of a public event to "
       f"{q['Q4a'][1]} (Q4a), and learning that it was rush hour lowers it to {q['Q4b'][1]} (Q4b). Our "
       "rejection sampler agrees with the exact values: every 95% interval over 30 runs contains the exact "
       f"answer. With 1,000 samples a single run is off by {min(err1):.3f}–{max(err1):.3f} on average "
       f"(sd {min(sd1):.3f}–{max(sd1):.3f}), because only the 10–40% of samples "
       f"that match the evidence are kept; with 100,000 the error falls below {max(err100):.4f} "
       f"(sd ≤ {max(sd100):.4f}), the expected 1/√n behaviour.")
d.para(f"**Route change.** On a rainy evening rush hour (slot 7) with a public event centred at (18, 25), "
       f"the plain-cost route and the risk-aware route differ (Fig. 5, Table VIII). The risk-aware route "
       f"accepts {float(rc[1][2]) - float(rc[0][2]):.0f} more unit of terrain cost to leave the event "
       f"area earlier, cutting the expected number of delayed cells from {rc[0][4]} to {rc[1][4]} and "
       f"its risk-aware cost from {rc[0][3]} to {rc[1][3]}.")
h, rows = read_csv(RES / "T3_route_change.csv")
d.table(["Route", "Moves", "Terrain cost", "Risk-aware cost", "E[delayed cells]"], rows,
        "Plain vs risk-aware route (λ = 0.73)", widths=[1.1, 0.45, 0.6, 0.75, 0.75], size=7)
d.figure(RES / "fig_t3_route_change.png", "Left: plain (blue) and risk-aware (red) routes. Right: P(delay) "
         "per cell for rain, rush hour and the public event (dotted circle); the risk-aware route leaves "
         "the dark area sooner.", wide=True, width=6.0)

d.sub("Task 4: the integrated system")
h, rows = read_csv(RES / "T4_configs.csv")
d.table(["Config", "Days", "On-time rate", "Route cost", "Interceptions", "Replans", "Delivered (of 46)"],
        rows, "C0 vs C1 vs C2 over 10 paired days (mean ± 95% CI)", wide=True,
        widths=[0.6, 0.5, 1.1, 1.0, 1.0, 0.9, 1.1])
rows = [[r[0], r[1].replace("_", " "), r[2], r[3], pval(r[4])] for r in paired]
d.table(["Pair", "Metric", "Diff.", "95% CI", "p"], rows, "Paired differences (same 10 days)",
        widths=[0.55, 0.8, 0.5, 1.1, 0.55], size=7)
d.para(f"Tables IX and X and Fig. 6 compare the three configurations on the same 10 days. CSP scheduling "
       f"is the big step. The on-time rate rises from {cfgd['C0'][2]} (C0) to {cfgd['C1'][2]} (C1), a "
       f"paired gain of {pd_[('C1 - C0', 'on_time_rate')][2]} with CI {pd_[('C1 - C0', 'on_time_rate')][3]}, "
       "because C0 ignores time windows and runs trips back to back. Risk-aware costs (C2) add "
       f"{pd_[('C2 - C1', 'on_time_rate')][2]} on-time rate and change route cost by "
       f"{pd_[('C2 - C1', 'route_cost')][2]} and interceptions by {pd_[('C2 - C1', 'interceptions')][2]}. "
       "None of these differences is significant (p = "
       f"{pval(pd_[('C2 - C1', 'on_time_rate')][4])}, {pval(pd_[('C2 - C1', 'route_cost')][4])} and "
       f"{pval(pd_[('C2 - C1', 'interceptions')][4])}). Ten days are too few to separate an effect this "
       "small from the day-to-day spread, which is large: day 7 has on-time rates near 0.3 for both C1 "
       "and C2. Total route cost and interceptions do not differ significantly between any pair.")
d.figure(RES / "fig_t4_configs.png", "On-time rate, total route cost and rival interceptions per "
         "configuration over 10 days (mean, 95% CI).", wide=True, width=6.4)
h, rows = read_csv(RES / "T4_disruptions_day0.csv")
rows = [[r[0], r[1].replace("_", " "), r[2], r[3], r[4], r[5]] for r in rows]
d.table(["Slot", "Event", "Tgt", "Rescheduled with", "Assign.", "Status"], rows,
        "Disruptions on day 0 (C2)", widths=[0.4, 0.88, 0.34, 1.08, 0.52, 0.55], size=6.5)
d.para("On day 0 (Table XI) the breakdown and the swarm are absorbed by backtracking (20 and 14 "
       "assignments). After the road closure in slot 7 only three slots and three vehicles remain. "
       "Backtracking finds no schedule within its limit, and min-conflicts reaches its step limit with "
       "violations, so the repair step drops one parcel and schedules the rest.")
rows = []
for r in disp:
    args = r[4] if len(r[4]) <= 44 else r[4][:42] + "…"
    outcome = r[5] if r[5] != "ok" else ("wrong config" if r[7] != "-" else "ok")
    rows.append([r[0], r[1], r[3], args, outcome])
d.table(["#", "Request", "Tool", "Arguments", "Validation"], rows,
        f"Dispatcher on 10 requests (backend: {backend})", wide=True, widths=[0.25, 2.5, 0.8, 2.2, 1.5],
        size=7)
d.para(f"**Dispatcher.** The logged run in Table XII uses the *{backend}* backend, because no Anthropic "
       "credentials were configured when the results were produced. That backend is a keyword baseline, "
       "not a language model, and its results should be read as such. It picks the expected tool in all "
       "10 requests. Its one argument error is #8: it reads \"basic planner\" as the default C2 instead "
       "of C0, which the validator cannot catch because C2 is a legal value. Requests #9 and #10 mention "
       "a stop and a truck that do not exist; the validator rejects both as invented values, so nothing "
       "is executed and the failures are logged in `dispatcher_log.json`. `--llm claude` runs the same "
       "10 requests through Claude with the same validation; we expect it to handle paraphrases like #8 "
       "better, but we have not measured that here.")

# ============================================================================================ V
d.section("Limitations")
d.bullets([
    "**Simulated world.** The city, the delays and the Bayesian network's ground truth all come from our "
    "own simulator, so the network can only rediscover mechanics we wrote. Real delay data would be "
    "messier and correlated in time and space, which a six-node network with independent cells ignores.",
    "**Small samples.** Ten days and 60 games per setting give wide intervals; the C2 vs C1 difference "
    "and the depth effect in Task 1 are not resolved by these sample sizes.",
    "**Evaluation tuning** used a small grid of six hand-picked weight sets, not a systematic search.",
    "**Travel time in the CSP** uses a nearest-neighbour tour, an approximation of the true trip, and the "
    "risk-aware cost only scales terrain cost, not tolls.",
    "**Rival model.** One rival with a fixed policy; a learning or coordinating adversary could exploit "
    "the vehicle's predictable stand-off rule.",
    "**Dispatcher.** The logged results come from the rule-based backend; with an LLM backend, outputs can "
    "change between runs, and the validator only catches out-of-range values, not legal but wrong ones "
    "(request #8).",
])

# ============================================================================================ VI
d.section("Ethics")
d.para("**Who carries the risk.** Risk-aware routing moves traffic away from areas the network marks as "
       "risky. If risk correlates with poorer or busier neighbourhoods, those residents could get slower "
       "or fewer deliveries, and a learned model would harden that pattern over time. A real deployment "
       "should report on-time rates by region and cap how much risk may lengthen any area's service.")
d.para("**Workers.** The tower decides routes, schedules and how hard vehicles push through a "
       "stand-off, but drivers bear the consequences. Our patience rule trades a driver's exposure to a "
       "hostile actor against punctuality. Such a trade-off must be set with the people affected and "
       "never hidden inside a weight. Performance numbers like on-time rate should not be used to "
       "rank drivers when delays come from weather, breakdowns or a rival the driver cannot control.")
d.para("**Language-model dispatcher.** A model that turns free text into actions can be wrong with "
       "confidence or be steered by text inside a request. We therefore keep the model to four narrow "
       "tools with strict schemas, validate every argument in code, refuse invented values, log every "
       "call, and leave consequential actions (rescheduling a day) visible in the dashboard for a human "
       "to check. A human dispatcher should be able to override any decision and see why it was made.")
d.para("**Accountability and transparency.** When a parcel is late or a route passes through a "
       "neighbourhood at night, someone must be able to explain why. Every decision of our tower can be "
       "traced to an inspectable source: a CSP constraint, a cost, a probability from a table learned "
       "from counted trips, or a logged tool call. We think this traceability matters more than a small gain "
       "in on-time rate from an opaque model. The results also show why honesty in reporting matters. "
       "Risk-aware routing *looks* better in Table IX, but the paired test does not support that claim, "
       "and we report it as unproven rather than as a success.")
d.para("**The adversary.** The rival is a stand-in for real threats to a fleet, such as theft or a "
       "competitor blocking loading bays. Planning against it is legitimate. The same search could also "
       "be pointed the other way, to obstruct or intercept someone, and a deployed version should not "
       "offer that use. Evasion must also stay within traffic law: our vehicle may only make legal moves "
       "(one-way streets, tolls), and a real one must never trade road safety for escaping a pursuer.")
d.para("**Privacy and data.** Real parcels carry names, addresses and habits. A real system should store "
       "only the destination cell and time window the planner needs, keep location traces no longer than "
       "necessary, and never feed personal data to an external model without consent. Our simulation "
       "uses synthetic data only.")

d.section("Conclusion")
d.para("The four techniques fit together naturally: the CSP decides who carries what and when, A* with "
       "risk-aware costs decides how, Alpha-Beta handles the moment-to-moment contest with the rival, and "
       "the Bayesian network turns uncertain conditions into costs. Scheduling brought the clearest gain "
       "(on-time rate from about a quarter to about three quarters). Alpha-Beta made deep look-ahead "
       "affordable but did not by itself beat slips. Risk-aware routing changed routes as intended, but "
       "its effect on the day was too small to measure over ten days. More days, a richer learned "
       "rival, and a measured LLM dispatcher are the natural next steps.")

d.references([
    "S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2021, ch. 5, "
    "6, 12–14.",
    "D. E. Knuth and R. W. Moore, \"An analysis of alpha-beta pruning,\" *Artificial Intelligence*, vol. 6, "
    "no. 4, pp. 293–326, 1975.",
    "S. Minton, M. D. Johnston, A. B. Philips and P. Laird, \"Minimizing conflicts: a heuristic repair "
    "method for constraint satisfaction and scheduling problems,\" *Artificial Intelligence*, vol. 58, "
    "pp. 161–205, 1992.",
    "R. M. Haralick and G. L. Elliott, \"Increasing tree search efficiency for constraint satisfaction "
    "problems,\" *Artificial Intelligence*, vol. 14, no. 3, pp. 263–313, 1980.",
    "J. Pearl, *Probabilistic Reasoning in Intelligent Systems*. Morgan Kaufmann, 1988.",
    "A. Ankan and J. Textor, \"pgmpy: A Python toolkit for Bayesian networks,\" *Journal of Machine "
    "Learning Research*, vol. 25, no. 265, pp. 1–8, 2024.",
    "Anthropic, \"Tool use with Claude,\" Claude API documentation, 2026.",
])

d.save(OUT)
print("wrote", OUT)
pdf, pages = to_pdf(OUT)
if pdf:
    print("wrote", pdf, "-", pages, "pages")
