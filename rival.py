"""Task 1 - Rival agent: adversarial search (Minimax, Alpha-Beta) in a 7x7 window around the vehicle.

Game state  (v, r, mask, budget, moves_left)
  v, r      : cell ids of our vehicle (MAX) and the rival (MIN); they move in turns, vehicle first
  mask      : delivered stops;  budget: toll money left (OEL twist)
Vehicle moves: OEL moves (one-way streets, toll budget) restricted to the 7x7 window, or stay.
Rival moves  : any free neighbour (it ignores one-way signs), or stay; it is a slower vehicle and
               moves on two of every three turns.  Instance: interceptor, depth 3.
Terminal     : rival on the vehicle's cell -> loss (-1000); all stops delivered -> win (+1000);
               no moves left -> draw (evaluation in search, draw in the real game).
"""
import math

import numpy as np

from core import DeliveryProblem, make_pdr, manhattan, plan

WIN = 1000.0
STALL_TURNS = 6         # turns without progress before a blockade replan
RIVAL_PERIOD = 3        # rival speed 2/3: it skips its move when moves_left % 3 == 0
DEFAULT_WEIGHTS = {"route": 4.0, "rival_dist": 1.5, "budget": 0.5, "delivered": 3.0, "mobility": 0.5, "danger": 4.0}


class GameContext:
    """Everything the search needs about one game: the city, the stops and the evaluation weights."""

    def __init__(self, city, stops, weights=None, window=7, start=None):
        self.city = city
        self.n = city.n
        self.stops = [tuple(s) for s in stops]
        self.problem = DeliveryProblem(city, start=start or city.start, stops=self.stops, use_budget=False)
        self.h = make_pdr(self.problem)              # OEL heuristic = remaining route cost (relaxed)
        self.T, self.D = self.h.T, self.h.D
        self.K, self.full = self.problem.K, self.problem.full
        self.stop_bit = self.problem.stop_bit
        self.scale = max(1.0, self.h(self.problem.initial()))
        self.w = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.half = window // 2
        self.budget0 = max(1, city.budget or 1)
        self.order = list(range(self.K))             # planned stop order (updated by replanning)
        self.rival_nbrs = []
        for i in range(self.n * self.n):
            r, c = divmod(i, self.n)
            nb = [i]
            if np.isfinite(city.base_map[r, c]):
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.n and 0 <= cc < self.n and np.isfinite(city.base_map[rr, cc]):
                        nb.append(rr * self.n + cc)
            self.rival_nbrs.append(nb)
        self.nodes = 0
        self.rival_period = 0                         # 0 = the rival moves every turn

    # ------------------------------------------------------------ helpers
    def rc(self, i):
        return divmod(i, self.n)

    def mdist(self, a, b):
        ar, ac = divmod(a, self.n)
        br, bc = divmod(b, self.n)
        return abs(ar - br) + abs(ac - bc)

    def next_stop(self, mask):
        for j in self.order:
            if not (mask >> j) & 1:
                return j
        return None

    def remaining_cost(self, v, mask):
        """Cost of the planned route from v: next stop in the plan, then the best tail (tour table)."""
        j = self.next_stop(mask)
        if j is None:
            return 0.0
        k = self.K - self.problem.pop[mask]
        return self.D[k][j][v] + self.T[mask | (1 << j)][j]

    def replan(self, v, mask, avoid=None):
        """Called after a slip (or a blockade): plan(start, goals) from the OEL gives the new stop order.
        `avoid` = a stop guarded by the rival; it is moved to the end of the new plan."""
        goals = [self.stops[j] for j in range(self.K) if not (mask >> j) & 1]
        if avoid is not None and len(goals) > 1:
            goals = [g for g in goals if g != self.stops[avoid]]
        path, _ = plan(self.rc(v), goals, self.city)
        order, seen = [], set()
        for cell in (path or []):
            for j in range(self.K):
                if self.stops[j] == cell and j not in seen and not (mask >> j) & 1:
                    order.append(j)
                    seen.add(j)
        rest = [j for j in range(self.K) if j not in seen and j != avoid]
        self.order = order + rest + ([avoid] if avoid is not None and avoid not in seen else [])

    # ------------------------------------------------------------ moves
    def vehicle_moves(self, s, center):
        v, r, mask, b, left = s
        cr, cc = divmod(center, self.n)
        out = [(v, 0)]
        for j, base, toll, _ in self.city.adj[v]:
            if toll > b:
                continue
            jr, jc = divmod(j, self.n)
            if abs(jr - cr) > self.half or abs(jc - cc) > self.half:
                continue
            out.append((j, toll))
        return out

    def apply_vehicle(self, s, move):
        v, r, mask, b, left = s
        j, toll = move
        return (j, r, mask | self.stop_bit.get(j, 0), b - toll, left - 1)

    def rival_options(self, s):
        """With rival_period = 3 the rival is a slower vehicle: it moves on two of every three turns."""
        if self.rival_period and s[4] % self.rival_period == 0:
            return [s[1]]
        return self.rival_nbrs[s[1]]

    def apply_rival(self, s, j):
        v, r, mask, b, left = s
        return (v, j, mask, b, left)

    def terminal(self, s, depth):
        v, r, mask, b, left = s
        if v == r:
            return -WIN - depth
        if mask == self.full:
            return WIN + depth
        return None

    # ------------------------------------------------------------ evaluation (own, 6 features)
    def features(self, s):
        v, r, mask, b, left = s
        d = self.mdist(v, r)
        mob = sum(1 for j, _, toll, _ in self.city.adj[v] if toll <= b)
        return {"route": -self.remaining_cost(v, mask) / self.scale,
                "rival_dist": min(d, 6) / 6.0,
                "budget": b / self.budget0,
                "delivered": self.problem.pop[mask] / max(1, self.K),
                "mobility": mob / 4.0,
                "danger": -1.0 if d <= 1 else 0.0}

    def evaluate(self, s):
        f = self.features(s)
        return sum(self.w[k] * f[k] for k in f)


# ------------------------------------------------------------------ search
def minimax(ctx, s, depth, maximizing, center):
    ctx.nodes += 1
    t = ctx.terminal(s, depth)
    if t is not None:
        return t, None
    if depth == 0 or s[4] <= 0:
        return ctx.evaluate(s), None
    best_move = None
    if maximizing:
        best = -math.inf
        moves = ctx.vehicle_moves(s, center)
        best_move = moves[0]
        for m in moves:
            val, _ = minimax(ctx, ctx.apply_vehicle(s, m), depth - 1, False, center)
            if val > best:
                best, best_move = val, m
    else:
        best = math.inf
        for j in ctx.rival_options(s):
            val, _ = minimax(ctx, ctx.apply_rival(s, j), depth - 1, True, center)
            if val < best:
                best, best_move = val, j
    return best, best_move


def alphabeta(ctx, s, depth, alpha, beta, maximizing, center, order=True):
    ctx.nodes += 1
    t = ctx.terminal(s, depth)
    if t is not None:
        return t, None
    if depth == 0 or s[4] <= 0:
        return ctx.evaluate(s), None
    best_move = None
    if maximizing:
        moves = ctx.vehicle_moves(s, center)
        if order:   # most promising first: smallest remaining route cost
            moves.sort(key=lambda m: ctx.remaining_cost(m[0], s[2] | ctx.stop_bit.get(m[0], 0)))
        best = -math.inf
        best_move = moves[0]
        for m in moves:
            val, _ = alphabeta(ctx, ctx.apply_vehicle(s, m), depth - 1, alpha, beta, False, center, order)
            if val > best:
                best, best_move = val, m
            alpha = max(alpha, best)
            if alpha >= beta:
                break
    else:
        moves = list(ctx.rival_options(s))
        if order:   # rival's most dangerous replies first: closest to the vehicle
            moves.sort(key=lambda j: ctx.mdist(j, s[0]))
        best = math.inf
        for j in moves:
            val, _ = alphabeta(ctx, ctx.apply_rival(s, j), depth - 1, alpha, beta, True, center, order)
            if val < best:
                best, best_move = val, j
            beta = min(beta, best)
            if alpha >= beta:
                break
    return best, best_move


def vehicle_decide(ctx, s, depth, use_ab=True):
    ctx.nodes = 0
    if use_ab:
        _, m = alphabeta(ctx, s, depth, -math.inf, math.inf, True, s[0])
    else:
        _, m = minimax(ctx, s, depth, True, s[0])
    return m, ctx.nodes


# ------------------------------------------------------------------ rival policy (interceptor)
def intercept_point(ctx, s, ahead=3):
    """Where the interceptor aims: a cell `ahead` moves along the straight line to the vehicle's next stop."""
    v, r, mask, b, left = s
    j = ctx.next_stop(mask)
    vr, vc = ctx.rc(v)
    if j is None:
        return v
    sr, sc = ctx.stops[j]
    dr, dc = sr - vr, sc - vc
    dist = abs(dr) + abs(dc)
    if dist == 0:
        return v
    k = min(ahead, dist) / dist
    return int(round(vr + dr * k)) * ctx.n + int(round(vc + dc * k))


def rival_decide(ctx, s, depth, kind="interceptor"):
    """The rival is MAX of its own utility; it assumes the vehicle replies to hurt it most (MIN).
    interceptor: get to the intercept point; chaser: get to the vehicle; blocker: sit on the next stop."""
    target_fn = {"interceptor": lambda st: intercept_point(ctx, st),
                 "chaser": lambda st: st[0],
                 "blocker": lambda st: (ctx.stops[ctx.next_stop(st[2])][0] * ctx.n + ctx.stops[ctx.next_stop(st[2])][1])
                 if ctx.next_stop(st[2]) is not None else st[0]}[kind]
    count = [0]

    def util(st, d):
        v, r, mask, b, left = st
        if v == r:
            return WIN + d
        if mask == ctx.full:
            return -WIN - d
        return -(ctx.mdist(r, target_fn(st)) + 0.5 * ctx.mdist(r, v))

    def ab(st, d, a, bt, rival_turn):
        count[0] += 1
        v, r, mask, b, left = st
        if v == r or mask == ctx.full or d == 0:
            return util(st, d), None
        best_m = None
        if rival_turn:
            best = -math.inf
            for j in sorted(ctx.rival_options(st), key=lambda j: ctx.mdist(j, v)):
                val, _ = ab(ctx.apply_rival(st, j), d - 1, a, bt, False)
                if val > best:
                    best, best_m = val, j
                a = max(a, best)
                if a >= bt:
                    break
        else:
            best = math.inf
            for m in ctx.vehicle_moves(st, v):
                val, _ = ab(ctx.apply_vehicle(st, m), d - 1, a, bt, True)
                if val < best:
                    best, best_m = val, m
                bt = min(bt, best)
                if a >= bt:
                    break
        return best, best_m

    _, j = ab(s, depth, -math.inf, math.inf, True)
    return (j if j is not None else s[1]), count[0]


# ------------------------------------------------------------------ one full game
def play_game(city, stops, weights, seed, v_depth=4, r_depth=3, slip=0.1, kind="interceptor",
              max_moves=None, rival_start=None, record=False):
    rng = np.random.default_rng(seed)
    ctx = GameContext(city, stops, weights)
    v = city.cid(city.start)
    if rival_start is None:
        free = [i for i in range(city.n * city.n) if city.adj[i] and 6 <= ctx.mdist(i, v) <= 12]
        r = int(rng.choice(free))
    else:
        r = city.cid(rival_start)
    opt_steps = len(plan(city.start, stops, city)[0]) - 1
    max_moves = max_moves or 3 * opt_steps
    s = (v, r, ctx.stop_bit.get(v, 0), city.budget or 0, max_moves)
    ctx.replan(v, s[2])
    slips = replans = blockade_replans = 0
    trace = [(ctx.rc(v), ctx.rc(r))]
    outcome = "draw"
    best_left, stall = ctx.remaining_cost(s[0], s[2]), 0
    while s[4] > 0:
        left = ctx.remaining_cost(s[0], s[2])
        if left < best_left - 1e-9:
            best_left, stall = left, 0
        else:
            stall += 1
        if stall >= STALL_TURNS:                 # the rival guards the next stop: serve it later
            ctx.replan(s[0], s[2], avoid=ctx.next_stop(s[2]))
            blockade_replans += 1
            best_left, stall = ctx.remaining_cost(s[0], s[2]), 0
        move, _ = vehicle_decide(ctx, s, v_depth)
        if rng.random() < slip:              # wheel slip: a different legal move happens instead
            alts = [m for m in ctx.vehicle_moves(s, s[0]) if m != move and m[0] != s[0]]
            if alts:
                move = alts[int(rng.integers(len(alts)))]
                slips += 1
                s = ctx.apply_vehicle(s, move)
                ctx.replan(s[0], s[2])
                replans += 1
                best_left, stall = ctx.remaining_cost(s[0], s[2]), 0
            else:
                s = ctx.apply_vehicle(s, move)
        else:
            s = ctx.apply_vehicle(s, move)
        if s[0] == s[1]:
            outcome = "loss"
            break
        if s[2] == ctx.full:
            outcome = "win"
            break
        j, _ = rival_decide(ctx, s, r_depth, kind)
        s = ctx.apply_rival(s, j)
        trace.append((ctx.rc(s[0]), ctx.rc(s[1])))
        if s[0] == s[1]:
            outcome = "loss"
            break
    trace.append((ctx.rc(s[0]), ctx.rc(s[1])))
    out = {"outcome": outcome, "moves": max_moves - s[4], "slips": slips, "replans": replans,
           "blockade_replans": blockade_replans,
           "delivered": ctx.problem.pop[s[2]]}
    if record:
        out["trace"] = trace
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def node_count_table(city, stops, weights, depths=(1, 2, 3, 4, 5, 6), n_positions=10, seed=7):
    """Average nodes searched by Minimax and Alpha-Beta from sample positions (rival 2-4 cells away)."""
    rng = np.random.default_rng(seed)
    ctx = GameContext(city, stops, weights)
    cells = [i for i in range(city.n * city.n) if city.adj[i]]
    positions = []
    while len(positions) < n_positions:
        v = int(rng.choice(cells))
        if not math.isfinite(ctx.remaining_cost(v, 0)):   # skip cells the stops cannot be reached from
            continue
        near = [i for i in cells if 2 <= ctx.mdist(i, v) <= 4]
        if not near:
            continue
        positions.append((v, int(rng.choice(near)), 0, city.budget or 0, 99))
    rows = []
    for d in depths:
        mm, ab, abn, same = [], [], [], 0
        for s in positions:
            ctx.nodes = 0
            vm, _ = minimax(ctx, s, d, True, s[0])
            mm.append(ctx.nodes)
            ctx.nodes = 0
            va, _ = alphabeta(ctx, s, d, -math.inf, math.inf, True, s[0], order=True)
            ab.append(ctx.nodes)
            ctx.nodes = 0
            alphabeta(ctx, s, d, -math.inf, math.inf, True, s[0], order=False)
            abn.append(ctx.nodes)
            same += (vm == va) or abs(vm - va) < 1e-9
        rows.append({"depth": d, "minimax_nodes": round(float(np.mean(mm)), 1),
                     "alphabeta_nodes_unordered": round(float(np.mean(abn)), 1),
                     "alphabeta_nodes_ordered": round(float(np.mean(ab)), 1),
                     "pruned_%": round(100 * (1 - np.mean(ab) / np.mean(mm)), 1),
                     "same_root_value": f"{same}/{len(positions)}"})
    return rows


# ------------------------------------------------------------------ the 7x7 encounter game (Task 1 experiments)
ENCOUNTER_AHEAD = 8


def play_encounter(city, weights, seed, v_depth=4, r_depth=3, slip=0.1, kind="interceptor", rival_period=0,
                   route=None, record=False):
    """One game: the vehicle stands on its planned delivery route and must reach the route cell
    ENCOUNTER_AHEAD moves further on; the rival starts 2-4 cells away inside the 7x7 window.
    Win = target reached, loss = caught, draw = 3 x ENCOUNTER_AHEAD moves used up.
    After a slip the vehicle re-plans its way to the target with the OEL planner."""
    rng = np.random.default_rng(seed)
    if route is None:
        route, _ = plan(city.start, city.stops, city)
    i = int(rng.integers(0, max(1, len(route) - ENCOUNTER_AHEAD)))
    start, goal = route[i], route[min(i + ENCOUNTER_AHEAD, len(route) - 1)]
    ctx = GameContext(city, [goal], weights, start=start)
    ctx.rival_period = rival_period
    v = city.cid(start)
    cand = [j for j in range(city.n * city.n) if city.adj[j] and 2 <= ctx.mdist(j, v) <= 4
            and abs(j // city.n - start[0]) <= 3 and abs(j % city.n - start[1]) <= 3 and city.rc(j) != goal]
    r = int(rng.choice(cand))
    max_moves = 3 * ENCOUNTER_AHEAD
    s = (v, r, 0, city.budget or 0, max_moves)
    slips = replans = 0
    trace = [(start, city.rc(r))]
    outcome = "draw"
    nodes = []
    turn, last_slip = 0, -99
    while s[4] > 0:
        turn += 1
        move, n_nodes = vehicle_decide(ctx, s, v_depth)
        nodes.append(n_nodes)
        if rng.random() < slip:
            alts = [m for m in ctx.vehicle_moves(s, s[0]) if m != move and m[0] != s[0]]
            if alts:
                move = alts[int(rng.integers(len(alts)))]
                slips += 1
                last_slip = turn
                s = ctx.apply_vehicle(s, move)
                plan(city.rc(s[0]), [goal], city)        # re-plan from the new position
                replans += 1
            else:
                s = ctx.apply_vehicle(s, move)
        else:
            s = ctx.apply_vehicle(s, move)
        if s[0] == s[1]:
            outcome = "loss"
            break
        if s[2] == ctx.full:
            outcome = "win"
            break
        j, _ = rival_decide(ctx, s, r_depth, kind)
        s = ctx.apply_rival(s, j)
        trace.append((city.rc(s[0]), city.rc(s[1])))
        if s[0] == s[1]:
            outcome = "loss"
            break
    trace.append((city.rc(s[0]), city.rc(s[1])))
    out = {"outcome": outcome, "moves": max_moves - s[4], "slips": slips, "replans": replans,
           "mean_nodes": float(np.mean(nodes)) if nodes else 0.0, "start": start, "goal": goal,
           "loss_after_slip": outcome == "loss" and turn - last_slip <= 2}
    if record:
        out["trace"] = trace
    return out
