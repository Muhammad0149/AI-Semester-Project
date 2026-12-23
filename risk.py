"""Task 3 - Delivery risk with a Bayesian network.

Nodes (6): Weather, RushHour, PublicEvent, VehicleCondition (the two extra causes of this instance are
public_event and vehicle_condition), Congestion, Delay.
Edges: Weather, RushHour, PublicEvent -> Congestion;  Congestion, Weather, VehicleCondition -> Delay.

The tables are NOT written by hand: a trip simulator (below) is run N >= 2000 times and every table is
estimated by counting (Laplace +1).  pgmpy is used only to hold the network and for exact inference
(variable elimination); rejection sampling is written from scratch.
"""
import itertools

import numpy as np

from core import INF, RUSH_SLOTS, seed_from

STATES = {"Weather": ["clear", "rain", "storm"], "RushHour": ["no", "yes"], "PublicEvent": ["no", "yes"],
          "VehicleCondition": ["good", "poor"], "Congestion": ["low", "high"], "Delay": ["no", "yes"]}
PARENTS = {"Weather": [], "RushHour": [], "PublicEvent": [], "VehicleCondition": [],
           "Congestion": ["Weather", "RushHour", "PublicEvent"],
           "Delay": ["Congestion", "Weather", "VehicleCondition"]}
ORDER = ["Weather", "RushHour", "PublicEvent", "VehicleCondition", "Congestion", "Delay"]


# ------------------------------------------------------------------ the simulator (ground truth)
def simulate_trip(rng, horizon=10):
    """One simulated trip. Hidden mechanics (the network never sees them, it only sees the outcomes):
    a congestion index from weather, the time slot and events; a travel-time ratio from congestion,
    weather and a random breakdown delay for vehicles in poor condition."""
    w = int(rng.choice(3, p=[0.6, 0.3, 0.1]))
    slot = int(rng.integers(0, horizon))
    rush = int(slot in RUSH_SLOTS)
    event = int(rng.random() < 0.15)
    poor = int(rng.random() < 0.2)
    idx = 0.25 + 0.20 * (w == 1) + 0.45 * (w == 2) + 0.35 * rush + 0.30 * event + rng.normal(0, 0.15)
    cong = int(idx > 0.6)
    ratio = 1.0 + 0.45 * cong + 0.12 * (w == 1) + 0.35 * (w == 2) + rng.normal(0, 0.12)
    if poor:
        ratio += rng.exponential(0.35)
    delay = int(ratio > 1.4)
    return {"Weather": w, "RushHour": rush, "PublicEvent": event, "VehicleCondition": poor,
            "Congestion": cong, "Delay": delay}


def run_simulator(n=5000, label="bn"):
    rng = np.random.default_rng(seed_from("simulator", label))
    return [simulate_trip(rng) for _ in range(n)]


def estimate_cpts(samples, laplace=1.0):
    """cpt[node] = array of shape (card(node), n_parent_combinations); parent combos in itertools.product
    order of PARENTS[node] (first parent slowest) - the layout pgmpy's TabularCPD expects."""
    cpts, counts = {}, {}
    for node in ORDER:
        par = PARENTS[node]
        card = len(STATES[node])
        combos = list(itertools.product(*[range(len(STATES[p])) for p in par]))
        table = np.full((card, len(combos)), laplace)
        col = {c: i for i, c in enumerate(combos)}
        for s in samples:
            table[s[node], col[tuple(s[p] for p in par)]] += 1
        counts[node] = table - laplace
        cpts[node] = table / table.sum(axis=0, keepdims=True)
    return cpts, counts


def build_model(cpts):
    from pgmpy.factors.discrete import TabularCPD
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BN
    except ImportError:  # older pgmpy
        from pgmpy.models import BayesianNetwork as BN
    edges = [(p, c) for c in ORDER for p in PARENTS[c]]
    model = BN(edges)
    for node in ORDER:
        par = PARENTS[node]
        cpd = TabularCPD(node, len(STATES[node]), cpts[node].tolist(),
                         evidence=par or None, evidence_card=[len(STATES[p]) for p in par] or None,
                         state_names={v: STATES[v] for v in [node] + par})
        model.add_cpds(cpd)
    assert model.check_model()
    return model


class RiskModel:
    def __init__(self, n_sim=5000):
        self.samples = run_simulator(n_sim)
        self.cpts, self.counts = estimate_cpts(self.samples)
        self.model = build_model(self.cpts)
        from pgmpy.inference import VariableElimination
        self.ve = VariableElimination(self.model)
        self._cache = {}

    def exact(self, target, value, evidence):
        q = self.ve.query([target], evidence=evidence, show_progress=False)
        return float(q.get_value(**{target: value}))

    def p_delay(self, weather, rush, event, vehicle=None):
        key = (weather, rush, event, vehicle)
        if key not in self._cache:
            ev = {"Weather": weather, "RushHour": rush, "PublicEvent": event}
            if vehicle is not None:
                ev["VehicleCondition"] = vehicle
            self._cache[key] = self.exact("Delay", "yes", ev)
        return self._cache[key]

    # -------------------------------------------------------------- rejection sampling (own code)
    def prior_samples(self, n, rng):
        """Vectorised ancestral sampling from the learned tables."""
        out = {}
        for node in ORDER:
            par = PARENTS[node]
            if par:
                col = np.zeros(n, dtype=int)
                for p in par:
                    col = col * len(STATES[p]) + out[p]
            else:
                col = np.zeros(n, dtype=int)
            probs = self.cpts[node][:, col]                   # (card, n)
            u = rng.random(n)
            out[node] = (u[None, :] > np.cumsum(probs, axis=0)).sum(axis=0)
        return out

    def rejection(self, target, value, evidence, n, seed=0):
        rng = np.random.default_rng(seed)
        s = self.prior_samples(n, rng)
        keep = np.ones(n, dtype=bool)
        for var, val in evidence.items():
            keep &= s[var] == STATES[var].index(val)
        k = int(keep.sum())
        if k == 0:
            return float("nan"), 0
        return float(np.mean(s[target][keep] == STATES[target].index(value))), k

    # -------------------------------------------------------------- risk-aware cost map
    def risk_map(self, city, weather, slot, event=None, vehicle=None):
        """P(delay) for every cell. Rush hour hits road cells (main streets) in the peak slots;
        a public event covers a disc around its centre while it is active."""
        n = city.n
        rush_now = slot in RUSH_SLOTS
        P = np.full((n, n), np.nan)
        rr, cc = np.mgrid[0:n, 0:n]
        in_event = np.zeros((n, n), dtype=bool)
        if event and event["slots"][0] <= slot <= event["slots"][1]:
            er, ec = event["center"]
            in_event = (np.abs(rr - er) + np.abs(cc - ec)) <= event["radius"]
        road = city.grid == 0
        for r_flag in (False, True):
            for e_flag in (False, True):
                mask = (road & rush_now if r_flag else ~(road & rush_now)) & (in_event if e_flag else ~in_event)
                P[mask] = self.p_delay(weather, "yes" if r_flag else "no", "yes" if e_flag else "no", vehicle)
        P[~np.isfinite(city.base_map)] = np.nan
        return P

    @staticmethod
    def risk_aware_map(city, P, lam):
        """c' = c * (1 + lambda * P(delay))"""
        return np.where(np.isfinite(city.base_map), city.base_map * (1.0 + lam * np.nan_to_num(P)), INF)


def queries():
    """(label, target, value, evidence) - Q3a/Q3b show explaining away."""
    return [
        ("Q1 P(Delay=yes | rain, rush hour)", "Delay", "yes", {"Weather": "rain", "RushHour": "yes"}),
        ("Q2 P(Delay=yes | public event)", "Delay", "yes", {"PublicEvent": "yes"}),
        ("Q3a P(Vehicle=poor | Delay=yes)", "VehicleCondition", "poor", {"Delay": "yes"}),
        ("Q3b P(Vehicle=poor | Delay=yes, Congestion=high)", "VehicleCondition", "poor",
         {"Delay": "yes", "Congestion": "high"}),
        ("Q4a P(Event=yes | Congestion=high)", "PublicEvent", "yes", {"Congestion": "high"}),
        ("Q4b P(Event=yes | Congestion=high, rush hour)", "PublicEvent", "yes",
         {"Congestion": "high", "RushHour": "yes"}),
        ("Q5 P(Congestion=high | Delay=yes, clear)", "Congestion", "high", {"Delay": "yes", "Weather": "clear"}),
    ]
