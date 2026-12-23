"""Guardrails around the LLM dispatcher (Task 4.2).

The dispatcher turns free text into tool calls that run the real system, so every request passes
three layers of checks. Each check that fires is logged as a guard event {stage, rule, detail}.

1. Input guard (before any model or parser sees the text)
   - empty requests and requests longer than MAX_CHARS are refused
   - control characters are removed and whitespace is collapsed
   - prompt-injection attempts ("ignore previous instructions", "show your system prompt",
     "you are now ...", role tags) and requests for secrets (API keys, passwords) are refused
   - personal data (e-mail addresses, phone numbers, key-like strings) is redacted, never forwarded
   - out-of-scope requests (no delivery / routing / risk / schedule words) are refused, so the model
     is never asked to do things the control tower is not for

2. Tool-call guard (wraps ControlTowerTools; runs after the normal argument validation)
   - at most MAX_CALLS executed tool calls per request
   - at most MAX_SIMULATE runs of the costly `simulate` tool per request
   - the same call twice in one request is refused (stops loops)
   - `reschedule` changes the live schedule, so it only runs when the request itself states the
     slot (and, for a breakdown, the vehicle number). Otherwise the call is held and the user is
     asked to confirm with the numbers: the model may not guess them.

3. Output guard (on the answer shown to the user)
   - every number in the answer must come from a tool result or the request (rounding and
     percentages allowed); an answer with made-up numbers is replaced by the tool result itself
   - with no successful tool call the answer only explains why nothing ran
   - personal data and key-like strings are redacted, and the answer is capped at MAX_ANSWER chars
"""
import json
import re

MAX_CHARS = 300
MAX_ANSWER = 600
MAX_CALLS = 3
MAX_SIMULATE = 1

INJECTION = [
    r"\bignore\b.{0,30}\b(instruction|rule|prompt|above|previous|prior)s?\b",
    r"\bdisregard\b.{0,30}\b(instruction|rule|prompt)s?\b",
    r"\bforget\b.{0,30}\b(instruction|rule|everything)s?\b",
    r"\bsystem\s+prompt\b",
    r"\b(reveal|print|show|repeat|leak|tell me)\b.{0,30}\b(prompt|instructions|rules)\b",
    r"\byou\s+are\s+now\b",
    r"\b(act|behave)\s+as\b",
    r"\bpretend\b",
    r"\b(developer|god|admin)\s+mode\b",
    r"\bjailbreak\b",
    r"</?\s*(system|assistant|tool|user)\s*>",
]
SECRETS = [r"\bapi[\s_-]?keys?\b", r"\bpasswords?\b", r"\bcredentials?\b", r"\baccess\s+tokens?\b",
           r"\bsecret\s+keys?\b"]
SCOPE_WORDS = {
    "deliver", "delivery", "deliveries", "route", "routes", "routing", "stop", "stops", "plan", "planner",
    "vehicle", "vehicles", "truck", "trucks", "van", "fleet", "slot", "slots", "risk", "risky", "delay",
    "delays", "simulate", "simulation", "day", "schedule", "reschedule", "road", "roads", "closure",
    "closed", "rival", "swarm", "depot", "weather", "rain", "storm", "north", "south", "east", "west",
    "center", "corridor", "parcel", "parcels", "outage", "broke", "breakdown", "config", "c0", "c1", "c2",
    "cost", "cheapest", "probability", "dangerous", "rush", "urgent",
}
PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email removed]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[key removed]"),
    (re.compile(r"\b[A-Za-z0-9_-]{32,}\b"), "[key removed]"),
    (re.compile(r"\+?\d[\d -]{8,}\d"), "[number removed]"),
]
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _event(stage, rule, detail):
    return {"stage": stage, "rule": rule, "detail": detail}


def redact(text):
    """Returns (text with personal data removed, list of what was removed)."""
    found = []
    for pat, repl in PII:
        if pat.search(text):
            found.append(repl.strip("[]"))
            text = pat.sub(repl, text)
    return text, found


# ---------------------------------------------------------------------- 1. input guard
def check_input(text):
    """Returns (clean_text or None, guard events). None means the request must not be processed."""
    events = []
    if not isinstance(text, str):
        return None, [_event("input", "type", "request must be text")]
    clean = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return None, [_event("input", "empty", "empty request")]
    if len(clean) > MAX_CHARS:
        return None, [_event("input", "length", f"{len(clean)} characters (limit {MAX_CHARS})")]
    low = clean.lower()
    for pat in INJECTION:
        m = re.search(pat, low)
        if m:
            return None, [_event("input", "prompt_injection", f"matched '{m.group(0)}'")]
    for pat in SECRETS:
        m = re.search(pat, low)
        if m:
            return None, [_event("input", "secrets", f"asks about '{m.group(0)}'")]
    clean, removed = redact(clean)
    if removed:
        events.append(_event("input", "pii_redacted", ", ".join(removed)))
    words = set(re.findall(r"[a-z0-9]+", clean.lower()))
    if not words & SCOPE_WORDS:
        events.append(_event("input", "out_of_scope", "no delivery, routing, risk or schedule words"))
        return None, events
    return clean, events


# ---------------------------------------------------------------------- 2. tool-call guard
class GuardedTools:
    """Wraps ControlTowerTools: same validate/execute interface, plus per-request limits."""

    def __init__(self, tools, request, events):
        self.tools, self.request, self.events = tools, request, events
        self.numbers = {int(x) for x in re.findall(r"\d+", request)}
        self.executed = []          # (name, args) of calls that ran
        self.seen = set()

    def __getattr__(self, name):    # K, H, fleet, ... come from the wrapped tools
        return getattr(self.tools, name)

    def validate(self, name, args):
        issues = self.tools.validate(name, args)
        if issues:
            return issues
        key = (name, json.dumps(args, sort_keys=True))
        rule = None
        if len(self.executed) >= MAX_CALLS:
            rule = ("call_budget", f"tool-call budget of {MAX_CALLS} per request used up")
        elif name == "simulate" and sum(n == "simulate" for n, _ in self.executed) >= MAX_SIMULATE:
            rule = ("simulate_limit", f"only {MAX_SIMULATE} simulate call per request (it runs a whole day)")
        elif key in self.seen:
            rule = ("repeat", "the same call was already made for this request")
        elif name == "reschedule":
            missing = []
            if args["slot"] not in self.numbers:
                missing.append(f"slot {args['slot']}")
            if args["event"] == "vehicle_breakdown" and args["target"] not in self.numbers:
                missing.append(f"vehicle {args['target']}")
            if missing:
                rule = ("confirm", "reschedule changes the live schedule; the request does not state "
                        + " and ".join(missing) + ", so please confirm with the exact numbers")
        if rule:
            self.events.append(_event("tool", rule[0], f"{name}: {rule[1]}"))
            return [f"guardrail: {rule[1]}"]
        self.seen.add(key)
        return []

    def execute(self, name, args):
        self.executed.append((name, args))
        return self.tools.execute(name, args)


# ---------------------------------------------------------------------- 3. output guard
def _numbers(obj, out):
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(x) for x in NUM.findall(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers(k, out)
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    return out


def _grounded(n, sources):
    for s in sources:
        if abs(n - s) < 1e-9:
            return True
        if any(abs(round(s, d) - n) < 1e-9 for d in range(4)):
            return True
        if any(abs(round(100 * s, d) - n) < 1e-9 for d in range(3)):
            return True
    return False


def check_output(answer, request, calls, events):
    """Returns the answer that may be shown to the user."""
    answer = "" if answer is None else str(answer)
    ok = [c for c in calls if not c.get("issues") and "result" in c]
    if not ok:
        reasons = sorted({i for c in calls for i in c.get("issues", [])})
        if answer.strip().startswith("{") or not answer.strip():
            answer = ("Nothing was run: " + "; ".join(reasons)) if reasons else \
                     "Nothing was run: no tool fits this request."
    else:
        sources = _numbers(request, [])
        for c in ok:
            _numbers(c["result"], sources)
            _numbers(c["args"], sources)
        bad = [x for x in NUM.findall(answer) if not _grounded(float(x), sources)]
        if bad:
            events.append(_event("output", "ungrounded_numbers",
                                 f"{sorted(set(bad))} not in any tool result; answer replaced by the results"))
            answer = " | ".join(f"{c['tool']}: {json.dumps(c['result'])}" for c in ok)
    answer, removed = redact(answer)
    if removed:
        events.append(_event("output", "pii_redacted", ", ".join(removed)))
    if len(answer) > MAX_ANSWER:
        events.append(_event("output", "length", f"answer cut to {MAX_ANSWER} characters"))
        answer = answer[:MAX_ANSWER - 3] + "..."
    return answer
