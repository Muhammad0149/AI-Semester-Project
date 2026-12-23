// Control-tower frontend: draws the city top-down and replays a simulated day slot by slot.
// Every number comes from webapp.py (our own instance and code); the browser only draws.
"use strict";

const TERRAIN = { "-1": "#1b1e26", 0: "#565c6a", 1: "#2f6e52", 2: "#82583a", 3: "#3b84a8" };
const TERRAIN_NAME = { "-1": "blocked", 0: "road", 1: "grass", 2: "mud", 3: "ford" };
const VEH = ["#29c6e0", "#f2a31b", "#16b67f", "#b07cf0", "#ff7ab6", "#9fd36b", "#ffffff", "#ff8a3d"];
const EVENT_TYPES = ["vehicle_breakdown", "road_closure", "rival_swarm", "rush_parcel", "depot_outage"];

const P = { d: null, city: null, day: null, slot: -1, anim: null, k: 1, playing: false, timer: null,
            mode: "day", game: null, gameK: 0, gameTimer: null, risk: null,
            ev: { weather: "clear", rush: false, event: false, vehicle: null }, busy: false };
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ helpers
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
function setEvent(t, err = false) { $("event").textContent = t; $("event").classList.toggle("error", err); }
function H() { return P.day ? P.day.horizon : P.d.panel.horizon_slots; }
function slotEnd(t) { return (t + 1) * P.day.slot_len; }

// ------------------------------------------------------------------ viva panel
function disRow(e) {
  const div = document.createElement("div");
  div.className = "dis-row";
  div.innerHTML = `<input type="number" min="0" value="${e.slot}" title="slot" />
    <select>${EVENT_TYPES.map((t) => `<option ${t === e.type ? "selected" : ""}>${t}</option>`).join("")}</select>
    <input type="number" min="0" value="${e.target}" title="target" /><button title="remove">×</button>`;
  div.querySelector("button").onclick = () => div.remove();
  $("disList").appendChild(div);
}
function fillPanel(p) {
  $("vFleet").value = p.fleet_size; $("vCap").value = p.vehicle_capacity; $("vParcels").value = p.parcels_per_day;
  $("vHorizon").value = p.horizon_slots; $("vWindow").value = p.time_window_width_slots; $("vBays").value = p.charging_bays;
  $("vLam").value = p.risk_lambda; $("vSlip").value = p.slip_scale; $("vUseDis").checked = p.use_disruptions;
  $("tRoad").value = p.terrain.road; $("tGrass").value = p.terrain.grass; $("tMud").value = p.terrain.mud; $("tFord").value = p.terrain.ford;
  $("rLambda").value = p.risk_lambda; $("vLambda").textContent = (+p.risk_lambda).toFixed(2);
  $("disList").innerHTML = "";
  p.disruptions.forEach(disRow);
}
function params() {
  const dis = [...document.querySelectorAll(".dis-row")].map((row) => {
    const [s, t] = row.querySelectorAll("input");
    return { slot: +s.value, type: row.querySelector("select").value, target: +t.value };
  });
  return {
    fleet_size: +$("vFleet").value, vehicle_capacity: +$("vCap").value, parcels_per_day: +$("vParcels").value,
    horizon_slots: +$("vHorizon").value, time_window_width_slots: +$("vWindow").value, charging_bays: +$("vBays").value,
    risk_lambda: +$("vLam").value, slip_scale: +$("vSlip").value, use_disruptions: $("vUseDis").checked, disruptions: dis,
    terrain: { road: +$("tRoad").value, grass: +$("tGrass").value, mud: +$("tMud").value, ford: +$("tFord").value },
  };
}

// ------------------------------------------------------------------ the day
async function runDay() {
  if (P.busy) return;
  stopPlay();
  P.busy = true;
  setEvent(`Simulating day ${$("day").value} with ${$("config").value} ...`);
  try {
    const j = await post("/api/day", { ...params(), day: +$("day").value, config: $("config").value });
    P.day = j; P.city = j.city; P.slot = -1; P.anim = null; P.mode = "day";
    const s = j.summary;
    setEvent(`Day ${s.day} (${s.config}, ${s.weather}) ready: ${s.parcels} parcels, ${j.fleet} vehicles. Press Next Slot +1 or Auto-Play.`);
    $("vehLegend").innerHTML = Array.from({ length: j.fleet }, (_, v) => `<span><i class="sw veh" style="background:${VEH[v % VEH.length]}"></i>V${v}</span>`).join(" ");
    renderFleet();
    await refreshRisk();
    draw();
  } catch (e) {
    setEvent(e.message, true);
  }
  P.busy = false;
}

function tripsIn(t) { return P.day.trips.filter((tr) => tr.slot === t); }

function vehiclePaths(t) {
  const per = {};
  for (const tr of tripsIn(t)) (per[tr.vehicle] = per[tr.vehicle] || []).push(...(per[tr.vehicle] ? tr.path.slice(1) : tr.path));
  return per;
}
function rivalPath(t) {
  const out = [];
  for (const tr of tripsIn(t)) out.push(...(out.length ? tr.rival.slice(1) : tr.rival));
  return out;
}
function lastPos(v, t) {  // vehicle cell at the end of slot t
  for (let s = t; s >= 0; s--) {
    const tr = P.day.trips.filter((x) => x.slot === s && x.vehicle === v);
    if (tr.length) return tr[tr.length - 1].path.at(-1);
  }
  return P.city.start;
}
function rivalAt(t) {
  for (let s = t; s >= 0; s--) { const r = rivalPath(s); if (r.length) return r.at(-1); }
  return null;
}
function brokenBy(t) {
  return new Set(P.day.events.filter((e) => e.type === "vehicle_breakdown" && e.slot <= t).map((e) => e.target));
}

function nextSlot() {
  if (!P.day) return false;
  if (P.slot >= H() - 1) {
    stopPlay();
    const s = P.day.summary;
    setEvent(`Day over: on-time ${(100 * s.on_time_rate).toFixed(1)}%, route cost ${s.route_cost}, ${s.interceptions} interceptions, ${s.replans} replans.`);
    return false;
  }
  P.slot += 1;
  P.mode = "day";
  const t = P.slot;
  const ev = P.day.events.filter((e) => e.slot === t);
  const ntrips = tripsIn(t).filter((x) => !x.to_depot).length;
  setEvent(`Slot ${t}: ${ntrips} trip(s)` + (ev.length ? ` - ${ev.map((e) => `${e.type} (${e.target}) → ${e.method}`).join("; ")}` : ""), ev.length > 0);
  const vp = vehiclePaths(t), rp = rivalPath(t);
  const frames = Math.min(70, Math.max(1, ...Object.values(vp).map((p) => p.length), rp.length));
  P.anim = { vp, rp, frames };
  P.k = 0;
  renderFleet();
  refreshRisk();
  const tick = () => {
    P.k += 1;
    draw();
    if (P.k < frames) P.animTimer = setTimeout(tick, 28);
    else { P.anim = null; draw(); if (P.playing) P.timer = setTimeout(() => nextSlot(), 450); }
  };
  clearTimeout(P.animTimer);
  tick();
  return true;
}
function play() {
  if (P.playing) { stopPlay(); return; }
  if (!P.day) return;
  if (P.slot >= H() - 1) P.slot = -1;
  P.playing = true;
  $("btnPlay").textContent = "Pause";
  $("slotPill").classList.add("running");
  nextSlot();
}
function stopPlay() {
  P.playing = false;
  clearTimeout(P.timer);
  $("btnPlay").textContent = "Auto-Play";
  $("slotPill").classList.remove("running");
}
function resetDay() { stopPlay(); clearTimeout(P.animTimer); P.anim = null; P.slot = -1; P.mode = "day"; renderFleet(); refreshRisk(); draw(); setEvent("Start of the day: every vehicle at the depot."); }

// ------------------------------------------------------------------ fleet tab
function renderFleet() {
  if (!P.day) return;
  const t = P.slot, D = P.day;
  $("slotText").textContent = t < 0 ? `Slot -/${D.horizon - 1}` : `Slot ${t}/${D.horizon - 1}`;
  const end = t < 0 ? 0 : t >= D.horizon - 1 ? Infinity : slotEnd(t);   // last slot: trips that run past the day count too
  const done = D.parcels.filter((p) => p.done !== null && p.done <= end);
  const onTime = done.filter((p) => p.on_time).length;
  const lateNow = done.length - onTime;
  const failed = t >= D.horizon - 1 ? D.parcels.filter((p) => p.failed).length : 0;
  $("mOnTime").textContent = `${((100 * onTime) / D.parcels.length).toFixed(1)}%`;
  $("mDelivered").textContent = `${done.length} / ${D.parcels.length}`;
  $("mLate").textContent = `${lateNow} / ${failed}`;
  $("mDay").textContent = t >= D.horizon - 1 ? `cost ${D.summary.route_cost}` : "after last slot";
  const broken = brokenBy(t);
  $("vehList").innerHTML = Array.from({ length: D.fleet }, (_, v) => {
    const trips = t < 0 ? [] : tripsIn(t).filter((x) => x.vehicle === v && !x.to_depot);
    const n = trips.reduce((a, x) => a + x.parcels.length, 0);
    const mine = D.trips.filter((x) => x.vehicle === v && !x.to_depot && x.slot <= t).flatMap((x) => x.parcels);
    const dv = D.parcels.filter((p) => mine.includes(p.pid) && p.done !== null && p.done <= end).length;
    const st = broken.has(v) ? ["broken", "broken down"] : n ? ["", `driving: ${n} parcel(s)`] : ["idle", "idle"];
    return `<div class="veh-card" style="border-left-color:${VEH[v % VEH.length]}"><div class="veh-head"><b>V${v}</b>` +
      `<span class="veh-badge ${st[0]}">${st[1]}</span></div>carries ${D.capabilities[v].join(", ")} · condition ${D.vehicle_cond[v]} · delivered ${dv}</div>`;
  }).join("");
  // executed schedule matrix
  let h = `<table class="csp"><tr><th></th>${Array.from({ length: D.horizon }, (_, s) => `<th class="${s === t ? "cur" : ""}">${s}</th>`).join("")}</tr>`;
  for (let v = 0; v < D.fleet; v++) {
    h += `<tr><th>V${v}</th>`;
    for (let s = 0; s < D.horizon; s++) {
      const n = D.trips.filter((x) => x.vehicle === v && x.slot === s && !x.to_depot).reduce((a, x) => a + x.parcels.length, 0);
      const br = brokenBy(s).has(v);
      const col = VEH[v % VEH.length];
      const style = n && !br ? `background:${col}${Math.round(40 + 160 * Math.min(1, n / 7)).toString(16).padStart(2, "0")}` : "";
      h += `<td class="${s === t ? "cur" : ""} ${br ? "broken" : ""}" style="${style}">${n || ""}</td>`;
    }
    h += "</tr>";
  }
  $("cspMatrix").innerHTML = h + "</table>";
  const sched = D.schedule_log.filter((x) => x.from_slot <= Math.max(0, t)).at(-1);
  $("solverTag").textContent = D.config === "C0" ? "round-robin (C0)" : sched ? sched.method : "-";
  const lines = [`day ${D.summary.day}: weather ${D.weather}` + (D.event ? `, public event at (${D.event.center}) slots ${D.event.slots[0]}-${D.event.slots[1]}` : ", no public event")];
  for (const e of D.events.filter((e) => e.slot <= t)) lines.push(`slot ${e.slot}: ${e.type} target ${e.target} → rescheduled with ${e.method}`);
  if (t >= D.horizon - 1) {
    const s = D.summary;
    lines.push(`end of day: on-time ${(100 * s.on_time_rate).toFixed(1)}%, delivered ${s.delivered}/${s.parcels}, cost ${s.route_cost}, interceptions ${s.interceptions}, slips ${s.slips}, replans ${s.replans}`);
  }
  $("eventLog").innerHTML = lines.map((l) => `<div>${l}</div>`).join("");
}

// ------------------------------------------------------------------ risk tab
function dayEvidence() {
  const t = Math.max(0, P.slot);
  const evActive = P.day && P.day.event && P.day.event.slots[0] <= t && t <= P.day.event.slots[1];
  return { weather: P.day ? P.day.weather : "clear", rush: P.d.rush_slots.includes(t), event: !!evActive };
}
function showEvidence() {
  $("tgWeather").textContent = `Weather: ${P.ev.weather}`;
  $("tgWeather").classList.toggle("on", P.ev.weather !== "clear");
  $("tgRush").textContent = `Rush hour: ${P.ev.rush ? "yes" : "no"}`; $("tgRush").classList.toggle("on", P.ev.rush);
  $("tgEvent").textContent = `Public event: ${P.ev.event ? "yes" : "no"}`; $("tgEvent").classList.toggle("on", P.ev.event);
  $("tgVehicle").textContent = `Vehicle: ${P.ev.vehicle || "unknown"}`; $("tgVehicle").classList.toggle("on", P.ev.vehicle === "poor");
}
async function refreshRisk() {
  if ($("chkFollow").checked) Object.assign(P.ev, dayEvidence());
  showEvidence();
  try {
    const t = Math.max(0, P.slot);
    const j = await post("/api/risk", { ...params(), ...P.ev, slot: t, risk_lambda: +$("rLambda").value,
                                        day_event: P.day ? P.day.event : null });
    P.risk = j;
    $("rDelay").textContent = j.p_delay.toFixed(4);
    $("rBar").style.width = `${Math.min(100, 100 * j.p_delay)}%`;
    $("rCong").textContent = j.p_congestion.toFixed(4);
    $("rMult").textContent = `${j.multiplier.toFixed(3)}×`;
    const high = j.p_delay > 0.35;
    $("weather").className = "overlay" + (high ? " high" : "");
    $("weather").innerHTML = `<strong>Weather:</strong> ${P.ev.weather}${P.ev.rush ? ", rush hour" : ""}${P.ev.event ? ", public event" : ""}<br/>` +
      `P(delay) = ${j.p_delay.toFixed(3)} | factor ${j.multiplier.toFixed(2)}×`;
    if ($("chkRisk").checked) draw();
  } catch (e) {
    setEvent(e.message, true);
  }
}

// ------------------------------------------------------------------ rival tab
async function playGame() {
  clearTimeout(P.gameTimer);
  stopPlay();
  setEvent("Playing one Task 1 encounter ...");
  try {
    const j = await post("/api/rival", { ...params(), depth: +$("gDepth").value, r_depth: +$("gRDepth").value,
      slip: +$("gSlip").value, kind: $("gKind").value, seed: +$("gSeed").value });
    P.game = j; P.gameK = 0; P.mode = "rival";
    $("gNodes").innerHTML = "<tr><th>depth</th><th>Minimax nodes</th><th>Alpha-Beta nodes</th><th>pruned</th><th>same value</th></tr>" +
      j.nodes.map((r) => `<tr><td>${r.depth}</td><td>${r.minimax.toLocaleString()}</td><td>${r.alphabeta.toLocaleString()}</td><td>${r.pruned_pct}%</td><td>${r.same_value ? "yes" : "no"}</td></tr>`).join("");
    $("gOutcome").textContent = "-"; $("gMoves").textContent = "-";
    const tick = () => {
      draw();
      if (P.gameK < j.trace.length - 1) { P.gameK += 1; P.gameTimer = setTimeout(tick, (+$("gTimer").value || 0.3) * 1000); }
      else {
        $("gOutcome").textContent = j.outcome;
        $("gOutcome").className = "m-val " + (j.outcome === "win" ? "good" : j.outcome === "loss" ? "bad" : "");
        $("gMoves").textContent = `${j.moves} / ${j.slips} / ${j.replans}`;
        setEvent(`Encounter (${j.kind}, vehicle depth ${j.depth}, rival depth ${j.r_depth}, slip ${j.slip}): ${j.outcome} after ${j.moves} moves; weights ${j.weights}.`);
      }
    };
    tick();
  } catch (e) {
    setEvent(e.message, true);
  }
}

// ------------------------------------------------------------------ dispatcher tab
// Everything written into the log is escaped: user text and model output are never treated as HTML.
function esc(s) {
  return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
}
async function send(text) {
  text = text || $("dispatchInput").value;
  if (text === "") return;   // a blank-but-not-empty request still goes to the server to show the guard
  const box = $("dispatchLog");
  const add = (s, cls = "") => { box.innerHTML += cls ? `<span class="${cls}">${esc(s)}</span>\n` : `${esc(s)}\n`; };
  add(`YOU: ${text}`, "you");
  $("dispatchInput").value = "";
  try {
    const j = await post("/api/dispatch", { ...params(), text });
    for (const g of j.guards) add(`  GUARD ${g.stage}/${g.rule}: ${g.detail}`, g.stage === "input" && j.blocked ? "bad" : "guard");
    for (const c of j.calls) {
      add(`  tool ${c.tool}(${JSON.stringify(c.args)})`);
      if (c.issues && c.issues.length) add(`  REJECTED: ${c.issues.join("; ")}`, "bad");
      else if (c.result) add(`  → ${JSON.stringify(c.result)}`);
    }
    if (!j.calls.length) add("  (no tool called)");
    add(`TOWER [${j.backend}]: ${j.answer}`);
    box.innerHTML += "\n";
  } catch (e) {
    add(`error: ${e.message}`, "bad");
  }
  box.scrollTop = box.scrollHeight;
}

// ------------------------------------------------------------------ drawing
function view() {
  const n = P.city.n;
  if (P.mode === "rival" && P.game) {
    const [r, c] = P.game.start, w = 15;
    const r0 = Math.max(0, Math.min(n - w, r - 7)), c0 = Math.max(0, Math.min(n - w, c - 7));
    return { r0, c0, w };
  }
  return { r0: 0, c0: 0, w: n };
}
function geom() {
  const cv = $("map"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, Hh = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(Hh * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(Hh * dpr); }
  const v = view();
  const cs = Math.floor(Math.min(W - 40, Hh - 30) / v.w);
  return { cv, dpr, cs, ox: Math.floor((W - cs * v.w) / 2) + 8, oy: Math.floor((Hh - cs * v.w) / 2) + 6, ...v };
}

function draw() {
  if (!P.city) return;
  const G = geom(), { cv, dpr, cs, ox, oy, r0, c0, w } = G;
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
  const X = (c) => ox + (c - c0) * cs + cs / 2, Y = (r) => oy + (r - r0) * cs + cs / 2;
  const inView = (r, c) => r >= r0 && r < r0 + w && c >= c0 && c < c0 + w;
  const grid = P.city.grid;
  const showRisk = $("chkRisk").checked && P.risk && P.mode === "day";
  for (let r = r0; r < r0 + w; r++) for (let c = c0; c < c0 + w; c++) {
    let col = TERRAIN[grid[r][c]];
    if (showRisk && grid[r][c] >= 0) {
      const p = P.risk.map[r][c] || 0;
      col = `rgba(${Math.round(60 + 195 * Math.min(1, p * 1.6))},${Math.round(70 - 50 * Math.min(1, p * 1.6))},${Math.round(80 - 60 * Math.min(1, p * 1.6))},1)`;
    }
    g.fillStyle = col;
    g.fillRect(ox + (c - c0) * cs, oy + (r - r0) * cs, cs - 1, cs - 1);
  }
  g.fillStyle = "#6f7280"; g.font = `${Math.max(9, Math.min(13, cs * 0.45))}px Consolas, monospace`; g.textAlign = "center";
  const stepTick = w > 20 ? 5 : 1;
  for (let k = 0; k < w; k++) if ((k + (stepTick === 5 ? c0 : 0)) % stepTick === 0) g.fillText(c0 + k, X(c0 + k), oy - 4);
  g.textAlign = "right";
  for (let k = 0; k < w; k++) if ((k + (stepTick === 5 ? r0 : 0)) % stepTick === 0) g.fillText(r0 + k, ox - 4, Y(r0 + k) + 4);
  g.textAlign = "center";
  if ($("chkOneway").checked && !showRisk) {
    g.fillStyle = "rgba(176,124,240,0.8)";
    const arrow = (x, y, dx, dy) => {
      const s = cs * 0.3;
      g.beginPath(); g.moveTo(x + dx * s, y + dy * s);
      g.lineTo(x - dx * s + dy * s * 0.8, y - dy * s + dx * s * 0.8); g.lineTo(x - dx * s - dy * s * 0.8, y - dy * s - dx * s * 0.8); g.fill();
    };
    const gap = w > 20 ? 6 : 2;
    for (const [r, d] of Object.entries(P.city.oneway_rows)) for (let c = 2; c < P.city.n; c += gap) if (inView(+r, c) && grid[r][c] >= 0) arrow(X(c), Y(+r), d, 0);
    for (const [c, d] of Object.entries(P.city.oneway_cols)) for (let r = 2; r < P.city.n; r += gap) if (inView(r, +c) && grid[r][c] >= 0) arrow(X(+c), Y(r), 0, d);
  }
  for (const [r, c] of P.city.tolls) if (inView(r, c)) {
    g.fillStyle = "#f5c518"; g.fillRect(X(c) - cs * 0.2, Y(r) - cs * 0.2, cs * 0.4, cs * 0.4);
  }
  const line = (cells, color, width, dash = []) => {
    if (!cells || cells.length < 2) return;
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.lineJoin = "round"; g.lineCap = "round";
    g.beginPath();
    cells.forEach(([r, c], i) => {
      const jump = i && Math.abs(r - cells[i - 1][0]) + Math.abs(c - cells[i - 1][1]) > 1;   // relocated: no line across
      (i && !jump) ? g.lineTo(X(c), Y(r)) : g.moveTo(X(c), Y(r));
    });
    g.stroke(); g.setLineDash([]);
  };
  const dot = (r, c, color, size, ring = "#111") => {
    g.beginPath(); g.arc(X(c), Y(r), cs * size, 0, Math.PI * 2); g.fillStyle = color; g.fill(); g.strokeStyle = ring; g.lineWidth = 2; g.stroke();
  };
  const depot = () => {
    const [sr, sc] = P.city.start;
    if (!inView(sr, sc)) return;
    g.fillStyle = "#f2a31b"; g.fillRect(X(sc) - cs * 0.45, Y(sr) - cs * 0.45, cs * 0.9, cs * 0.9);
    g.fillStyle = "#121317"; g.font = `bold ${Math.max(9, cs * 0.55)}px Segoe UI`; g.textBaseline = "middle"; g.fillText("D", X(sc), Y(sr) + 1); g.textBaseline = "alphabetic";
  };

  $("weather").style.display = P.mode === "rival" ? "none" : "";
  if (P.mode === "rival" && P.game) {
    const tr = P.game.trace.slice(0, P.gameK + 1);
    const [gr, gc] = P.game.goal;
    g.fillStyle = "rgba(22,182,127,0.35)"; g.fillRect(X(gc) - cs * 0.5, Y(gr) - cs * 0.5, cs, cs);
    g.strokeStyle = "#16b67f"; g.lineWidth = 2; g.strokeRect(X(gc) - cs * 0.5, Y(gr) - cs * 0.5, cs, cs);
    line(tr.map((x) => x[0]), "#ff7a1a", cs * 0.14);
    line(tr.map((x) => x[1]), "#ea4b4b", cs * 0.1, [cs * 0.25, cs * 0.2]);
    const [v, r] = tr.at(-1);
    dot(v[0], v[1], "#ff7a1a", 0.32);
    g.beginPath(); g.arc(X(r[1]), Y(r[0]), cs * 0.42, 0, Math.PI * 2);
    g.strokeStyle = "#ea4b4b"; g.lineWidth = 4; g.stroke();          // rival drawn on top as a ring
    g.fillStyle = "rgba(234,75,75,0.35)"; g.fill();
    depot();
    return;
  }
  // road closures and the public event
  if (P.day) {
    const t = Math.max(P.slot, -1);
    for (const e of P.day.events) if (e.type === "road_closure" && e.slot <= t) {
      for (const [r, c] of P.city.segments[e.target] || []) {
        g.strokeStyle = "#ff6a00"; g.lineWidth = 2.5; const s = cs * 0.32;
        g.beginPath(); g.moveTo(X(c) - s, Y(r) - s); g.lineTo(X(c) + s, Y(r) + s); g.moveTo(X(c) + s, Y(r) - s); g.lineTo(X(c) - s, Y(r) + s); g.stroke();
      }
    }
    const ev = P.day.event;
    if (ev && t >= ev.slots[0] && t <= ev.slots[1]) {
      g.strokeStyle = "#c08cff"; g.lineWidth = 2; g.setLineDash([5, 4]);
      g.beginPath(); g.arc(X(ev.center[1]), Y(ev.center[0]), cs * (ev.radius + 0.5), 0, Math.PI * 2); g.stroke(); g.setLineDash([]);
    }
  }
  depot();
  if (!P.day) return;
  const t = P.slot;
  // parcel destinations of the current slot's trips
  if (t >= 0) {
    for (const tr of tripsIn(t)) if (!tr.to_depot) for (const pid of tr.parcels) {
      const p = P.day.parcels[pid];
      const [r, c] = p.dest;
      g.fillStyle = VEH[tr.vehicle % VEH.length]; g.strokeStyle = "#111"; g.lineWidth = 1;
      g.beginPath(); g.moveTo(X(c), Y(r) + cs * 0.32); g.lineTo(X(c) - cs * 0.3, Y(r) - cs * 0.25); g.lineTo(X(c) + cs * 0.3, Y(r) - cs * 0.25); g.closePath(); g.fill(); g.stroke();
    }
  }
  const broken = brokenBy(t);
  const frac = P.anim ? P.k / P.anim.frames : 1;
  if (t >= 0) {
    const vp = vehiclePaths(t);
    for (const [v, path] of Object.entries(vp)) {
      const upto = Math.max(1, Math.round(frac * (path.length - 1)) + 1);
      line(path, VEH[v % VEH.length] + "55", cs * 0.1);
      line(path.slice(0, upto), VEH[v % VEH.length], cs * 0.16);
    }
    if ($("chkRival").checked) {
      const rp = rivalPath(t);
      const upto = Math.max(1, Math.round(frac * (rp.length - 1)) + 1);
      line(rp.slice(0, upto), "#ea4b4b", cs * 0.08, [cs * 0.25, cs * 0.2]);
    }
  }
  for (let v = 0; v < P.day.fleet; v++) {
    let pos = t < 0 ? P.city.start : lastPos(v, t);
    if (P.anim && P.anim.vp[v]) { const p = P.anim.vp[v]; pos = p[Math.min(p.length - 1, Math.round(frac * (p.length - 1)))]; }
    const off = (v - (P.day.fleet - 1) / 2) * 0.12;
    g.save(); g.translate(off * cs, off * cs);
    dot(pos[0], pos[1], broken.has(v) ? "#555" : VEH[v % VEH.length], 0.33, broken.has(v) ? "#ea4b4b" : "#111");
    g.restore();
  }
  let rv = t < 0 ? null : rivalAt(t);
  if (P.anim && P.anim.rp.length) rv = P.anim.rp[Math.min(P.anim.rp.length - 1, Math.round(frac * (P.anim.rp.length - 1)))];
  if (rv && $("chkRival").checked) {
    dot(rv[0], rv[1], "#ea4b4b", 0.36, "#fff");
  }
}

function cellAt(ev) {
  if (!P.city) return null;
  const { cs, ox, oy, r0, c0, w } = geom();
  const rect = $("map").getBoundingClientRect();
  const c = Math.floor((ev.clientX - rect.left - ox) / cs) + c0, r = Math.floor((ev.clientY - rect.top - oy) / cs) + r0;
  return r >= r0 && r < r0 + w && c >= c0 && c < c0 + w ? [r, c] : null;
}

// ------------------------------------------------------------------ wiring
function bind() {
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + b.dataset.tab));
    if (b.dataset.tab !== "rival" && P.mode === "rival") { P.mode = "day"; clearTimeout(P.gameTimer); draw(); }
  }));
  $("btnStep").onclick = () => { stopPlay(); nextSlot(); };
  $("btnPlay").onclick = play;
  $("btnReset").onclick = resetDay;
  $("config").onchange = runDay;
  $("day").onchange = runDay;
  $("btnApply").onclick = runDay;
  $("btnAddDis").onclick = () => disRow({ slot: 3, type: "rush_parcel", target: 3 });
  $("btnDefaults").onclick = () => { fillPanel(P.d.panel); runDay(); };
  ["chkRisk", "chkRival", "chkOneway"].forEach((id) => ($(id).onchange = () => { if (id === "chkRisk") refreshRisk(); draw(); }));
  $("rLambda").oninput = () => { $("vLambda").textContent = (+$("rLambda").value).toFixed(2); };
  $("rLambda").onchange = refreshRisk;
  $("chkFollow").onchange = refreshRisk;
  const flip = (fn) => () => { $("chkFollow").checked = false; fn(); refreshRisk(); };
  $("tgWeather").onclick = flip(() => { const w = ["clear", "rain", "storm"]; P.ev.weather = w[(w.indexOf(P.ev.weather) + 1) % 3]; });
  $("tgRush").onclick = flip(() => { P.ev.rush = !P.ev.rush; });
  $("tgEvent").onclick = flip(() => { P.ev.event = !P.ev.event; });
  $("tgVehicle").onclick = flip(() => { const v = [null, "good", "poor"]; P.ev.vehicle = v[(v.indexOf(P.ev.vehicle) + 1) % 3]; });
  $("gSlip").oninput = () => { $("vGSlip").textContent = (+$("gSlip").value).toFixed(2); };
  $("btnGame").onclick = playGame;
  $("btnGameNext").onclick = () => { $("gSeed").value = +$("gSeed").value + 1; playGame(); };
  document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => send(c.textContent)));
  $("btnSend").onclick = () => send();
  $("dispatchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") send(); });
  $("map").addEventListener("mousemove", (ev) => {
    const p = cellAt(ev);
    if (!p) { $("hover").textContent = "hover a cell"; return; }
    const t = P.city.grid[p[0]][p[1]];
    const risk = P.risk && P.risk.map[p[0]][p[1]] !== null ? `, P(delay) ${P.risk.map[p[0]][p[1]]}` : "";
    $("hover").textContent = `(${p[0]},${p[1]}) ${TERRAIN_NAME[t]}${t >= 0 ? " " + P.city.terrain[TERRAIN_NAME[t]] : ""}${risk}`;
  });
  new ResizeObserver(() => draw()).observe(document.querySelector(".canvas-wrap"));
}

async function init() {
  bind();
  const d = await (await fetch("/api/defaults")).json();
  P.d = d; P.city = d.city;
  $("stamp").textContent = d.stamp;
  $("instBadge").textContent = `Instance ${d.instance.instance_id}`;
  document.title = `Smart City Delivery Control Tower - instance ${d.instance.instance_id}`;
  fillPanel(d.panel);
  $("gRDepth").value = d.instance.adversary_search_depth;
  $("gSlip").value = d.instance.slip_probability; $("vGSlip").textContent = (+d.instance.slip_probability).toFixed(2);
  $("gKind").value = d.instance.adversary;
  $("dispatchLog").textContent = `Dispatcher backend: ${d.llm === "claude" ? "Claude (your own credentials)" : "offline keyword rules (start with --llm claude for the LLM)"}\n` +
    "Tools: plan_route, simulate, reschedule, query_risk. Invalid or invented arguments are rejected before anything runs.\nGuardrails: input (length, prompt injection, secrets, personal data, scope), tool calls (budget, one simulate, no repeats, reschedule only with stated numbers), output (numbers must come from tool results).\n\n";
  draw();
  await runDay();
}

init();
