"""Control-tower dashboard (tkinter + matplotlib): map, routes, schedule, risk values, rival and dispatcher.

    python dashboard.py                      # interactive
    python dashboard.py --screenshot shot.png  # opens, runs a demo day, saves a screenshot, closes
"""
import argparse
import json
import sys

import numpy as np

from core import STAMP_LONG, load_project, road_segments
from viz import draw_city

COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]


def draw_map(ax, city, sim, slot, risk=None, show_risk=False):
    P = None
    if show_risk and risk is not None and sim is not None:
        P = risk.risk_map(sim.city, sim.day.weather, slot, sim.day.event)
    draw_city(ax, sim.city if sim else city, show_oneway=not show_risk, risk=P,
              title=(f"Slot {slot}: routes, rival" + (" and P(delay)" if show_risk else "")))
    if sim is None:
        return
    for tr in sim.trips_log:
        if tr["slot"] != slot:
            continue
        a = np.array(tr["path"])
        col = COLORS[tr["vehicle"] % len(COLORS)]
        ax.plot(a[:, 1], a[:, 0], color=col, lw=1.6, ls="--" if tr["to_depot"] else "-",
                label=None if tr["to_depot"] else f"vehicle {tr['vehicle']}")
        rv = np.array(tr["rival"])
        ax.plot(rv[:, 1], rv[:, 0], color="black", lw=1.0, alpha=0.6)
        ax.scatter([rv[-1, 1]], [rv[-1, 0]], marker="X", s=90, c="black", zorder=7)
        for pid in tr["parcels"]:
            r, c = sim.parcels[pid].dest
            ax.scatter([c], [r], marker="v", s=30, c=col, edgecolors="k", linewidths=0.3, zorder=6)
    for e in sim.events:
        if e["type"] == "road_closure" and e["slot"] <= slot:
            seg = np.array(road_segments(sim.city0)[e["target"]])
            ax.scatter(seg[:, 1], seg[:, 0], marker="x", s=40, c="red", zorder=7, label="closed road")
    if sim.day.event and sim.day.event["slots"][0] <= slot <= sim.day.event["slots"][1]:
        er, ec = sim.day.event["center"]
        ax.add_patch(__import__("matplotlib").patches.Circle((ec, er), sim.day.event["radius"], fill=False,
                                                             ec="purple", lw=1.5, ls=":"))
    h, l = ax.get_legend_handles_labels()
    if h:
        ax.legend(fontsize=6, loc="lower left")


def schedule_lines(sim, slot=None):
    rows = []
    for tr in sim.trips_log:
        if tr["to_depot"] or (slot is not None and tr["slot"] != slot):
            continue
        late = sum(1 for p in tr["parcels"] if p in sim.done and not sim.done[p][1])
        rows.append((tr["slot"], tr["vehicle"], len(tr["parcels"]), round(tr["start"]), round(tr["end"]), late))
    return rows


def render_static(path, city, ext, risk, sim, out, slot, dispatcher_log):
    """Same panels as the interactive dashboard, saved as one image for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], height_ratios=[1, 0.62])
    ax1 = fig.add_subplot(gs[:, 0])
    draw_map(ax1, city, sim, slot)
    ax2 = fig.add_subplot(gs[0, 1])
    draw_map(ax2, city, sim, slot, risk, show_risk=True)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    rows = schedule_lines(sim)
    ax3.set_title("Schedule (trips executed)", fontsize=9)
    txt = "slot veh parcels start  end late\n" + "\n".join(f"{a:>4} {b:>3} {c:>7} {d:>5} {e:>5} {f:>4}"
                                                         for a, b, c, d, e, f in rows[:26])
    ax3.text(0, 1, txt, family="monospace", fontsize=7, va="top")
    ax4 = fig.add_subplot(gs[1, 1:])
    ax4.axis("off")
    ev = "\n".join(f"slot {e['slot']}: {e['type']} target {e['target']} -> rescheduled with "
                   f"{e['reschedule']['method']}" for e in sim.events)
    met = (f"Day {out['day']}  config {out['config']}  weather {out['weather']}   on-time {out['on_time_rate']:.0%}   "
           f"route cost {out['route_cost']:.0f}   interceptions {out['interceptions']}   replans {out['replans']}")
    disp = "\n".join(dispatcher_log[-6:])
    ax4.text(0, 1, met + "\n\nDisruptions:\n" + ev + "\n\nDispatcher:\n" + disp, fontsize=8, va="top",
             family="monospace", wrap=True)
    fig.suptitle("Smart City Delivery Control Tower - dashboard", fontsize=12)
    fig.text(0.5, 0.005, STAMP_LONG, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--llm", default="auto", choices=["auto", "claude", "offline"])
    a = ap.parse_args()
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    import tkinter as tk
    from tkinter import ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    from dispatcher import ControlTowerTools, dispatch, make_backend, tool_specs
    from risk import RiskModel
    from simulation import reschedule_after, run_day

    inst, city, ext = load_project()
    risk = RiskModel(5000)
    state = {"sim": None, "out": None}
    root = tk.Tk()
    root.title("Smart City Delivery Control Tower")
    root.geometry("1500x900")
    tk.Label(root, text=STAMP_LONG, font=("Segoe UI", 11, "bold"), fg="#202060").pack(side="top", fill="x")
    bar = tk.Frame(root)
    bar.pack(side="top", fill="x", padx=6, pady=4)
    day_var = tk.IntVar(value=0)
    cfg_var = tk.StringVar(value="C2")
    dis_var = tk.BooleanVar(value=True)
    risk_var = tk.BooleanVar(value=False)
    tk.Label(bar, text="Day").pack(side="left")
    tk.Spinbox(bar, from_=0, to=364, width=4, textvariable=day_var).pack(side="left")
    tk.Label(bar, text="  Config").pack(side="left")
    ttk.Combobox(bar, values=["C0", "C1", "C2"], width=4, textvariable=cfg_var, state="readonly").pack(side="left")
    tk.Checkbutton(bar, text="disruptions", variable=dis_var).pack(side="left", padx=6)
    tk.Checkbutton(bar, text="show risk", variable=risk_var, command=lambda: redraw()).pack(side="left")
    status = tk.Label(bar, text="press 'Run day'", anchor="w")

    body = tk.PanedWindow(root, orient="horizontal")
    body.pack(fill="both", expand=True)
    fig = Figure(figsize=(8, 8))
    ax = fig.add_subplot(111)
    fig.text(0.5, 0.005, STAMP_LONG, ha="center", fontsize=8)
    canvas = FigureCanvasTkAgg(fig, master=body)
    body.add(canvas.get_tk_widget(), minsize=700)
    right = ttk.Notebook(body)
    body.add(right, minsize=500)
    tab_s = tk.Frame(right)
    tab_r = tk.Frame(right)
    tab_d = tk.Frame(right)
    right.add(tab_s, text="Schedule")
    right.add(tab_r, text="Risk & events")
    right.add(tab_d, text="Dispatcher")
    tree = ttk.Treeview(tab_s, columns=("slot", "veh", "parcels", "start", "end", "late"), show="headings", height=30)
    for c in ("slot", "veh", "parcels", "start", "end", "late"):
        tree.heading(c, text=c)
        tree.column(c, width=70, anchor="center")
    tree.pack(fill="both", expand=True)
    info = tk.Text(tab_r, height=30, font=("Consolas", 9))
    info.pack(fill="both", expand=True)
    dlog = tk.Text(tab_d, height=26, font=("Consolas", 9), wrap="word")
    dlog.pack(fill="both", expand=True)
    entry = tk.Entry(tab_d, font=("Segoe UI", 10))
    entry.pack(fill="x", padx=4, pady=4)
    slot_var = tk.IntVar(value=0)
    scale = tk.Scale(root, from_=0, to=ext["horizon_slots"] - 1, orient="horizontal", label="time slot",
                     variable=slot_var, command=lambda _v: redraw())
    scale.pack(side="bottom", fill="x")

    tools = ControlTowerTools(city, ext, risk, run_day_fn=lambda d, c: run_day(d, c, city, ext, risk),
                              reschedule_fn=lambda e, t, s: reschedule_after(e, t, s, city, ext))
    specs = tool_specs(len(city.stops), ext["horizon_slots"], ext["fleet_size"])
    backend = make_backend(a.llm, city, ext)
    disp_lines = [f"[backend: {backend.name}]"]
    dlog.insert("end", disp_lines[0] + "\n")

    def redraw():
        ax.clear()
        draw_map(ax, city, state["sim"], slot_var.get(), risk, show_risk=risk_var.get())
        canvas.draw_idle()

    def run():
        e = dict(ext)
        if not dis_var.get():
            e["disruptions"] = []
        status.config(text="running...")
        root.update()
        out, sim = run_day(day_var.get(), cfg_var.get(), city, e, risk, record=True)
        state["sim"], state["out"] = sim, out
        tree.delete(*tree.get_children())
        for row in schedule_lines(sim):
            tree.insert("", "end", values=row)
        info.delete("1.0", "end")
        info.insert("end", json.dumps(out, indent=1) + "\n\nEvents:\n")
        for ev in sim.events:
            info.insert("end", f" slot {ev['slot']}: {ev['type']} ({ev['target']}) -> {ev['reschedule']}\n")
        info.insert("end", "\nP(delay) by region now (slot %d, %s):\n" % (slot_var.get(), sim.day.weather))
        for reg in ("north", "south", "east", "west", "center", "depot"):
            r = tools.execute("query_risk", {"region": reg, "slot": slot_var.get(), "weather": sim.day.weather})
            info.insert("end", f"  {reg:7s} {r['mean_p_delay']:.3f}\n")
        status.config(text=f"on-time {out['on_time_rate']:.0%}, cost {out['route_cost']:.0f}, "
                           f"interceptions {out['interceptions']}")
        redraw()

    def send(_e=None, text=None):
        req = text or entry.get().strip()
        if not req:
            return
        res = dispatch(req, backend, tools, specs)
        log, ans = res["calls"], res["answer"]
        dlog.insert("end", f"\nYOU: {res['request']}\n")
        for g in res["guards"]:
            dlog.insert("end", f"  GUARD {g['stage']}/{g['rule']}: {g['detail']}\n")
        for c in log:
            dlog.insert("end", f"  tool {c['tool']} {json.dumps(c['args'])}"
                               f"{'  REJECTED: ' + '; '.join(c['issues']) if c['issues'] else ''}\n")
            disp_lines.append(f"> {req}\n  {c['tool']}({json.dumps(c['args'])}) -> "
                              f"{json.dumps(c.get('result', c['issues']))[:110]}")
        dlog.insert("end", f"TOWER: {ans}\n")
        entry.delete(0, "end")

    entry.bind("<Return>", send)
    tk.Button(bar, text="Run day", command=run).pack(side="left", padx=8)
    tk.Button(tab_d, text="Send", command=send).pack(anchor="e", padx=4)
    status.pack(side="left", padx=10)
    redraw()

    if a.screenshot:
        def demo():
            slot_var.set(7)
            run()
            right.select(tab_d)
            send(text="Is the east corridor risky now in the rain?")
            send(text="Deliver stop 2 first, then the rest.")
            root.update()
            root.after(1500, shot)

        def shot():
            root.update()
            img = capture_window(root)
            if img is None:
                print("screenshot skipped: window capture is only implemented on Windows")
            else:
                img.save(a.screenshot)
            root.destroy()
        root.after(800, demo)
    root.mainloop()


def capture_window(root):
    """Copy the pixels of this Tk window only (Win32 PrintWindow), never the rest of the screen,
    so other windows, notifications or the task switcher cannot end up in the picture."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    from PIL import Image
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    hdc_win = user32.GetDC(hwnd)
    hdc = gdi32.CreateCompatibleDC(hdc_win)
    bmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    old = gdi32.SelectObject(hdc, bmp)
    user32.PrintWindow(hwnd, hdc, 3)          # PW_CLIENTONLY | PW_RENDERFULLCONTENT

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                    ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                    ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                    ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                    ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]
    bi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(hdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    gdi32.SelectObject(hdc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(hdc)
    user32.ReleaseDC(hwnd, hdc_win)
    return Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1)


if __name__ == "__main__":
    sys.exit(main())
