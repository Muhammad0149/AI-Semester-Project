"""Plotting helpers. Every figure carries the identification stamp."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from city import STAMP_LONG

TERRAIN_COLORS = ["#1f1f1f", "#d9d9d9", "#a8d08d", "#b08d57", "#7fb3e0"]  # blocked, road, grass, mud, ford
CMAP = ListedColormap(TERRAIN_COLORS)


def stamp_fig(fig, y=0.005):
    fig.text(0.5, y, STAMP_LONG, ha="center", va="bottom", fontsize=8, color="#333333")


def draw_city(ax, city, show_oneway=True, show_tolls=True, risk=None, title=None):
    g = city.grid + 1  # -1 -> 0 (blocked)
    if risk is not None:
        ax.imshow(np.where(g == 0, np.nan, risk), cmap="Reds", vmin=0, vmax=max(0.01, np.nanmax(risk)),
                  interpolation="nearest")
        ax.imshow(np.ma.masked_where(g != 0, g), cmap=ListedColormap(["#1f1f1f"]), interpolation="nearest")
    else:
        ax.imshow(g, cmap=CMAP, vmin=0, vmax=4, interpolation="nearest")
    n = city.n
    if show_oneway:
        for r, d in city.oneway_rows.items():
            for c in range(2, n, 6):
                ax.annotate("", xy=(c + 0.9 * d, r), xytext=(c, r),
                            arrowprops=dict(arrowstyle="-|>", color="#6a3d9a", lw=0.8, alpha=0.75))
        for c, d in city.oneway_cols.items():
            for r in range(2, n, 6):
                ax.annotate("", xy=(c, r + 0.9 * d), xytext=(c, r),
                            arrowprops=dict(arrowstyle="-|>", color="#e7298a", lw=0.8, alpha=0.75))
    if show_tolls and city.tolls:
        tr = np.array(list(city.tolls.keys()))
        ax.scatter(tr[:, 1], tr[:, 0], marker="s", s=22, c="#ffd700", edgecolors="k", linewidths=0.4, zorder=3)
    ax.scatter([city.start[1]], [city.start[0]], marker="*", s=220, c="#d62728", edgecolors="k", zorder=5)
    for i, (r, c) in enumerate(city.stops):
        ax.scatter([c], [r], marker="o", s=110, c="white", edgecolors="k", zorder=5)
        ax.text(c, r, str(i), ha="center", va="center", fontsize=7, zorder=6, clip_on=True)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(0, n, 5))
    ax.set_yticks(range(0, n, 5))
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=9)


def draw_route(ax, cells, color, label, lw=2.0, offset=0.0, ls="-"):
    if not cells:
        return
    a = np.array(cells, dtype=float) + offset
    ax.plot(a[:, 1], a[:, 0], color=color, lw=lw, label=label, ls=ls, alpha=0.9, zorder=4)


def legend_items():
    return [Patch(color=TERRAIN_COLORS[1], label="road"), Patch(color=TERRAIN_COLORS[2], label="grass"),
            Patch(color=TERRAIN_COLORS[3], label="mud"), Patch(color=TERRAIN_COLORS[4], label="ford"),
            Patch(color=TERRAIN_COLORS[0], label="blocked"),
            Line2D([], [], marker="s", ls="", color="#ffd700", markeredgecolor="k", label="toll gate"),
            Line2D([], [], marker="*", ls="", color="#d62728", markersize=10, label="depot"),
            Line2D([], [], color="#6a3d9a", label="one-way row"), Line2D([], [], color="#e7298a", label="one-way col")]


def save(fig, path):
    stamp_fig(fig)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
