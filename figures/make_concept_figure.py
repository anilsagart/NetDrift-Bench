#!/usr/bin/env python3
"""NetDrift-Bench graphical abstract (Fig. 0).
Palette: dataviz-validated categorical hues (blue/orange/purple), CVD-checked.
All numbers from full-run scorecards in netdrift/results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path

SURF, INK, INK2, INK3 = "#fcfcfb", "#1a1a19", "#52514e", "#898781"
GRID, PANEL = "#e1e0d9", "#f4f4f2"
T_C, X_C, E_C = "#2a78d6", "#eb6834", "#4a3aa7"
mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF})

fig, ax = plt.subplots(figsize=(14, 9.6))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 140); ax.set_ylim(0, 97); ax.axis("off")
ax.set_facecolor(SURF)

def box(x, y, w, h, fc=PANEL, ec=GRID, lw=1.0, r=1.4, z=2, alpha=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))

def txt(x, y, s, size=9, c=INK, w="normal", ha="left", va="center", z=5, style="normal"):
    ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, style=style)

def arrow(x1, y1, x2, y2, c=INK3, lw=1.6, z=3, style="-|>", ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
                                 color=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0))

# ───────────────────────── TITLE ─────────────────────────
txt(4, 93.4, "NetDrift-Bench: one model, one scorecard, three shifts", 19, INK, "bold")
txt(4, 89.4, "A benchmark that measures what deployment demands — generalization across time, network, and measurement pipeline",
    10.5, INK2)

# ───────────────────────── BAND 1: THE MECHANISM ─────────────────────────
txt(4, 85.0, "①  BETWEEN TRAINING AND DEPLOYMENT, EXACTLY THREE THINGS CAN CHANGE", 11, INK, "bold")

box(4, 58.5, 132, 23.0, fc="#ffffff", ec=GRID)
py = 70.6
stages = [("real\ntraffic", 14), ("flow\nexporter", 40), ("flow\nfeatures", 66), ("ML\nmodel", 92), ("score", 118)]
for i, (label, cx) in enumerate(stages):
    fc = "#e8f0fb" if i in (0, 1) else "#f0efec"
    ec = T_C if i == 0 else (E_C if i == 1 else GRID)
    box(cx - 9.5, py - 4.2, 19, 8.4, fc=fc, ec=ec, lw=1.6 if i < 2 else 1.0, r=1.2, z=4)
    txt(cx, py, label, 10, INK, "bold", ha="center", z=6)
    if i < len(stages) - 1:
        arrow(cx + 10.5, py, stages[i + 1][1] - 10.5, py)

# the three change-points
txt(14, 63.9, "WHEN?", 9.5, T_C, "bold", ha="center")
txt(14, 61.5, "captured later", 8.3, INK2, ha="center")
arrow(14, 65.0, 14, 66.2, c=T_C, lw=1.4, ms=7)

txt(14, 80.1, "WHERE?", 9.5, X_C, "bold", ha="center")
txt(14, 77.9, "another network", 8.3, INK2, ha="center")
arrow(14, 76.9, 14, 75.4, c=X_C, lw=1.4, ms=7)

txt(40, 63.9, "HOW MEASURED?", 9.5, E_C, "bold", ha="center")
txt(40, 61.5, "another exporter   ★ never benchmarked before", 8.3, INK2, ha="center")
arrow(40, 65.0, 40, 66.2, c=E_C, lw=1.4, ms=7)

txt(118, 62.4, "the field measures\nonly this box", 8.3, INK3, ha="center", style="italic")

# ───────────────────────── BAND 2: THE THREE AXES ─────────────────────────
txt(4, 54.6, "②  SO WE CUT THE EVALUATION THREE WAYS — AND EVERY MODEL FALLS OVER", 11, INK, "bold")

def axis_card(x, color, tag, title, held, changed, hi, lo, delta, note, star=False):
    w, h = 42.5, 27.5
    y = 23.5
    box(x, y, w, h, fc="#ffffff", ec=color, lw=1.8)
    box(x, y + h - 5.2, w, 5.2, fc=color, ec=color, lw=1.8)
    txt(x + 2.2, y + h - 2.6, f"{tag}   {title}", 11, "#ffffff", "bold")
    if star:
        txt(x + w - 2.2, y + h - 2.6, "NEW", 9, "#ffffff", "bold", ha="right")
    txt(x + 2.2, y + h - 8.0, f"held constant:  {held}", 8.6, INK2)
    txt(x + 2.2, y + h - 11.0, f"changed:  {changed}", 8.6, INK, "bold")

    # mini dumbbell
    bx0, bx1, by = x + 4.5, x + w - 9.5, y + h - 16.6
    ax.plot([bx0, bx1], [by, by], color=GRID, lw=1.0, zorder=3)
    sx = bx0 + (bx1 - bx0) * lo
    ex = bx0 + (bx1 - bx0) * hi
    ax.plot([sx, ex], [by, by], color=color, lw=3.0, zorder=4, solid_capstyle="round")
    ax.add_patch(Circle((ex, by), 0.85, fc=color, ec=color, zorder=5))
    ax.add_patch(Circle((sx, by), 0.85, fc=SURF, ec=color, lw=1.8, zorder=5))
    txt(ex + 1.4, by, f"{hi:.2f}", 9, INK, "bold")
    txt(sx - 1.4, by, f"{lo:.2f}", 9, INK, "bold", ha="right")
    txt(x + 2.2, by - 2.5, "in-distribution ●      under shift ○", 7.6, INK3)

    box(x + 2.2, y + 2.0, w - 4.4, 5.4, fc=PANEL, ec=GRID, r=1.0, z=3)
    txt(x + 4.0, y + 4.7, delta, 11.5, color, "bold", z=6)
    txt(x + w - 3.5, y + 4.7, note, 8.4, INK2, ha="right", z=6)

axis_card(4, T_C, "AXIS T", "TIME",
          "one network, one exporter", "test 2 → 8 months later",
          0.83, 0.64, "ΔT = 0.18", "ranking stays stable")
axis_card(48.75, X_C, "AXIS X", "NETWORK",
          "same period, identical schema", "train net A → test net B",
          0.96, 0.44, "ΔX = 0.52", "best model → worst")
axis_card(93.5, E_C, "AXIS E", "PIPELINE",
          "same traffic, same instant", "two flow exporters",
          0.99, 0.45, "ΔE = 0.55", "τ = 0.40 · #1 → #4", star=True)

# ───────────────────────── BAND 3: THE TWIST ─────────────────────────
txt(4, 19.4, "③  AND THE TWIST THAT REFRAMES THE FIELD'S EVALUATION CRISIS", 11, INK, "bold")
box(4, 1.8, 132, 15.6, fc="#ffffff", ec=GRID)

# quote column
box(6.5, 3.4, 34, 12.4, fc=PANEL, ec=GRID, r=1.2, z=3)
txt(8.5, 12.4, "\u201cThe truth was never", 11, INK, "bold", z=6)
txt(8.5, 9.4, "in the dirt \u2014 it was", 11, INK, "bold", z=6)
txt(8.5, 6.4, "in the distribution.\u201d", 11, INK, "bold", z=6)

# bars
scale_x0, scale_x1 = 46, 118
def bar(y, frac, color, label, sub, val):
    txt(scale_x0, y + 3.0, label, 9.6, INK, "bold")
    txt(scale_x0 + 33, y + 3.0, sub, 8.2, INK3)
    w = max(0.7, (scale_x1 - scale_x0) * frac)
    ax.add_patch(FancyBboxPatch((scale_x0, y - 1.4), w, 2.8,
                 boxstyle="round,pad=0,rounding_size=0.5", fc=color, ec=color, zorder=4))
    txt(scale_x0 + w + 2.0, y, val, 11, color, "bold")

bar(11.2, 3 / 55, INK2, "cleaning the data",
    "dedup + corrected labels  (82% of one corpus was duplicates)", "1\u20133 pts")
bar(4.6, 1.0, X_C, "the three shifts",
    "time \u00b7 network \u00b7 measurement pipeline", "30\u201355 pts")

txt(136, 0.75, "All values are full-run macro-F1 from netdrift/results/ \u00b7 6 model families \u00b7 5 seeds \u00b7 Wilcoxon\u2013Holm tested",
    7.6, INK3, ha="right")

OUT = Path(__file__).resolve().parents[2] / "manuscript" / "figures-presentation"; OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig1_overview.png", dpi=200, facecolor=SURF)
fig.savefig(OUT / "fig1_overview.pdf", facecolor=SURF)
print("wrote", OUT / "fig1_overview.png")
