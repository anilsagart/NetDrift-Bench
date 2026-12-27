#!/usr/bin/env python3
"""NetDrift-Bench method figures (Figs. 2-4): split construction, Axis E design,
enforcement pipeline. Palette = dataviz-validated categorical hues."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from pathlib import Path

SURF, INK, INK2, INK3 = "#fcfcfb", "#1a1a19", "#52514e", "#898781"
GRID, PANEL = "#e1e0d9", "#f0efec"
BLUE, LBLUE, GREEN, ORANGE, PURPLE, YELLOW = "#2a78d6", "#9ec5f4", "#1baf7a", "#eb6834", "#4a3aa7", "#eda100"
mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF})
OUT = Path(__file__).resolve().parents[2] / "manuscript" / "figures-presentation"; OUT.mkdir(exist_ok=True)

def box(ax, x, y, w, h, fc=PANEL, ec=GRID, lw=1.0, r=0.9, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))
def txt(ax, x, y, s, size=9, c=INK, w="normal", ha="left", va="center", z=6, st="normal", rot=0):
    ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, style=st, rotation=rot)
def arr(ax, x1, y1, x2, y2, c=INK2, lw=1.5, z=4, ms=9, sty="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=sty, mutation_scale=ms,
                                 color=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0))

# ══════════════ FIG 2 — Axis T split construction on the 2022 timeline ══════════════
fig, ax = plt.subplots(figsize=(11, 4.7)); fig.subplots_adjust(0.01, 0.02, 0.99, 0.99)
ax.set_xlim(0, 111); ax.set_ylim(0, 46); ax.axis("off")
txt(ax, 0.5, 44.0, "Axis T split construction — CESNET-TLS-Year22, calendar year 2022", 12, INK, "bold")
txt(ax, 0.5, 41.2, "All evaluation windows lie strictly after the week-10 exporter change, so temporal drift is never confounded with pipeline shift.", 9, INK2)

W0, WW, ROWY, ROWH = 4.0, 2.02, 22.0, 5.4
role = {}
for w in range(11, 19): role[w] = BLUE
for w in range(19, 21): role[w] = LBLUE
for w in range(21, 29): role[w] = GREEN
for w in [45, 46, 47, 48, 49, 51]: role[w] = ORANGE
excluded = {4, 50, 52}

ax.add_patch(Rectangle((W0, ROWY - 1.4), WW * 10, ROWH + 2.8, fc="#f7f2ee", ec="none", zorder=1))
for w in range(1, 53):
    x = W0 + (w - 1) * WW
    if w in excluded: fc, ec, hatch = "#ffffff", INK3, "///"
    elif w in role:   fc, ec, hatch = role[w], role[w], None
    else:             fc, ec, hatch = "#ffffff", GRID, None
    ax.add_patch(Rectangle((x + 0.12, ROWY), WW - 0.24, ROWH, fc=fc, ec=ec, lw=0.9, zorder=3, hatch=hatch))
    if w % 5 == 0 or w == 1:
        txt(ax, x + WW / 2, ROWY - 1.9, str(w), 7.2, INK3, ha="center")
txt(ax, W0 - 0.7, ROWY + ROWH / 2, "week", 8.4, INK2, ha="right")

bx = W0 + 10 * WW
ax.plot([bx, bx], [ROWY - 3.0, ROWY + ROWH + 12.0], color=ORANGE, lw=2.2, ls=(0, (4, 2)), zorder=5)
txt(ax, bx - 1.4, 38.4, "week 10 — exporter change", 9, ORANGE, "bold", ha="right")
txt(ax, bx - 1.4, 36.2, "steepest drop of 2022 [10, 22]", 8.2, INK2, ha="right")

def bracket(w_lo, w_hi, label, color, y):
    x1 = W0 + (w_lo - 1) * WW + 0.12; x2 = W0 + w_hi * WW - 0.12
    ax.plot([x1, x1, x2, x2], [y + 0.9, y, y, y + 0.9], color=color, lw=1.6, zorder=4)
    txt(ax, (x1 + x2) / 2, y - 1.6, label, 8.6, color, "bold", ha="center")
bracket(11, 18, "TRAIN  W11–18", BLUE, ROWY - 3.4)
bracket(19, 20, "VAL", LBLUE, ROWY - 3.4)
bracket(21, 28, "TEST NEAR  W21–28", GREEN, ROWY - 3.4)
bracket(45, 51, "TEST FAR  W45–51", ORANGE, ROWY - 3.4)

arr(ax, W0 + 14.5 * WW, 33.0, W0 + 24.5 * WW, 33.0, c=GREEN, lw=1.4, ms=8)
txt(ax, W0 + 19.5 * WW, 34.4, "≈ 2 months", 8.4, GREEN, "bold", ha="center")
arr(ax, W0 + 14.5 * WW, 37.6, W0 + 48 * WW, 37.6, c=ORANGE, lw=1.4, ms=8)
txt(ax, W0 + 31 * WW, 39.0, "≈ 8 months", 8.4, ORANGE, "bold", ha="center")

txt(ax, W0 + WW * 5, 14.6, "pre-change regime — excluded from Axis T", 8.2, ORANGE, "bold", ha="center")
txt(ax, W0 + WW * 5, 12.6, "(reserved for the Axis E natural experiment)", 8.0, INK2, ha="center")

ly = 8.2
for i, (lab, fc, ec, hh) in enumerate([("train", BLUE, BLUE, None), ("validation", LBLUE, LBLUE, None),
                                       ("test NEAR", GREEN, GREEN, None), ("test FAR", ORANGE, ORANGE, None),
                                       ("unused", "#ffffff", GRID, None), ("excluded: short week", "#ffffff", INK3, "///")]):
    x = 4 + i * 17.5
    ax.add_patch(Rectangle((x, ly), 2.4, 2.0, fc=fc, ec=ec, lw=0.9, hatch=hh, zorder=3))
    txt(ax, x + 3.2, ly + 1.0, lab, 8.2, INK2)
box(ax, 4, 1.4, 103, 4.4, fc=PANEL, ec=GRID)
txt(ax, 5.6, 3.6, "Rule H3 — random splits are forbidden on time-stamped data, including within a window; the split validator rejects any window that appears in two partitions.", 8.4, INK, z=7)
fig.savefig(OUT / "fig2_axisT_splits.png", dpi=220, facecolor=SURF)
fig.savefig(OUT / "fig2_axisT_splits.pdf", facecolor=SURF); plt.close(fig)

# ══════════════ FIG 3 — Axis E experimental design ══════════════
fig, ax = plt.subplots(figsize=(10, 5.6)); fig.subplots_adjust(0.01, 0.02, 0.99, 0.99)
ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
txt(ax, 0.5, 54.0, "Axis E design — one body of traffic, two measurement pipelines", 12, INK, "bold")
txt(ax, 0.5, 51.2, "Two independent measurements: model ranking (needs no feature mapping) and harmonized-subspace transfer.", 9, INK2)

box(ax, 30, 43.5, 40, 5.6, fc="#e8f0fb", ec=PURPLE, lw=1.6)
txt(ax, 50, 46.3, "CSE-CIC-IDS2018 — identical packet traces", 10, INK, "bold", ha="center")
arr(ax, 42, 43.3, 30, 39.6, c=PURPLE); arr(ax, 58, 43.3, 70, 39.6, c=PURPLE)

for x, name, feats, tag in [(10, "CICFlowMeter", "83 numeric features\nEngelen-corrected labels", "E1"),
                            (58, "NetFlow-v2 exporter", "39 numeric features\nlabels as shipped", "E2")]:
    box(ax, x, 33.0, 32, 6.6, fc="#ffffff", ec=PURPLE, lw=1.6)
    txt(ax, x + 16, 37.6, f"{tag}   {name}", 10, PURPLE, "bold", ha="center")
    txt(ax, x + 16, 35.0, feats, 8.4, INK2, ha="center")

# M1
box(ax, 4, 12.0, 44, 18.0, fc=PANEL, ec=GRID)
txt(ax, 6, 27.8, "M1 · RANK STABILITY", 10, INK, "bold")
txt(ax, 6, 26.0, "train and test inside each representation — no mapping at all", 8.2, INK2)
r1 = ["RF", "HGB", "MLP", "k-NN", "LR"]; r2 = ["HGB", "MLP", "k-NN", "RF", "LR"]
cols = {"RF": BLUE, "HGB": YELLOW, "MLP": PURPLE, "k-NN": ORANGE, "LR": GREEN}
for i, m in enumerate(r1):
    y1 = 23.2 - i * 1.7; y2 = 23.2 - r2.index(m) * 1.7
    ax.plot([16, 34], [y1, y2], color=cols[m], lw=1.8, zorder=4)
    ax.plot([16], [y1], "o", color=cols[m], ms=5, zorder=5); ax.plot([34], [y2], "o", color=cols[m], ms=5, zorder=5)
    txt(ax, 15, y1, m, 8, INK, ha="right"); txt(ax, 35, y2, f"#{r2.index(m)+1}", 7.6, INK3)
txt(ax, 16, 24.1, "rank in E1", 7.8, INK3, ha="center"); txt(ax, 34, 24.1, "rank in E2", 7.8, INK3, ha="center")
box(ax, 6, 12.6, 40, 3.2, fc="#ffffff", ec=PURPLE, r=0.7)
txt(ax, 8, 14.2, "Kendall τ = 0.40   →   #1 model becomes #4", 9, PURPLE, "bold")

# M2
box(ax, 52, 12.0, 44, 18.0, fc=PANEL, ec=GRID)
txt(ax, 54, 27.8, "M2 · HARMONIZED-SUBSPACE TRANSFER", 10, INK, "bold")
txt(ax, 54, 25.4, "10 semantically shared features, units converted (App. C)", 8.2, INK2)
box(ax, 56, 19.4, 16, 4.4, fc="#ffffff", ec=PURPLE, r=0.7); txt(ax, 64, 21.6, "train on E1", 8.6, INK, ha="center")
box(ax, 78, 19.4, 16, 4.4, fc="#ffffff", ec=PURPLE, r=0.7); txt(ax, 86, 21.6, "test on E2", 8.6, INK, ha="center")
arr(ax, 72.4, 21.6, 77.6, 21.6, c=PURPLE, lw=1.6)
box(ax, 56, 13.0, 16, 4.4, fc="#ffffff", ec=PURPLE, r=0.7); txt(ax, 64, 15.2, "test on E1", 8.6, INK, ha="center")
box(ax, 78, 13.0, 16, 4.4, fc="#ffffff", ec=PURPLE, r=0.7); txt(ax, 86, 15.2, "train on E2", 8.6, INK, ha="center")
arr(ax, 77.6, 15.2, 72.4, 15.2, c=PURPLE, lw=1.6)
txt(ax, 74.6, 18.4, "both directions", 7.8, INK3, ha="center")

ax.plot([26, 26], [32.8, 31.6], color=PURPLE, lw=1.5, zorder=4)
ax.plot([74, 74], [32.8, 31.6], color=PURPLE, lw=1.5, zorder=4)
ax.plot([26, 74], [31.6, 31.6], color=PURPLE, lw=1.5, zorder=4)
arr(ax, 26, 31.6, 26, 30.2, c=PURPLE); arr(ax, 74, 31.6, 74, 30.2, c=PURPLE)
txt(ax, 50, 31.0, "both representations feed both measurements", 7.8, INK3, ha="center", st="italic")

box(ax, 4, 4.4, 92, 5.6, fc="#ffffff", ec=GRID)
txt(ax, 6, 8.0, "Result:  every model ≥ 0.99 within its own representation collapses to 0.44–0.50 across the boundary  (ΔE = +0.31 to +0.55).", 8.8, INK, z=7)
txt(ax, 6, 5.8, "M1 requires no feature mapping, so the ranking result cannot be attributed to harmonization error — the two measurements are independent.", 8.4, INK2, z=7)
fig.savefig(OUT / "fig3_axisE_design.png", dpi=220, facecolor=SURF)
fig.savefig(OUT / "fig3_axisE_design.pdf", facecolor=SURF); plt.close(fig)

# ══════════════ FIG 4 — enforcement pipeline ══════════════
fig, ax = plt.subplots(figsize=(11.5, 4.4)); fig.subplots_adjust(0.01, 0.02, 0.99, 0.99)
ax.set_xlim(0, 115); ax.set_ylim(0, 44); ax.axis("off")
txt(ax, 0.5, 42.0, "Reference implementation — the protocol is enforced by code, not convention", 12, INK, "bold")
txt(ax, 0.5, 39.2, "Each stage emits a machine-readable artifact, so every number in a scorecard is recomputable from its own record.", 9, INK2)

stages = [("public\ncorpora", 9, "#ffffff", GRID),
          ("data\nprovenance\nmanifest", 27, "#e8f0fb", BLUE),
          ("hygiene\nmodule", 45, "#e8f0fb", BLUE),
          ("split\nvalidator", 63, "#e8f0fb", BLUE),
          ("train + eval\n5 seeds", 81, "#e8f0fb", BLUE),
          ("scorecard\nJSON", 99, "#eae7f5", PURPLE)]
SY, SH = 24.0, 9.0
for i, (lab, cx, fc, ec) in enumerate(stages):
    box(ax, cx - 7.5, SY, 15, SH, fc=fc, ec=ec, lw=1.5, r=1.0, z=3)
    txt(ax, cx, SY + SH / 2, lab, 9, INK, "bold", ha="center", z=6)
    if i < len(stages) - 1:
        arr(ax, cx + 8.0, SY + SH / 2, stages[i + 1][1] - 8.0, SY + SH / 2)
arr(ax, 106.6, SY + SH / 2, 111, SY + SH / 2, c=PURPLE)
txt(ax, 108.8, SY - 1.6, "leaderboard\n(pull request)", 8, PURPLE, "bold", ha="center")

rules = [(27, "H2  corrected labels\nH6  checksums, versions"),
         (45, "H1  dedup across splits\nH4  base-rate provenance\nidentifier-column guard"),
         (63, "H3  no temporal snooping\nH5  label harmonization"),
         (81, "5 seeds · bootstrap CI\nWilcoxon–Holm")]
for cx, label in rules:
    arr(ax, cx, SY - 0.4, cx, SY - 3.2, c=INK3, lw=1.1, ms=7)
    box(ax, cx - 9.0, SY - 11.6, 18, 8.0, fc=PANEL, ec=GRID, r=0.8, z=3)
    txt(ax, cx, SY - 7.6, label, 7.8, INK2, ha="center", z=6)

arts = [(45, "dedup report"), (63, "dropped-class list"), (81, "per-seed scores"), (99, "significance.json")]
for cx, label in arts:
    txt(ax, cx, 8.4, "▼", 7, INK3, ha="center")
    txt(ax, cx, 6.4, label, 7.8, INK3, ha="center", st="italic")
txt(ax, 4, 6.4, "artifacts emitted:", 8.2, INK2, "bold")
box(ax, 4, 1.0, 107, 3.6, fc="#ffffff", ec=GRID)
txt(ax, 6, 2.8, "The split definitions are declarative YAML under version control — the protocol IS those files; this prose is a description of them.", 8.4, INK, z=7)
fig.savefig(OUT / "fig4_pipeline.png", dpi=220, facecolor=SURF)
fig.savefig(OUT / "fig4_pipeline.pdf", facecolor=SURF); plt.close(fig)
print("method figures written")
