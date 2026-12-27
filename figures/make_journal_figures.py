#!/usr/bin/env python3
"""NetDrift-Bench figures, IEEE journal spec.

Authored AT PRINT SIZE: 3.5 in (single column) or 7.16 in (double column), so
type is 7-8 pt on the printed page. No in-figure titles (captions carry them),
thin rules, square corners, hatch patterns so every figure survives greyscale.
Outputs -> figures_journal/
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import FancyArrowPatch, Rectangle
from pathlib import Path

COL, DBL = 3.5, 7.16
BLUE, ORANGE, GREEN, PURPLE, YELLOW, PINK = "#2a78d6", "#d95926", "#199e70", "#4a3aa7", "#c98500", "#d55181"
K, K2, K3, LINE, FILL = "#000000", "#333333", "#666666", "#000000", "#f2f2f2"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.facecolor": "white", "font.size": 7.5,
})
OUT = Path(__file__).resolve().parents[2] / "manuscript" / "figures"; OUT.mkdir(exist_ok=True)
FS, FSS = 7.5, 6.8          # body / small type in figures

def rect(ax, x, y, w, h, fc="white", ec=LINE, lw=0.7, hatch=None, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))
def tx(ax, x, y, s, size=FS, c=K, w="normal", ha="center", va="center", z=5, st="normal"):
    ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, style=st)
def ar(ax, x1, y1, x2, y2, c=LINE, lw=0.7, z=4, ms=6, sty="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=sty, mutation_scale=ms,
                                 color=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0))
def canvas(w, h, xmax=100, ymax=100):
    fig, ax = plt.subplots(figsize=(w, h)); fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ─────────── Fig 1 · overview: what can change between train and deployment ───────────
fig, ax = canvas(DBL, 1.75, 100, 25)
stages = [("traffic", 9), ("flow\nexporter", 27), ("flow\nfeatures", 45), ("model", 63), ("score", 81)]
for i, (lab, cx) in enumerate(stages):
    rect(ax, cx - 7, 11, 14, 7, fc=FILL if i < 2 else "white", lw=0.8)
    tx(ax, cx, 14.5, lab, FS)
    if i < len(stages) - 1: ar(ax, cx + 7.6, 14.5, stages[i + 1][1] - 7.6, 14.5)
for cx, tag, lab, dy in [(9, "(a)", "when captured", 1), (9, "(b)", "which network", -1), (27, "(c)", "how measured", 1)]:
    if dy > 0:
        ar(ax, cx - 3, 7.4, cx - 3, 10.6); tx(ax, cx - 1.6, 5.6, f"{tag} {lab}", FSS, K2, ha="left")
    else:
        ar(ax, cx + 3, 21.6, cx + 3, 18.4); tx(ax, cx + 4.6, 22.6, f"{tag} {lab}", FSS, K2, ha="left")
tx(ax, 99, 5.2, "conventional evaluation varies none of (a)–(c)", FSS, K3, ha="right", st="italic")
save(fig, "fig1_overview")

# ─────────── Fig 2 · Axis T split construction ───────────
fig, ax = canvas(DBL, 1.95, 100, 30)
W0, WW, RY, RH = 5.0, 1.74, 12.0, 6.0
spec = {**{w: (BLUE, None) for w in range(11, 19)}, **{w: ("white", "....") for w in range(19, 21)},
        **{w: (GREEN, "//") for w in range(21, 29)}, **{w: (ORANGE, "\\\\") for w in [45,46,47,48,49,51]}}
for w in range(1, 53):
    x = W0 + (w - 1) * WW
    fc, hh = spec.get(w, ("white", None))
    if w in (4, 50, 52): fc, hh = "white", "xx"
    rect(ax, x, RY, WW - 0.16, RH, fc=fc, ec=LINE, lw=0.5, hatch=hh, z=3)
    if w in (1, 10, 20, 30, 40, 52): tx(ax, x + WW / 2, RY - 2.0, str(w), FSS, K2)
tx(ax, W0 - 1.2, RY + RH / 2, "week", FSS, K2, ha="right")
bx = W0 + 10 * WW
ax.plot([bx, bx], [RY - 1.0, RY + RH + 7.5], color=K, lw=1.0, ls=(0, (3, 2)), zorder=6)
tx(ax, bx - 1.0, RY + RH + 5.6, "exporter reconfigured (week 10)", FSS, K, "bold", ha="right")
def brk(lo, hi, lab, y):
    x1, x2 = W0 + (lo - 1) * WW, W0 + hi * WW - 0.16
    ax.plot([x1, x1, x2, x2], [y + 0.8, y, y, y + 0.8], color=K, lw=0.7, zorder=4)
    tx(ax, (x1 + x2) / 2, y - 1.8, lab, FSS, K)
brk(11, 18, "train", RY - 3.4); brk(19, 20, "val", RY - 3.4)
brk(21, 28, "test NEAR", RY - 3.4); brk(45, 51, "test FAR", RY - 3.4)
ar(ax, W0 + 14.5 * WW, RY + RH + 2.2, W0 + 24.5 * WW, RY + RH + 2.2, lw=0.7)
tx(ax, W0 + 19.5 * WW, RY + RH + 3.9, "2 months", FSS, K2)
ar(ax, W0 + 14.5 * WW, RY + RH + 6.4, W0 + 48 * WW, RY + RH + 6.4, lw=0.7)
tx(ax, W0 + 31 * WW, RY + RH + 8.1, "8 months", FSS, K2)
tx(ax, W0 + 5 * WW, RY - 6.6, "pre-change regime, excluded", FSS, K3, st="italic")
for i, (lab, fc, hh) in enumerate([("train", BLUE, None), ("val", "white", "...."), ("NEAR", GREEN, "//"),
                                   ("FAR", ORANGE, "\\\\"), ("excluded", "white", "xx")]):
    x = 5 + i * 15
    rect(ax, x, 0.6, 2.4, 2.4, fc=fc, hatch=hh, lw=0.5, z=3)
    tx(ax, x + 3.2, 1.8, lab, FSS, K2, ha="left")
save(fig, "fig2_axisT_splits")

# ─────────── Fig 3 · Axis E design ───────────
fig, ax = canvas(DBL, 2.85, 100, 46)
rect(ax, 30, 39, 40, 5.6, fc=FILL, lw=0.8); tx(ax, 50, 41.8, "CSE-CIC-IDS2018 packet traces", FS)
ar(ax, 42, 38.8, 26, 34.6); ar(ax, 58, 38.8, 74, 34.6)
for x, tag, name, sub in [(9, "E1", "CICFlowMeter", "83 features"), (57, "E2", "NetFlow-v2", "39 features")]:
    rect(ax, x, 28.6, 34, 6.0, lw=0.8)
    tx(ax, x + 17, 32.6, f"{tag}: {name}", FS, K, "bold"); tx(ax, x + 17, 30.2, sub, FSS, K2)
ax.plot([26, 26], [28.4, 26.6], color=LINE, lw=0.7); ax.plot([74, 74], [28.4, 26.6], color=LINE, lw=0.7)
ax.plot([26, 74], [26.6, 26.6], color=LINE, lw=0.7)
ar(ax, 26, 26.6, 26, 24.0); ar(ax, 74, 26.6, 74, 24.0)
tx(ax, 50, 25.4, "each representation enters both measurements", FSS, K3, st="italic")

tx(ax, 4, 22.0, "(a) rank stability — no feature mapping", FS, K, "bold", ha="left")
r1 = ["RF", "HGB", "MLP", "k-NN", "LR"]; r2 = ["HGB", "MLP", "k-NN", "RF", "LR"]
mk = {"RF": "o", "HGB": "s", "MLP": "^", "k-NN": "D", "LR": "v"}
cl = {"RF": BLUE, "HGB": YELLOW, "MLP": PURPLE, "k-NN": ORANGE, "LR": GREEN}
for i, m in enumerate(r1):
    y1, y2 = 18.0 - i * 2.6, 18.0 - r2.index(m) * 2.6
    ax.plot([16, 34], [y1, y2], color=cl[m], lw=0.9, zorder=4)
    ax.plot([16, 34], [y1, y2], mk[m], color=cl[m], ms=3.0, zorder=5)
    tx(ax, 15, y1, m, FSS, K, ha="right"); tx(ax, 35.4, y2, f"{r2.index(m)+1}", FSS, K3, ha="left")
tx(ax, 16, 19.8, "rank in E1", FSS, K2); tx(ax, 34, 19.8, "rank in E2", FSS, K2)
tx(ax, 4, 2.6, "Kendall τ = 0.40", FS, K, "bold", ha="left")

tx(ax, 54, 22.0, "(b) harmonized-subspace transfer", FS, K, "bold", ha="left")
tx(ax, 54, 19.4, "10 shared features, units converted", FSS, K2, ha="left")
for yy, a, b in [(14.0, "train E1", "test E2"), (7.4, "test E1", "train E2")]:
    rect(ax, 56, yy, 15, 4.4); tx(ax, 63.5, yy + 2.2, a, FSS)
    rect(ax, 79, yy, 15, 4.4); tx(ax, 86.5, yy + 2.2, b, FSS)
    if yy > 10: ar(ax, 71.6, yy + 2.2, 78.4, yy + 2.2)
    else: ar(ax, 78.4, yy + 2.2, 71.6, yy + 2.2)
tx(ax, 75, 5.0, "both directions", FSS, K3, st="italic")
tx(ax, 54, 2.6, "ΔE = +0.31 to +0.55", FS, K, "bold", ha="left")
save(fig, "fig3_axisE_design")

# ─────────── Fig 4 · reference implementation ───────────
fig, ax = canvas(DBL, 1.85, 104, 28)
st = [("corpora", 8), ("provenance", 25.5), ("hygiene", 43), ("splits", 60.5), ("train/eval", 78), ("scorecard", 95)]
for i, (lab, cx) in enumerate(st):
    rect(ax, cx - 7.4, 17.5, 14.8, 6.2, fc="white" if i in (0, 5) else FILL, lw=0.8)
    tx(ax, cx, 20.6, lab, FS)
    if i < len(st) - 1: ar(ax, cx + 8.0, 20.6, st[i + 1][1] - 8.0, 20.6)
for cx, lab in [(25.5, "H2, H6"), (43, "H1, H4"), (60.5, "H3, H5"), (78, "5 seeds, CI,\nWilcoxon–Holm")]:
    ar(ax, cx, 17.1, cx, 14.4)
    tx(ax, cx, 12.2, lab, FSS, K2)
for cx, lab in [(43, "dedup report"), (60.5, "dropped classes"), (78, "per-seed scores"), (95, "significance")]:
    tx(ax, cx, 5.4, lab, FSS, K3, st="italic")
tx(ax, 4, 5.4, "artifacts:", FSS, K2, ha="left")
ax.plot([34, 103], [8.4, 8.4], color=K3, lw=0.4, ls=(0, (2, 2)))
tx(ax, 4, 12.2, "rules:", FSS, K2, ha="left")
save(fig, "fig4_pipeline")

# ─────────── Fig 5 · results, three axes ───────────
AT = {"RF": (.8252, .6431), "k-NN": (.5160, .3644), "LR": (.3612, .2605)}
AX_ = {"RF": (.9623, .4390), "k-NN": (.9629, .5431), "LR": (.9505, .5514), "FT-Tr": (.9640, .4982)}
AE = {"RF": (.9969, .4514), "k-NN": (.9943, .4547), "LR": (.7601, .4550),
      "HGB": (.9963, .4966), "MLP": (.9936, .4408), "FT-Tr": (.9918, .4756)}
fig, axs = plt.subplots(1, 3, figsize=(DBL, 2.05))
fig.subplots_adjust(0.10, 0.17, 0.99, 0.88, wspace=0.30)
for a, (d, lab) in zip(axs, [(AT, "(a) Axis T: temporal"), (AX_, "(b) Axis X: cross-network"),
                             (AE, "(c) Axis E: cross-exporter")]):
    ms = list(d); ys = range(len(ms), 0, -1)
    for m, y in zip(ms, ys):
        hi, lo = d[m]
        a.plot([lo, hi], [y, y], color=K2, lw=0.8, zorder=2)
        a.plot([hi], [y], "o", color=K, ms=3.4, zorder=3)
        a.plot([lo], [y], "o", mfc="white", mec=K, mew=0.8, ms=3.4, zorder=3)
    a.set_yticks(list(ys)); a.set_yticklabels(ms, fontsize=FSS)
    a.set_xlim(0.18, 1.06); a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); a.tick_params(labelsize=FSS, length=2, pad=1.5)
    a.set_title(lab, fontsize=FS, loc="left", pad=3)
    a.grid(axis="x", color="#dddddd", lw=0.4, zorder=0)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.spines["bottom"].set_linewidth(0.6)
axs[0].set_xlabel("macro-F1   (● in-distribution   ○ under shift)", fontsize=FSS, x=0.0, ha="left")
save(fig, "fig5_results_three_axes")

# ─────────── Fig 6 · rank inversion (single column) ───────────
fig, ax = canvas(COL, 1.95, 100, 42)
for i, m in enumerate(r1):
    y1, y2 = 34 - i * 6.6, 34 - r2.index(m) * 6.6
    ax.plot([34, 68], [y1, y2], color=cl[m], lw=1.0, zorder=4)
    ax.plot([34, 68], [y1, y2], mk[m], color=cl[m], ms=3.4, zorder=5)
    tx(ax, 32, y1, m, FSS, K, ha="right"); tx(ax, 70, y2, f"{r2.index(m)+1}", FSS, K3, ha="left")
tx(ax, 34, 39.4, "CICFlowMeter", FSS, K2); tx(ax, 68, 39.4, "NetFlow-v2", FSS, K2)
tx(ax, 51, 1.6, "Kendall τ = 0.40", FS, K, "bold")
save(fig, "fig6_rank_inversion")

# ─────────── Fig 7 · duplicate contamination (single column) ───────────
fig, ax = plt.subplots(figsize=(COL, 1.35)); fig.subplots_adjust(0.42, 0.24, 0.94, 0.97)
names = ["NF-UNSW-NB15-v2", "NF-CSE-CIC-2018-v2", "CESNET-TLS-Year22"]
vals = [82.1, 40.2, 0.2]
ax.barh(range(3), vals[::-1], height=0.55, color="#9ec5f4", edgecolor=K, linewidth=0.7, zorder=3)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 1.6, i, f"{v:.1f}%", va="center", fontsize=FSS, zorder=4)
ax.set_yticks(range(3)); ax.set_yticklabels(names[::-1], fontsize=FSS)
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
ax.tick_params(labelsize=FSS, length=2, pad=1.5)
ax.set_xlabel("exact-duplicate share of sampled flows (%)", fontsize=FSS)
ax.grid(axis="x", color="#dddddd", lw=0.4, zorder=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_linewidth(0.6)
save(fig, "fig7_dedup_contamination")
print("journal figures written to", OUT)
