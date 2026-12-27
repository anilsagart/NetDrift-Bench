#!/usr/bin/env python3
"""NetDrift-Bench paper figures — built from the actual full-run results.
Palette validated via dataviz validator (5 categorical hues, CVD-safe).
Contrast WARN on green/yellow → every mark is direct-labeled (relief applied)."""
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

SURFACE = "#fcfcfb"
INK, INK2 = "#1a1a19", "#52514e"
HUES = {"rf": "#2a78d6", "knn": "#eb6834", "logreg": "#1baf7a",
        "hgb": "#eda100", "mlp": "#4a3aa7", "ftt": "#d55181"}
NICE = {"rf": "Random Forest", "knn": "k-NN", "logreg": "Log. Regression",
        "hgb": "HistGradBoost", "mlp": "MLP", "ftt": "FT-Transformer"}

mpl.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK2, "font.family": "DejaVu Sans",
})
OUT = Path(__file__).resolve().parents[2] / "manuscript" / "figures-presentation"; OUT.mkdir(exist_ok=True)

# ---------------- measured results (full runs) ----------------
AXIS_T = {"rf": (0.8252, 0.6431), "knn": (0.5160, 0.3644), "logreg": (0.3612, 0.2605)}
AXIS_X = {"rf": (0.9623, 0.4390), "knn": (0.9629, 0.5431), "logreg": (0.9505, 0.5514),
          "ftt": (0.9640, 0.4982)}
AXIS_E = {"rf": (0.9969, 0.4514), "knn": (0.9943, 0.4547), "logreg": (0.7601, 0.4550),
          "hgb": (0.9963, 0.4966), "mlp": (0.9936, 0.4408), "ftt": (0.9918, 0.4756)}
RANK_E1 = ["rf", "hgb", "mlp", "knn", "logreg"]   # CICFlowMeter
RANK_E2 = ["hgb", "mlp", "knn", "rf", "logreg"]   # NetFlow-v2

# ---------------- Fig 1: three-panel dumbbell (the scorecard picture) --------
def dumbbell_panel(ax, data, left_lab, right_lab, title):
    models = list(data)
    ys = range(len(models), 0, -1)
    for m, y in zip(models, ys):
        a, b = data[m]
        c = HUES[m]
        ax.plot([b, a], [y, y], color=c, lw=2, zorder=2, solid_capstyle="round")
        ax.scatter([a], [y], s=64, color=c, zorder=3)
        ax.scatter([b], [y], s=64, facecolor=SURFACE, edgecolor=c, lw=2, zorder=3)
        ax.annotate(f"{a:.2f}", (a, y), textcoords="offset points", xytext=(6, 6),
                    fontsize=8, color=INK)
        ax.annotate(f"{b:.2f}", (b, y), textcoords="offset points", xytext=(-6, 6),
                    fontsize=8, color=INK, ha="right")
        ax.annotate(NICE[m], (0.02, y + 0.30), fontsize=8.5, color=INK2, va="bottom")
    ax.set_xlim(0, 1.12); ax.set_ylim(0.4, len(models) + 0.9)
    ax.set_yticks([]); ax.grid(axis="x", color="#e1e0d9", lw=0.6, zorder=0)
    ax.set_title(title, fontsize=10, loc="left", color=INK, pad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=False)
dumbbell_panel(axes[0], AXIS_T, "FAR", "NEAR",
               "Axis T — temporal\n(CESNET-TLS-Year22, 172 classes)")
dumbbell_panel(axes[1], AXIS_X, "cross", "within",
               "Axis X — cross-network\n(NF-UNSW ↔ NF-CSE-2018, binary)")
dumbbell_panel(axes[2], AXIS_E, "cross", "within",
               "Axis E — cross-exporter\n(CSE-CIC-2018, harmonized features)")
axes[0].set_xlabel("macro-F1   ● in-distribution   ○ under shift", fontsize=9)
fig.suptitle("One model, three shifts: in-distribution scores do not survive time, network, or feature-pipeline change",
             fontsize=11, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(OUT / "fig5_results_three_axes.png", dpi=300)
fig.savefig(OUT / "fig5_results_three_axes.pdf")
plt.close(fig)

# ---------------- Fig 2: Axis E rank inversion slope chart -------------------
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for m in RANK_E1:
    y1 = len(RANK_E1) - RANK_E1.index(m)
    y2 = len(RANK_E2) - RANK_E2.index(m)
    ax.plot([0, 1], [y1, y2], color=HUES[m], lw=2, zorder=2)
    ax.scatter([0, 1], [y1, y2], s=54, color=HUES[m], zorder=3)
    ax.annotate(NICE[m], (-0.04, y1), ha="right", va="center", fontsize=9, color=INK)
    ax.annotate(f"#{RANK_E2.index(m)+1}", (1.05, y2), va="center", fontsize=8.5, color=INK2)
ax.set_xlim(-0.55, 1.18); ax.set_ylim(0.5, 5.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["CICFlowMeter\n(rank within E1)", "NetFlow-v2\n(rank within E2)"], fontsize=9)
ax.set_yticks([])
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_title("Model ranking is not stable across flow exporters (Kendall τ = 0.40)",
             fontsize=10.5, loc="left", color=INK, pad=10)
ax.annotate("Same traffic, same task —\nRandom Forest falls from #1 to #4",
            (0.5, 0.85), fontsize=8.5, color=INK2, ha="center")
fig.tight_layout()
fig.savefig(OUT / "fig6_rank_inversion.png", dpi=300)
fig.savefig(OUT / "fig6_rank_inversion.pdf")
plt.close(fig)

# ---------------- Fig 3: dedup contamination bar ------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.6))
data = [("NF-UNSW-NB15-v2", 0.821), ("NF-CSE-CIC-IDS2018-v2", 0.402),
        ("CESNET-TLS-Year22 (weekly)", 0.002)]
ys = range(len(data), 0, -1)
for (name, v), y in zip(data, ys):
    ax.barh(y, v, height=0.5, color="#2a78d6", zorder=2)
    ax.annotate(f"{v*100:.1f}%", (v, y), textcoords="offset points", xytext=(5, 0),
                va="center", fontsize=9, color=INK)
    ax.annotate(name, (0.005, y + 0.38), fontsize=8.5, color=INK2)
ax.set_xlim(0, 1.0); ax.set_ylim(0.4, len(data) + 0.8)
ax.set_yticks([]); ax.grid(axis="x", color="#e1e0d9", lw=0.6, zorder=0)
ax.set_xlabel("share of sampled flows that are exact duplicates", fontsize=9)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_title("Duplicate contamination in evaluation sets (H1 dedup reports)",
             fontsize=10.5, loc="left", color=INK, pad=8)
fig.tight_layout()
fig.savefig(OUT / "fig7_dedup_contamination.png", dpi=300)
fig.savefig(OUT / "fig7_dedup_contamination.pdf")
plt.close(fig)
print("figures written to", OUT)
