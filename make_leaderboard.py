#!/usr/bin/env python3
"""
NetDrift-Bench -- regenerate LEADERBOARD.md from the scorecards in results/.

    python make_leaderboard.py

Reads every results/<axis>/scorecard_*.json and writes LEADERBOARD.md. Nothing
is typed in by hand: if a number is in the table it came from a scorecard, and
if a scorecard is missing a field the cell reads "--" rather than guessing.

Maintainers: after merging a submission that adds scorecards under results/,
run this and commit the regenerated file in the same change.
"""
import json
import math
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent

# Display name per model key. Unknown keys fall back to the key itself, so a
# submission with a new model still appears rather than being silently dropped.
NAMES = {
    "rf": "Random Forest",
    "knn": "k-nearest neighbours",
    "logreg": "Logistic regression",
    "hgb": "HistGradientBoosting",
    "mlp": "Multilayer perceptron",
    "ftt": "FT-Transformer",
}

AXES = {
    "axis_T": ("Axis T -- temporal", "delta_T",
               "CESNET-TLS-Year22, 179-class TLS service. Train on weeks 11-18 of 2022, "
               "test on NEAR (weeks 21-28) and FAR (weeks 45-51)."),
    "axis_X": ("Axis X -- cross-network", "delta_X",
               "NF-UNSW-NB15-v2 and NF-CSE-CIC-IDS2018-v2, binary NIDS. Byte-identical "
               "45-column schema, so no feature harmonisation is involved."),
    "axis_E": ("Axis E -- cross-exporter (exploratory)", "delta_E",
               "CSE-CIC-IDS2018 through CICFlowMeter and NetFlow-v2, ten shared features. "
               "**Exploratory, and the order below is not a ranking.** The two samples are "
               "unmatched, so this bounds the combined effect of exporter, sampling, labels "
               "and feature mapping rather than measuring the exporter. In the CICFlowMeter "
               "to NetFlow-v2 direction every model scores below the always-benign floor, "
               "so these figures record models that have failed, not models that differ."),
    "axis_E_natural": ("Axis E -- week-10 natural experiment", "delta_E",
                       "CESNET-TLS-Year22 across the week-10 exporter change, against a "
                       "drift-matched control over the same gap inside one regime. This is "
                       "the controlled measurement; the figure is the difference of the two "
                       "drops, so ordinary temporal drift is subtracted out."),
}


def clean(value):
    """Return a float, or None for missing and NaN."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def load():
    cards = defaultdict(list)
    for path in sorted(ROOT.glob("results/*/scorecard_*.json")):
        axis = path.parent.name
        if axis not in AXES:
            continue
        with path.open() as fh:
            card = json.load(fh)
        cards[axis].append((card, path.relative_to(ROOT)))
    return cards


def table(axis, cards):
    heading, field, note = AXES[axis]
    lines = [f"### {heading}", "", note, ""]
    rows = []
    for card, rel in cards:
        delta = clean(card.get(field))
        if delta is None:
            continue
        rows.append((
            delta,
            NAMES.get(card.get("model"), str(card.get("model"))),
            clean(card.get("f1_iid")),
            card.get("protocol_version", "?"),
            rel,
        ))
    if not rows:
        return []
    # Smaller degradation is better, so the best model is the one at the top.
    rows.sort(key=lambda r: r[0])
    sym = {"delta_T": "\u0394_T", "delta_X": "\u0394_X", "delta_E": "\u0394_E"}[field]
    lines += [
        f"| # | Model | Within-distribution F1 | {sym} (lower is better) | Protocol | Scorecard |",
        "|---|---|---|---|---|---|",
    ]
    for i, (delta, name, f1, ver, rel) in enumerate(rows, 1):
        f1s = f"{f1:.4f}" if f1 is not None else "--"
        lines.append(f"| {i} | {name} | {f1s} | **{delta:+.4f}** | {ver} | [`{rel}`]({rel}) |")
    lines.append("")
    return lines


def main():
    cards = load()
    if not cards:
        sys.exit("no scorecards found under results/")

    out = [
        "# NetDrift-Bench leaderboard",
        "",
        "Every model that has been scored under the protocol, by axis. Lower is better in all",
        "four tables: the figure is how much macro-F1 a model **loses** when the distribution",
        "shifts, so a model that holds up under shift sits at the top.",
        "",
        "Within-distribution F1 is shown beside it, because the whole point of the benchmark is",
        "that the two do not track each other. A model can lead on the first column and sit last",
        "on the second.",
        "",
        "Scores are comparable **within** a protocol version and are not compared across versions.",
        "",
        "To add your model, see [CONTRIBUTING.md](CONTRIBUTING.md). Submissions are pull requests",
        "carrying the scorecards one protocol run produces; this file is then regenerated with",
        "`python make_leaderboard.py`, so no number here is typed in by hand.",
        "",
    ]
    for axis in ("axis_T", "axis_X", "axis_E_natural", "axis_E"):
        if axis in cards:
            out += table(axis, cards[axis])

    out += [
        "## Reading these numbers",
        "",
        "The four tables are **not** comparable with one another. Axes T and the week-10",
        "experiment score 179-class TLS service classification on backbone traffic; axes X and E",
        "score binary intrusion detection on testbed captures. A Delta of 0.40 means something",
        "different in each.",
        "",
        "Nor is a small Delta on its own a good result. A model that predicts a single class",
        "scores the same under shift as it does in distribution, so its Delta is near zero while",
        "it detects nothing. Read Delta together with the within-distribution column, and with",
        "the trivial-classifier floors the paper states for each axis.",
        "",
        f"Generated by `make_leaderboard.py` from {sum(len(v) for v in cards.values())} scorecards.",
        "",
    ]
    (ROOT / "LEADERBOARD.md").write_text("\n".join(out))
    print(f"LEADERBOARD.md written from {sum(len(v) for v in cards.values())} scorecards")


if __name__ == "__main__":
    main()
