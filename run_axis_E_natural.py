#!/usr/bin/env python3
"""
NetDrift-Bench — Axis E, natural experiment on CESNET-TLS-Year22 (week-10 exporter change).
Implements splits/axis_E_cesnet_natural_experiment.yaml under protocol v0.2.

WHY THIS EXISTS
The main Axis E (run_axis_E_exporter_pair.py) compares two exporters' versions of
CSE-CIC-IDS2018 that were sampled independently, with flows never matched, so its
Delta_E mixes exporter, sampling, labels and feature mapping. This run is the
controlled alternative the protocol already specifies: one network, one exporter
*software*, one configuration change, and a matched control over the same gap.

    cross_regime     train W5-8  (pre-change)   val W9   test W11-14 (post-change)
    control          train W11-14 (post-change) val W15  test W17-20 (post-change)

Both have a three-week gap between the end of training and the start of testing
(W10 is the change week and is used nowhere; W16 is skipped to match it). For each
pair the drop is the in-regime reference minus the test score,

    drop(pair) = F1(val) - F1(test)

and the reported quantity subtracts ordinary temporal drift from the cross-regime
drop:

    delta_E_natural = drop(cross_regime) - drop(control_within_regime)

A positive delta_E_natural is exporter-attributable degradation over and above the
drift the control measures. A value near zero says the week-10 change did not move
these models, which is a result and is reported as one.

Both pairs are scored on the same class set (services present in all six window
sets), so the two drops are comparable and the subtraction is meaningful.

RUN
    cd papers/networking/2026-netdrift-bench-generalization/code
    python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt   # needs Python >= 3.10
    ./.venv/bin/python run_axis_E_natural.py --smoke     # pipeline check, 20k caps
    ./.venv/bin/python run_axis_E_natural.py             # full run
Outputs: results/axis_E_natural/
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd

from netdrift.paths import data_path
from netdrift.evaluate import SEEDS, macro_f1, wilcoxon_holm, Scorecard, Timer
from netdrift.hygiene import dedup_across
from netdrift.splits import load_split

# Same caps as Axis T, so the two CESNET runs are comparable (disclosed in the paper).
TRAIN_CAP = 300_000
TEST_CAP = 200_000
KNN_FIT_CAP = 100_000
KNN_TEST_CAP = 50_000
LABEL = "APP"
PAIRS = ("cross_regime", "control_within_regime")

# Imported from the Axis T runner so the two CESNET experiments cannot drift apart.
from run_axis_T_cesnet import dates_for, load_window_df, stratified_cap, make_models


def load_pair(ds, ds_cls, spec, smoke):
    """Load train/val/test frames for one pair of the natural experiment."""
    weeks = {k: list(spec[k]) for k in ("train", "val", "test")}
    if smoke:
        weeks = {k: v[:1] for k, v in weeks.items()}
    kwargs = dict(
        need_train_set=True, need_val_set=True, need_test_set=True,
        val_approach="validation-dates",
        train_period_name="ndb-nat-train", train_dates=dates_for(ds_cls, weeks["train"]),
        val_period_name="ndb-nat-val", val_dates=dates_for(ds_cls, weeks["val"]),
        test_period_name="ndb-nat-test", test_dates=dates_for(ds_cls, weeks["test"]),
    )
    train = load_window_df(ds, kwargs, "train")
    val = load_window_df(ds, kwargs, "val")
    test = load_window_df(ds, kwargs, "test")
    return {"train": train, "val": val, "test": test, "weeks": weeks}


def clean_numeric(frames, feats):
    for df in frames:
        block = df[feats].astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[feats] = block.clip(-1e15, 1e15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=data_path("data"))
    ap.add_argument("--size", default="S")
    ap.add_argument("--splits", default="splits/axis_E_cesnet_natural_experiment.yaml")
    ap.add_argument("--out", default="results/axis_E_natural")
    ap.add_argument("--smoke", action="store_true",
                    help="1 week per window set, 20k caps — pipeline check only")
    args = ap.parse_args()

    from cesnet_datazoo.datasets import CESNET_TLS_Year22
    sd = load_split(args.splits)
    if sd.axis != "E" or not sd.raw.get("pairs"):
        raise SystemExit(f"{args.splits}: expected an Axis E split with 'pairs'")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    global TRAIN_CAP, TEST_CAP
    if args.smoke:
        TRAIN_CAP, TEST_CAP = 20_000, 20_000
        print("== SMOKE MODE: 1 week per window set, 20k caps ==")

    print(f"== Init CESNET-TLS-Year22 size={args.size} ==")
    ds = CESNET_TLS_Year22(data_root=args.data_root, size=args.size, silent=True)

    data = {}
    for pair in PAIRS:
        print(f"== Loading pair: {pair} ==")
        with Timer() as t:
            data[pair] = load_pair(ds, CESNET_TLS_Year22, sd.raw["pairs"][pair], args.smoke)
        d = data[pair]
        print(f"   weeks {d['weeks']}")
        print(f"   train={len(d['train']):,}  val={len(d['val']):,}  test={len(d['test']):,}"
              f"   ({t.seconds:.0f}s)")
        d["load_seconds"] = t.seconds

    # One class set for both pairs, so the two drops are comparable.
    sets = [set(data[p][k][LABEL]) for p in PAIRS for k in ("train", "val", "test")]
    classes = set.intersection(*sets)
    dropped = sorted(set.union(*sets) - classes)
    (out / "dropped_classes.json").write_text(json.dumps(
        {"n_kept": len(classes), "n_dropped": len(dropped),
         "dropped": [str(x) for x in dropped],
         "note": "services present in all six window sets of both pairs"}, indent=2))
    print(f"classes kept={len(classes)} dropped={len(dropped)}")

    feats = None
    for pair in PAIRS:
        d = data[pair]
        for k in ("train", "val", "test"):
            d[k] = d[k][d[k][LABEL].isin(classes)]
        if feats is None:
            feats = [c for c in d["train"].columns
                     if c != LABEL and pd.api.types.is_numeric_dtype(d["train"][c])]
            print(f"numeric features={len(feats)}")
        clean_numeric((d["train"], d["val"], d["test"]), feats)

        # H1: no val/test row may repeat a training feature vector.
        d["val"], rv = dedup_across(d["train"], d["val"], feats)
        d["test"], rt = dedup_across(d["train"], d["test"], feats)
        rv.save(out / f"dedup_{pair}_val.json")
        rt.save(out / f"dedup_{pair}_test.json")
        print(f"   {pair}: dedup val -{rv.n_before - rv.n_after:,}  test -{rt.n_before - rt.n_after:,}")
        d["val"] = stratified_cap(d["val"], LABEL, TEST_CAP, 0)
        d["test"] = stratified_cap(d["test"], LABEL, TEST_CAP, 0)

    results, per_seed_drop = {}, {}
    for mname in ("rf", "knn", "logreg"):
        row, drops = {}, {}
        for pair in PAIRS:
            d = data[pair]
            Xv, yv = d["val"][feats].to_numpy(), d["val"][LABEL].to_numpy()
            Xt, yt = d["test"][feats].to_numpy(), d["test"][LABEL].to_numpy()
            f1v, f1t, fits = [], [], []
            for seed in SEEDS:
                tr = stratified_cap(d["train"], LABEL, TRAIN_CAP, seed)
                Xtr, ytr = tr[feats].to_numpy(), tr[LABEL].to_numpy()
                if mname == "knn" and len(Xtr) > KNN_FIT_CAP:
                    idx = np.random.default_rng(seed).choice(len(Xtr), KNN_FIT_CAP, replace=False)
                    Xtr, ytr = Xtr[idx], ytr[idx]
                model = make_models(seed)[mname]
                with Timer() as t:
                    model.fit(Xtr, ytr)
                fits.append(t.seconds)
                for X, y, acc in ((Xv, yv, f1v), (Xt, yt, f1t)):
                    if mname == "knn" and len(X) > KNN_TEST_CAP:
                        ti = np.random.default_rng(seed).choice(len(X), KNN_TEST_CAP, replace=False)
                        X, y = X[ti], y[ti]
                    acc.append(macro_f1(y, model.predict(X)))
            drops[pair] = [a - b for a, b in zip(f1v, f1t)]
            row[pair] = {"f1_val": float(np.mean(f1v)), "f1_val_std": float(np.std(f1v)),
                         "f1_test": float(np.mean(f1t)), "f1_test_std": float(np.std(f1t)),
                         "drop": float(np.mean(f1v) - np.mean(f1t)),
                         "drop_std": float(np.std(drops[pair])),
                         "train_s": float(np.mean(fits))}
            print(f"{mname:7s} {pair:22s} val {np.mean(f1v):.4f}  test {np.mean(f1t):.4f}  "
                  f"drop {np.mean(f1v)-np.mean(f1t):+.4f}")
        per_seed = [c - k for c, k in zip(drops["cross_regime"], drops["control_within_regime"])]
        row["delta_E_natural"] = float(np.mean(per_seed))
        row["delta_E_natural_std"] = float(np.std(per_seed))
        row["delta_E_natural_per_seed"] = [float(x) for x in per_seed]
        results[mname] = row
        per_seed_drop[mname] = per_seed
        print(f"{mname:7s} {'delta_E_natural':22s} {np.mean(per_seed):+.4f} "
              f"±{np.std(per_seed):.4f}  (per seed: {[round(x, 4) for x in per_seed]})")

    (out / "significance.json").write_text(json.dumps(
        {"delta_E_natural_between_models": wilcoxon_holm(per_seed_drop),
         "note": "Compares models, not the effect against zero. With 5 seeds the smallest "
                 "two-sided p this test can return is 0.0625, so nothing here can reach 0.05."},
        indent=2))

    lines = ["NetDrift-Bench Axis E natural experiment (CESNET-TLS-Year22, week-10 change) "
             "— protocol v0.2",
             f"classes={len(classes)}  smoke={args.smoke}  "
             f"caps: train={TRAIN_CAP:,} test={TEST_CAP:,}", ""]
    for m, r in results.items():
        c, k = r["cross_regime"], r["control_within_regime"]
        lines.append(
            f"{m:7s} cross-regime drop {c['drop']:+.4f} (val {c['f1_val']:.4f} -> test {c['f1_test']:.4f})  "
            f"control drop {k['drop']:+.4f} (val {k['f1_val']:.4f} -> test {k['f1_test']:.4f})  "
            f"delta_E_natural {r['delta_E_natural']:+.4f} ±{r['delta_E_natural_std']:.4f}")
        card = Scorecard(model=m, task="tls_service_multiclass_cesnet_week10")
        card.delta_E = r["delta_E_natural"]
        card.base_rate_provenance = (
            f"sampled_with_policy(CESNET); {len(classes)} classes common to all six window sets; "
            "no rebalancing")
        card.train_seconds = float(np.mean([c["train_s"], k["train_s"]]))
        card.hardware = platform.platform()
        card.extras = {"experiment": "week-10 exporter change, matched control",
                       "definition": "delta_E_natural = drop(cross_regime) - drop(control); "
                                     "drop = F1(val) - F1(test)",
                       "train_cap": TRAIN_CAP, "test_cap": TEST_CAP,
                       "knn_caps": [KNN_FIT_CAP, KNN_TEST_CAP],
                       "smoke": args.smoke,
                       "weeks": {p: data[p]["weeks"] for p in PAIRS},
                       "load_seconds": {p: data[p]["load_seconds"] for p in PAIRS},
                       "detail": r}
        card.save(out)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
