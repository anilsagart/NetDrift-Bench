#!/usr/bin/env python3
"""
NetDrift-Bench — Axis T (temporal) baseline on CESNET-TLS-Year22.
Implements splits/axis_T_cesnet_year22.yaml under protocol v0.2:
train W-2022-11..18, val W19-20, NEAR W21..28, FAR W45..51 — all post-week-10
regime so drift is never confounded with the exporter change.

Task: multiclass TLS service classification (APP label), flattened PPI +
flow-stats features. Models: RF, k-NN (capped, disclosed), LogisticRegression.
5 seeds via stratified subsampling of the training pool; H1 dedup across
boundaries; class filter = services present in train, NEAR, and FAR.

RUN ON THE MAC (needs the downloaded 6.3 GB S-variant h5):
  cd netdrift
  source .venv/bin/activate
  pip install scikit-learn scipy pyyaml
  python run_axis_T_cesnet.py --smoke        # ~2-min sanity check first
  python run_axis_T_cesnet.py                # full run (expect 1-3 h)
Outputs: results/axis_T/
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from netdrift.paths import data_path
from netdrift.evaluate import SEEDS, macro_f1, wilcoxon_holm, Scorecard, Timer
from netdrift.hygiene import dedup_across
from netdrift.splits import load_split

TRAIN_CAP = 300_000     # stratified per-seed subsample of the train pool (disclosed)
TEST_CAP = 200_000      # evaluation subsample per test window set (disclosed)
KNN_FIT_CAP = 100_000
KNN_TEST_CAP = 50_000
LABEL = "APP"


def dates_for(ds_cls, weeks):
    return [d for w in weeks for d in ds_cls.time_periods[w]]


def load_window_df(dataset, cfg_kwargs, which):
    """Initialize dataset with a config and pull one dataframe."""
    from cesnet_datazoo.config import DatasetConfig
    cfg = DatasetConfig(dataset=dataset, **cfg_kwargs)
    dataset.set_dataset_config_and_initialize(cfg)
    if which == "train":
        return dataset.get_train_df(flatten_ppi=True)
    if which == "val":
        return dataset.get_val_df(flatten_ppi=True)
    return dataset.get_test_df(flatten_ppi=True)


def stratified_cap(df, label, cap, seed):
    if len(df) <= cap:
        return df
    keep = []
    n = len(df)
    for _, g in df.groupby(label):
        k = min(len(g), max(1, int(round(len(g) / n * cap))))
        keep.append(g.sample(k, random_state=seed))
    return pd.concat(keep, ignore_index=True)


def make_models(seed):
    return {
        "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "knn": Pipeline([("sc", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]),
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=300, random_state=seed))]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=data_path("data"))
    ap.add_argument("--size", default="S")
    ap.add_argument("--splits", default="splits/axis_T_cesnet_year22.yaml")
    ap.add_argument("--out", default="results/axis_T")
    ap.add_argument("--smoke", action="store_true",
                    help="1-week train, 1-week NEAR/FAR, 20k caps — quick pipeline check")
    args = ap.parse_args()

    from cesnet_datazoo.datasets import CESNET_TLS_Year22
    sd = load_split(args.splits)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    wins = {k: sd.windows(k) for k in ("train", "val", "test_near", "test_far")}
    global TRAIN_CAP, TEST_CAP
    if args.smoke:
        wins = {"train": wins["train"][:1], "val": wins["val"][:1],
                "test_near": wins["test_near"][:1], "test_far": wins["test_far"][:1]}
        TRAIN_CAP, TEST_CAP = 20_000, 20_000
        print("== SMOKE MODE ==")

    print(f"== Init CESNET-TLS-Year22 size={args.size} ==")
    ds = CESNET_TLS_Year22(data_root=args.data_root, size=args.size, silent=True)

    common = dict(need_train_set=True, need_val_set=True, need_test_set=True,
                  val_approach="validation-dates",
                  train_period_name="ndb-train", train_dates=dates_for(CESNET_TLS_Year22, wins["train"]),
                  val_period_name="ndb-val", val_dates=dates_for(CESNET_TLS_Year22, wins["val"]))

    print("== Loading train/val + NEAR ==")
    near_kwargs = dict(common, test_period_name="ndb-near",
                       test_dates=dates_for(CESNET_TLS_Year22, wins["test_near"]))
    train_df = load_window_df(ds, near_kwargs, "train")
    near_df = load_window_df(ds, near_kwargs, "test")   # same init, test df
    print(f"train={len(train_df):,}  NEAR={len(near_df):,}")
    print("== Loading FAR ==")
    far_kwargs = dict(common, test_period_name="ndb-far",
                      test_dates=dates_for(CESNET_TLS_Year22, wins["test_far"]))
    far_df = load_window_df(ds, far_kwargs, "test")
    print(f"FAR={len(far_df):,}")

    # class filter: services present in all windows (protocol; report dropped)
    classes = set(train_df[LABEL]) & set(near_df[LABEL]) & set(far_df[LABEL])
    dropped = sorted((set(train_df[LABEL]) | set(near_df[LABEL]) | set(far_df[LABEL])) - classes)
    (out / "dropped_classes.json").write_text(json.dumps({"n_kept": len(classes), "dropped": [str(d) for d in dropped]}, indent=2))
    train_df = train_df[train_df[LABEL].isin(classes)]
    near_df = near_df[near_df[LABEL].isin(classes)]
    far_df = far_df[far_df[LABEL].isin(classes)]
    print(f"classes kept={len(classes)} dropped={len(dropped)}")

    feats = [c for c in train_df.columns
             if c != LABEL and pd.api.types.is_numeric_dtype(train_df[c])]
    for df in (train_df, near_df, far_df):
        block = df[feats].astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[feats] = block.clip(-1e15, 1e15)
    print(f"numeric features={len(feats)}")

    # H1 dedup across boundaries + test caps
    near_df, rep_n = dedup_across(train_df, near_df, feats); rep_n.save(out / "dedup_near.json")
    far_df, rep_f = dedup_across(train_df, far_df, feats); rep_f.save(out / "dedup_far.json")
    print(f"dedup NEAR: -{rep_n.n_before - rep_n.n_after:,}  FAR: -{rep_f.n_before - rep_f.n_after:,}")
    near_df = stratified_cap(near_df, LABEL, TEST_CAP, 0)
    far_df = stratified_cap(far_df, LABEL, TEST_CAP, 0)

    results, per_seed = {}, {"near": {}, "far": {}}
    Xn, yn = near_df[feats].to_numpy(), near_df[LABEL].to_numpy()
    Xf, yf = far_df[feats].to_numpy(), far_df[LABEL].to_numpy()
    for mname in ("rf", "knn", "logreg"):
        f1n, f1f, fits = [], [], []
        for seed in SEEDS:
            tr = stratified_cap(train_df, LABEL, TRAIN_CAP, seed)
            Xtr, ytr = tr[feats].to_numpy(), tr[LABEL].to_numpy()
            if mname == "knn" and len(Xtr) > KNN_FIT_CAP:
                idx = np.random.default_rng(seed).choice(len(Xtr), KNN_FIT_CAP, replace=False)
                Xtr, ytr = Xtr[idx], ytr[idx]
            model = make_models(seed)[mname]
            with Timer() as t:
                model.fit(Xtr, ytr)
            fits.append(t.seconds)
            for tag, X, y, acc in (("near", Xn, yn, f1n), ("far", Xf, yf, f1f)):
                if mname == "knn" and len(X) > KNN_TEST_CAP:
                    ti = np.random.default_rng(seed).choice(len(X), KNN_TEST_CAP, replace=False)
                    X, y = X[ti], y[ti]
                acc.append(macro_f1(y, model.predict(X)))
        results[mname] = {"f1_near": float(np.mean(f1n)), "f1_near_std": float(np.std(f1n)),
                          "f1_far": float(np.mean(f1f)), "f1_far_std": float(np.std(f1f)),
                          "delta_T": float(np.mean(f1n) - np.mean(f1f)),
                          "train_s": float(np.mean(fits))}
        per_seed["near"][mname] = f1n; per_seed["far"][mname] = f1f
        print(f"{mname:7s} F1_NEAR {np.mean(f1n):.4f} ±{np.std(f1n):.4f}  "
              f"F1_FAR {np.mean(f1f):.4f} ±{np.std(f1f):.4f}  ΔT {np.mean(f1n)-np.mean(f1f):+.4f}")

    (out / "significance.json").write_text(json.dumps(
        {tag: wilcoxon_holm(m) for tag, m in per_seed.items()}, indent=2))
    lines = ["NetDrift-Bench Axis T (CESNET-TLS-Year22) — protocol v0.2"]
    for m, r in results.items():
        card = Scorecard(model=m, task="tls_service_multiclass_cesnet")
        card.delta_T = r["delta_T"]
        card.base_rate_provenance = "sampled_with_policy(CESNET)"
        card.train_seconds = r["train_s"]; card.hardware = platform.platform()
        card.extras = {"train_cap": TRAIN_CAP, "test_cap": TEST_CAP,
                       "knn_caps": [KNN_FIT_CAP, KNN_TEST_CAP],
                       "smoke": args.smoke, "detail": r}
        card.save(out)
        lines.append(f"{m:7s} F1_NEAR {r['f1_near']:.4f}  F1_FAR {r['f1_far']:.4f}  ΔT {r['delta_T']:+.4f}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
