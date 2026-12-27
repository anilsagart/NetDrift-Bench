#!/usr/bin/env python3
"""
NetDrift-Bench — first baseline run: Axis X (cross-network) on the NF-V2 pair.
Implements splits/axis_X_nfv2_pair.yaml under protocol v0.2.

Models: RandomForest, k-NN (the embarrassment baseline), LogisticRegression.
For each direction (train A → test B, train B → test A) and within-reference
holdout: 5 seeds, H1 dedup across boundaries, identifier guard, macro-F1 with
bootstrap CI, TPR at FPR=0.1%, Wilcoxon+Holm across models, scorecard JSONs.

Usage (from the netdrift/ folder, venv active):
  python run_axis_X_nfv2.py --max-rows 500000   # data root from $NETDRIFT_DATA
Outputs: results/axis_X/*.json + results/axis_X/summary.txt
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from netdrift.paths import data_path
from netdrift.data import load_nfv2, find_nfv2_csv, feature_columns, clean_features, NFV2_LABEL
from netdrift.hygiene import dedup_across, dedup_within, drop_identifiers
from netdrift.evaluate import (SEEDS, macro_f1, fpr_at_threshold, bootstrap_ci,
                               wilcoxon_holm, Scorecard, Timer)
from netdrift.splits import load_split

KNN_FIT_CAP = 100_000   # k-NN memory/latency guard; disclosed in scorecard extras
KNN_TEST_CAP = 50_000   # k-NN scored on a per-seed random test subsample; disclosed


def make_models(seed):
    return {
        "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "knn": Pipeline([("sc", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]),
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=1000, random_state=seed))]),
    }


def fit_predict(name, model, Xtr, ytr, Xte, yte, seed):
    """Returns (y_eval, pred, score, fit_s, inf_s). For k-NN, evaluation uses a
    per-seed random test subsample (KNN_TEST_CAP) — O(n_train*n_test) cost guard,
    disclosed in scorecard extras."""
    rng = np.random.default_rng(seed)
    if name == "knn" and len(Xtr) > KNN_FIT_CAP:
        idx = rng.choice(len(Xtr), KNN_FIT_CAP, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    if name == "knn" and len(Xte) > KNN_TEST_CAP:
        tidx = rng.choice(len(Xte), KNN_TEST_CAP, replace=False)
        Xte, yte = Xte[tidx], yte[tidx]
    with Timer() as t_fit:
        model.fit(Xtr, ytr)
    with Timer() as t_inf:
        pred = model.predict(Xte)
        score = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else pred
    return yte, pred, score, t_fit.seconds, t_inf.seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfv2-root", default=data_path("nfv2"))
    ap.add_argument("--max-rows", type=int, default=500_000,
                    help="Stratified row cap per dataset (disclosed in scorecards)")
    ap.add_argument("--out", default="results/axis_X")
    ap.add_argument("--splits", default="splits/axis_X_nfv2_pair.yaml")
    args = ap.parse_args()

    sd = load_split(args.splits)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print("== Loading NF-V2 pair ==")
    A = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-UNSW-NB15-v2"), max_rows=args.max_rows)
    B = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-CSE-CIC-IDS2018-v2"), max_rows=args.max_rows)
    A, B = drop_identifiers(A), drop_identifiers(B)
    feats = sorted(set(feature_columns(A)) & set(feature_columns(B)))
    print(f"A={len(A):,} rows  B={len(B):,} rows  shared numeric features={len(feats)}")
    A, B = clean_features(A, feats), clean_features(B, feats)

    datasets = {"A": A, "B": B}
    settings = []  # (setting_name, train_df, test_df, is_cross)
    for d in sd.raw["directions"]:
        settings.append((f"cross_{d['train']}to{d['test']}", datasets[d["train"]], datasets[d["test"]], True))

    results, per_seed_f1 = {}, {}
    dedup_reports = {}
    for setting, TR, TE, is_cross in settings:
        # H1 across the boundary
        TEc, rep = dedup_across(TR, TE, feats)
        dedup_reports[setting] = rep
        rep.save(out / f"dedup_{setting}.json")
        print(f"[{setting}] dedup: {rep.n_before:,} -> {rep.n_after:,} "
              f"(cross-boundary dups {rep.n_cross_boundary_dups:,})")
        Xtr_all, ytr_all = TR[feats].to_numpy(), TR[NFV2_LABEL].to_numpy()
        Xte, yte = TEc[feats].to_numpy(), TEc[NFV2_LABEL].to_numpy()
        for mname in ("rf", "knn", "logreg"):
            f1s, tprs, fits, infs = [], [], [], []
            y_last, pred_last = None, None
            for seed in SEEDS:
                model = make_models(seed)[mname]
                y_eval, pred, score, tf, ti = fit_predict(mname, model, Xtr_all, ytr_all, Xte, yte, seed)
                f1s.append(macro_f1(y_eval, pred))
                tpr, _ = fpr_at_threshold(y_eval, score, 0.001)
                tprs.append(tpr); fits.append(tf); infs.append(ti)
                y_last, pred_last = y_eval, pred
            ci = bootstrap_ci(y_last, pred_last)
            results.setdefault(mname, {})[setting] = {
                "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                "f1_ci_lastseed": ci, "tpr_at_fpr0.001": float(np.nanmean(tprs)),
                "train_s": float(np.mean(fits)), "infer_s": float(np.mean(infs)),
                "n_test": int(len(yte))}
            per_seed_f1.setdefault(setting, {})[mname] = f1s
            print(f"  {mname:7s} F1 {np.mean(f1s):.4f} ±{np.std(f1s):.4f}  TPR@0.1%FPR {np.nanmean(tprs):.4f}")

    # within-reference: stratified holdout per dataset (NF-V2 has no timestamps; disclosed)
    for key, df in datasets.items():
        df2, _ = dedup_within(df, feats)
        tr, te = train_test_split(df2, test_size=0.2, stratify=df2[NFV2_LABEL], random_state=0)
        te, rep = dedup_across(tr, te, feats)
        Xtr, ytr = tr[feats].to_numpy(), tr[NFV2_LABEL].to_numpy()
        Xte, yte = te[feats].to_numpy(), te[NFV2_LABEL].to_numpy()
        for mname in ("rf", "knn", "logreg"):
            f1s = []
            for seed in SEEDS:
                model = make_models(seed)[mname]
                y_eval, pred, _, _, _ = fit_predict(mname, model, Xtr, ytr, Xte, yte, seed)
                f1s.append(macro_f1(y_eval, pred))
            results.setdefault(mname, {})[f"within_{key}"] = {
                "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)), "n_test": int(len(yte))}
            print(f"[within_{key}] {mname:7s} F1 {np.mean(f1s):.4f} ±{np.std(f1s):.4f}")

    # scorecards + significance
    stats = {s: wilcoxon_holm(m) for s, m in per_seed_f1.items()}
    (out / "significance.json").write_text(json.dumps(stats, indent=2))
    summary = []
    for mname, r in results.items():
        f1_within = np.mean([r[f"within_{k}"]["f1_mean"] for k in datasets])
        f1_cross = np.mean([r[s]["f1_mean"] for s, *_ in [(x[0],) for x in settings]])
        card = Scorecard(model=mname, task="nids_binary_nfv2")
        card.f1_iid = float(f1_within)
        card.delta_X = float(f1_within - f1_cross)
        card.tpr_at_op = float(np.mean([r[s[0]].get("tpr_at_fpr0.001", np.nan) for s in settings]))
        card.base_rate_provenance = "as_shipped_no_rebalancing"
        card.train_seconds = float(np.mean([r[s[0]]["train_s"] for s in settings]))
        card.infer_seconds = float(np.mean([r[s[0]]["infer_s"] for s in settings]))
        card.hardware = platform.platform()
        card.extras = {"max_rows_cap": args.max_rows, "knn_fit_cap": KNN_FIT_CAP,
                       "knn_test_cap": KNN_TEST_CAP, "detail": r}
        card.save(out)
        summary.append(f"{mname:7s} F1_within {f1_within:.4f}  F1_cross {f1_cross:.4f}  ΔX {f1_within - f1_cross:+.4f}")

    txt = "\n".join(["NetDrift-Bench Axis X (NF-V2 pair) — protocol v0.2", *summary])
    (out / "summary.txt").write_text(txt + "\n")
    print("\n" + txt)
    print(f"\nWrote scorecards + reports to {out}/")


if __name__ == "__main__":
    main()
