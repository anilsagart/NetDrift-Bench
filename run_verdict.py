#!/usr/bin/env python3
"""
NetDrift-Bench — the legacy-benchmark verdict experiment (contribution C4).
Two measurements of how much reported performance survives protocol hygiene:

V1 — DEDUP VERDICT (NF-V2, binary NIDS): the field's standard protocol
     (random split, no dedup) vs the same split with H1 dedup across the
     boundary. The gap is score inflation attributable to duplicate leakage.

V2 — LABEL VERDICT (CIC-IDS2017, Engelen-corrected): identical features and
     models evaluated under (a) original-style labels — every non-benign class
     counts as an attack, including flows the corrections mark "- Attempted"
     (i.e., attacks that never succeeded), as the 2017 release labeled them —
     vs (b) corrected labels — attempted flows are not successful attacks.
     The gap is the share of reported detection performance resting on
     disputed labels.

Models: rf, knn (capped, disclosed), logreg. 5 seeds. Binary macro-F1.
RUN ON THE MAC (full data):
  cd netdrift
  source .venv/bin/activate
  python run_verdict.py
Cloud/test runs: pass --nfv2-root/--cic2017-dir pointing at sampled copies.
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
from sklearn.model_selection import train_test_split

from netdrift.paths import data_path
from netdrift.evaluate import SEEDS, macro_f1
from netdrift.hygiene import dedup_across, dedup_within, drop_identifiers
from netdrift.data import load_nfv2, find_nfv2_csv, feature_columns, clean_features, NFV2_LABEL

MODELS = ("rf", "knn", "logreg")
KNN_FIT_CAP, KNN_TEST_CAP = 100_000, 50_000
NFV2_CAP = 500_000
CIC_ROWS_PER_FILE = 120_000


def make_model(name, seed):
    return {
        "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "knn": Pipeline([("sc", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]),
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=500, random_state=seed))]),
    }[name]


def run_models(tr, te, feats, ycol):
    out = {}
    Xtr_a, ytr_a = tr[feats].to_numpy(), tr[ycol].to_numpy()
    Xte_a, yte_a = te[feats].to_numpy(), te[ycol].to_numpy()
    for mname in MODELS:
        f1s = []
        for seed in SEEDS:
            Xtr, ytr, Xte, yte = Xtr_a, ytr_a, Xte_a, yte_a
            rng = np.random.default_rng(seed)
            if mname == "knn":
                if len(Xtr) > KNN_FIT_CAP:
                    i = rng.choice(len(Xtr), KNN_FIT_CAP, replace=False); Xtr, ytr = Xtr[i], ytr[i]
                if len(Xte) > KNN_TEST_CAP:
                    i = rng.choice(len(Xte), KNN_TEST_CAP, replace=False); Xte, yte = Xte[i], yte[i]
            m = make_model(mname, seed)
            m.fit(Xtr, ytr)
            f1s.append(macro_f1(yte, m.predict(Xte)))
        out[mname] = {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}
    return out


def sample_csv(path, target_rows, chunksize=250_000):
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if len(df) > target_rows:
        df = df.iloc[::max(1, len(df) // target_rows)].reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfv2-root", default=data_path("nfv2"))
    ap.add_argument("--cic2017-dir", default=data_path("cic_corrected/CICIDS2017_improved"))
    ap.add_argument("--out", default="results/verdict")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lines = ["NetDrift-Bench verdict experiment — protocol v0.2"]

    # ---------------- V1: dedup verdict on NF-V2 ----------------
    print("== V1: dedup verdict (NF-V2) ==")
    v1 = {}
    for name in ("NF-UNSW-NB15-v2", "NF-CSE-CIC-IDS2018-v2"):
        df = load_nfv2(find_nfv2_csv(args.nfv2_root, name), max_rows=NFV2_CAP)
        df = drop_identifiers(df)
        feats = feature_columns(df)
        df = clean_features(df, feats)
        tr, te = train_test_split(df, test_size=0.2, stratify=df[NFV2_LABEL], random_state=0)
        naive = run_models(tr, te, feats, NFV2_LABEL)                       # field standard
        tr_d, _ = dedup_within(tr, feats)
        te_d, rep = dedup_across(tr_d, te, feats)                           # our protocol
        rep.save(out / f"dedup_{name}.json")
        hygienic = run_models(tr_d, te_d, feats, NFV2_LABEL)
        v1[name] = {"naive": naive, "hygienic": hygienic,
                    "test_rows_removed": rep.n_before - rep.n_after}
        for m in MODELS:
            d = naive[m]["f1_mean"] - hygienic[m]["f1_mean"]
            line = (f"V1 {name} {m:7s} naive {naive[m]['f1_mean']:.4f} -> "
                    f"hygienic {hygienic[m]['f1_mean']:.4f}  inflation {d:+.4f}")
            print("  " + line); lines.append(line)

    # ---------------- V2: label verdict on corrected CIC-IDS2017 ----------------
    print("== V2: label verdict (CIC-IDS2017 corrected) ==")
    files = sorted(Path(args.cic2017_dir).glob("*.csv*"))
    dfs = []
    for f in files:
        d = sample_csv(f, CIC_ROWS_PER_FILE)
        dfs.append(d)
        print(f"  {f.name}: {len(d):,} rows")
    cic = pd.concat(dfs, ignore_index=True)
    lab = cic["Label"].astype(str)
    cic["y_original_style"] = (lab.str.upper() != "BENIGN").astype(int)
    cic["y_corrected"] = ((lab.str.upper() != "BENIGN") &
                          (~lab.str.contains("Attempted", case=False))).astype(int)
    n_disputed = int((cic["y_original_style"] != cic["y_corrected"]).sum())
    id_like = ["id", "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp",
               "Label", "Attempted Category", "y_original_style", "y_corrected"]
    feats = [c for c in cic.columns if c not in id_like]
    cic[feats] = cic[feats].apply(pd.to_numeric, errors="coerce")
    feats = [c for c in feats if pd.api.types.is_numeric_dtype(cic[c])]
    cic = clean_features(cic, feats)
    print(f"  total {len(cic):,} rows, disputed (attempted) {n_disputed:,} "
          f"({n_disputed/len(cic)*100:.2f}%), features {len(feats)}")
    lines.append(f"V2 disputed 'Attempted' flows: {n_disputed:,} of {len(cic):,}")

    v2 = {}
    for ycol, tag in (("y_original_style", "original_style"), ("y_corrected", "corrected")):
        df2, _ = dedup_within(cic, feats)
        tr, te = train_test_split(df2, test_size=0.2, stratify=df2[ycol], random_state=0)
        te, _ = dedup_across(tr, te, feats)
        v2[tag] = run_models(tr, te, feats, ycol)
        for m in MODELS:
            print(f"  [{tag}] {m:7s} F1 {v2[tag][m]['f1_mean']:.4f} ±{v2[tag][m]['f1_std']:.4f}")
    for m in MODELS:
        d = v2["original_style"][m]["f1_mean"] - v2["corrected"][m]["f1_mean"]
        lines.append(f"V2 CIC-IDS2017 {m:7s} original-style {v2['original_style'][m]['f1_mean']:.4f} "
                     f"vs corrected {v2['corrected'][m]['f1_mean']:.4f}  delta {d:+.4f}")

    (out / "verdict_detail.json").write_text(json.dumps(
        {"V1_dedup": v1, "V2_labels": v2, "V2_disputed_rows": n_disputed,
         "hardware": platform.platform()}, indent=2))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
