#!/usr/bin/env python3
"""
NetDrift-Bench — Axis E (cross-exporter) on CSE-CIC-IDS2018 traffic.
Implements splits/axis_E_nfv2_vs_cicflowmeter.yaml under protocol v0.2.

Same underlying traffic, two feature pipelines:
  E1 = CSECICIDS2018_improved (CICFlowMeter features, Engelen-corrected labels)
  E2 = NF-CSE-CIC-IDS2018-v2  (NetFlow-v2 features, as shipped)

Two measurements:
  1. RANK STABILITY: the model set is trained/tested within each representation;
     Kendall's tau between the two model rankings. Rank inversions = the result.
  2. HARMONIZED-SUBSPACE TRANSFER: 7 semantically-mapped features + 3 derived
     ratios exist in both representations; train on one, test on the other.
     delta_E = mean(within) - mean(cross) on this shared subspace.

Task: binary (BENIGN vs attack). Models: rf, knn, logreg, hgb, mlp
(5 models so tau is meaningful). 5 seeds, H1 dedup, disclosed caps.

RUN ON THE MAC:
  cd netdrift
  source .venv/bin/activate
  python run_axis_E_exporter_pair.py --smoke     # quick check
  python run_axis_E_exporter_pair.py             # full (~1-2 h)
"""
import argparse, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from netdrift.paths import data_path
from netdrift.evaluate import SEEDS, macro_f1, Scorecard
from netdrift.hygiene import dedup_across, dedup_within, drop_identifiers
from netdrift.data import load_nfv2, find_nfv2_csv, clean_features, NFV2_LABEL

MODELS = ("rf", "knn", "logreg", "hgb", "mlp")
KNN_FIT_CAP, KNN_TEST_CAP = 100_000, 50_000
ROWS_PER_CIC_FILE = 80_000          # systematic per-day sample (disclosed)
NFV2_CAP = 600_000

# --- harmonized subspace: (common_name, cic_column, cic_transform, nfv2_column) ---
SHARED_MAP = [
    ("dur_ms",    "Flow Duration",              lambda s: s / 1000.0, "FLOW_DURATION_MILLISECONDS"),
    ("fwd_bytes", "Total Length of Fwd Packet", None,                 "IN_BYTES"),
    ("bwd_bytes", "Total Length of Bwd Packet", None,                 "OUT_BYTES"),
    ("fwd_pkts",  "Total Fwd Packet",           None,                 "IN_PKTS"),
    ("bwd_pkts",  "Total Bwd packets",          None,                 "OUT_PKTS"),
    ("pkt_min",   "Packet Length Min",          None,                 "MIN_IP_PKT_LEN"),
    ("pkt_max",   "Packet Length Max",          None,                 "MAX_IP_PKT_LEN"),
]
# NOTE (disclosed): NF-V2 IN_/OUT_ are src->dst / dst->src, matched to CICFlowMeter
# Fwd/Bwd. dur in ms; CICFlowMeter Flow Duration is microseconds.


def derive_common(df):
    eps = 1.0
    df["fwd_bpp"] = df["fwd_bytes"] / (df["fwd_pkts"] + eps)
    df["bwd_bpp"] = df["bwd_bytes"] / (df["bwd_pkts"] + eps)
    df["pkts_per_ms"] = (df["fwd_pkts"] + df["bwd_pkts"]) / (df["dur_ms"] + eps)
    return df


COMMON_FEATS = [m[0] for m in SHARED_MAP] + ["fwd_bpp", "bwd_bpp", "pkts_per_ms"]


def sample_csv(path, target_rows, chunksize=250_000):
    """Systematic sample across the whole file (day files are chronological)."""
    parts, seen = [], 0
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        seen += len(chunk)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if len(df) > target_rows:
        step = max(1, len(df) // target_rows)
        df = df.iloc[::step].reset_index(drop=True)
    return df


def load_cic(cic_dir, rows_per_file, smoke=False):
    files = sorted(Path(cic_dir).glob("*.csv"))
    if smoke:
        files = files[:2]
    if not files:
        raise FileNotFoundError(f"no CSVs in {cic_dir}")
    dfs = []
    for f in files:
        d = sample_csv(f, rows_per_file)
        dfs.append(d)
        print(f"  {f.name}: {len(d):,} rows sampled")
    df = pd.concat(dfs, ignore_index=True)
    df["y"] = (df["Label"].astype(str).str.upper() != "BENIGN").astype(int)
    return df


def to_common(df, which):
    out = pd.DataFrame()
    for cname, cic_col, tf, nf_col in SHARED_MAP:
        if which == "cic":
            col = pd.to_numeric(df[cic_col], errors="coerce")
            out[cname] = tf(col) if tf else col
        else:
            out[cname] = pd.to_numeric(df[nf_col], errors="coerce")
    out = derive_common(out)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e15, 1e15)
    out["y"] = df["y"].to_numpy()
    return out


def make_model(name, seed):
    return {
        "rf": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "knn": Pipeline([("sc", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]),
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=500, random_state=seed))]),
        "hgb": HistGradientBoostingClassifier(random_state=seed),
        "mlp": Pipeline([("sc", StandardScaler()),
                         ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60,
                                               random_state=seed))]),
    }[name]


def eval_setting(train_df, test_df, feats, label, out, tag):
    test_df, rep = dedup_across(train_df, test_df, feats)
    rep.save(out / f"dedup_{tag}.json")
    Xtr_all, ytr_all = train_df[feats].to_numpy(), train_df[label].to_numpy()
    Xte_all, yte_all = test_df[feats].to_numpy(), test_df[label].to_numpy()
    res = {}
    for mname in MODELS:
        f1s = []
        for seed in SEEDS:
            Xtr, ytr, Xte, yte = Xtr_all, ytr_all, Xte_all, yte_all
            rng = np.random.default_rng(seed)
            if mname == "knn":
                if len(Xtr) > KNN_FIT_CAP:
                    i = rng.choice(len(Xtr), KNN_FIT_CAP, replace=False); Xtr, ytr = Xtr[i], ytr[i]
                if len(Xte) > KNN_TEST_CAP:
                    i = rng.choice(len(Xte), KNN_TEST_CAP, replace=False); Xte, yte = Xte[i], yte[i]
            m = make_model(mname, seed)
            m.fit(Xtr, ytr)
            f1s.append(macro_f1(yte, m.predict(Xte)))
        res[mname] = {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)), "per_seed": f1s}
        print(f"  [{tag}] {mname:7s} F1 {np.mean(f1s):.4f} ±{np.std(f1s):.4f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cic-dir", default=data_path("cic_corrected/CSECICIDS2018_improved"))
    ap.add_argument("--nfv2-root", default=data_path("nfv2"))
    ap.add_argument("--out", default="results/axis_E")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows_per_file = 15_000 if args.smoke else ROWS_PER_CIC_FILE
    nfv2_cap = 100_000 if args.smoke else NFV2_CAP
    if args.smoke:
        print("== SMOKE MODE ==")

    print("== Loading E1 (CICFlowMeter, corrected) ==")
    e1 = load_cic(args.cic_dir, rows_per_file, args.smoke)
    print(f"E1 total {len(e1):,}  attack share {e1['y'].mean():.3f}")

    print("== Loading E2 (NetFlow-v2) ==")
    e2 = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-CSE-CIC-IDS2018-v2"), max_rows=nfv2_cap)
    e2 = drop_identifiers(e2)
    e2["y"] = e2[NFV2_LABEL].astype(int)
    print(f"E2 total {len(e2):,}  attack share {e2['y'].mean():.3f}")

    # ---------- Measurement 1: rank stability within each representation ----------
    print("== M1: within-representation rankings (native features) ==")
    # E1 native numeric features
    e1_id_like = ["id", "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp",
                  "Label", "Attempted Category", "y"]
    e1_feats = [c for c in e1.columns if c not in e1_id_like]
    e1[e1_feats] = e1[e1_feats].apply(pd.to_numeric, errors="coerce")
    e1_feats = [c for c in e1_feats if pd.api.types.is_numeric_dtype(e1[c])]
    e1 = clean_features(e1, e1_feats)
    e2_feats = [c for c in e2.columns if c not in ("y", NFV2_LABEL, "Attack")
                and pd.api.types.is_numeric_dtype(e2[c])]
    e2 = clean_features(e2, e2_feats)

    within = {}
    for tag, df, feats in (("E1_cicflowmeter", e1, e1_feats), ("E2_netflowv2", e2, e2_feats)):
        df2, _ = dedup_within(df, feats)
        tr, te = train_test_split(df2, test_size=0.2, stratify=df2["y"], random_state=0)
        within[tag] = eval_setting(tr, te, feats, "y", out, f"within_{tag}")

    rank1 = sorted(MODELS, key=lambda m: -within["E1_cicflowmeter"][m]["f1_mean"])
    rank2 = sorted(MODELS, key=lambda m: -within["E2_netflowv2"][m]["f1_mean"])
    tau, tau_p = kendalltau([rank1.index(m) for m in MODELS], [rank2.index(m) for m in MODELS])
    print(f"ranking E1: {rank1}\nranking E2: {rank2}\nKendall tau = {tau:.3f} (p={tau_p:.3f})")

    # ---------- Measurement 2: harmonized-subspace transfer ----------
    print("== M2: harmonized-subspace transfer (10 common features) ==")
    c1, c2 = to_common(e1, "cic"), to_common(e2, "nfv2")
    transfer = {}
    for tag, tr_df, te_df in (("E1toE2", c1, c2), ("E2toE1", c2, c1)):
        transfer[tag] = eval_setting(tr_df, te_df, COMMON_FEATS, "y", out, f"cross_{tag}")
    wc = {}
    for tag, df in (("E1", c1), ("E2", c2)):
        df2, _ = dedup_within(df, COMMON_FEATS)
        tr, te = train_test_split(df2, test_size=0.2, stratify=df2["y"], random_state=0)
        wc[tag] = eval_setting(tr, te, COMMON_FEATS, "y", out, f"withincommon_{tag}")

    # ---------- summary + scorecards ----------
    lines = ["NetDrift-Bench Axis E (exporter pair, CSE-CIC-2018) — protocol v0.2",
             f"ranking E1(CICFlowMeter): {rank1}",
             f"ranking E2(NetFlow-v2):  {rank2}",
             f"Kendall tau = {tau:.3f}"]
    for m in MODELS:
        f1_within_common = np.mean([wc["E1"][m]["f1_mean"], wc["E2"][m]["f1_mean"]])
        f1_cross = np.mean([transfer["E1toE2"][m]["f1_mean"], transfer["E2toE1"][m]["f1_mean"]])
        delta_E = f1_within_common - f1_cross
        card = Scorecard(model=m, task="nids_binary_exporter_pair")
        card.delta_E = float(delta_E); card.tau_E = float(tau)
        card.f1_iid = float(f1_within_common)
        card.base_rate_provenance = "E1 corrected labels; E2 as shipped; no rebalancing"
        card.hardware = platform.platform()
        card.extras = {"within_native": {k: v[m] for k, v in within.items()},
                       "within_common": {k: v[m] for k, v in wc.items()},
                       "transfer": {k: v[m] for k, v in transfer.items()},
                       "rows_per_cic_file": rows_per_file, "nfv2_cap": nfv2_cap,
                       "smoke": args.smoke, "common_features": COMMON_FEATS}
        card.save(out)
        lines.append(f"{m:7s} F1_within(common) {f1_within_common:.4f}  F1_cross {f1_cross:.4f}  ΔE {delta_E:+.4f}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
