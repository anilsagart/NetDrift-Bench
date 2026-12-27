#!/usr/bin/env python3
"""
NetDrift-Bench — transformer-class baselines (reviewer-proofing run).
Adds 'ftt' (FTTransformerLite) scorecards to Axes X and E under the identical
protocol used for the classical baselines. Axis T PPI-transformer: --axis T
(requires CESNET data; run on the Mac).

Scope note for the paper (§6): payload-pretrained transformers (ET-BERT/YaTC)
require raw packet bytes that no flow-feature corpus ships; the transformer
baselines here are modality-matched (feature-tokenizer for tabular, packet-
sequence encoder for CESNET PPI).

RUN ON THE MAC:
  pip install torch
  python run_transformer_baselines.py --axis X
  python run_transformer_baselines.py --axis E
Outputs merge into results/axis_{X,E}/ as scorecard_ftt_*.json + summary_ftt.txt
"""
import argparse, platform
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

from netdrift.paths import data_path
from netdrift.evaluate import SEEDS, macro_f1, Scorecard
from netdrift.hygiene import dedup_across, dedup_within, drop_identifiers
from netdrift.data import load_nfv2, find_nfv2_csv, feature_columns, clean_features, NFV2_LABEL
from netdrift.transformers import train_tabular, predict_tabular, DEVICE

EPOCHS = 15


def run_setting(tr, te, feats, ycol, n_classes, seeds=SEEDS, epochs=EPOCHS):
    Xtr_all, ytr_all = tr[feats].to_numpy(np.float64), tr[ycol].to_numpy()
    Xte, yte = te[feats].to_numpy(np.float64), te[ycol].to_numpy()
    tr2, val = train_test_split(np.arange(len(Xtr_all)), test_size=0.1,
                                stratify=ytr_all, random_state=0)
    f1s = []
    for seed in seeds:
        model, std = train_tabular(Xtr_all[tr2], ytr_all[tr2], Xtr_all[val], ytr_all[val],
                                   n_classes, seed, epochs=epochs)
        pred = predict_tabular(model, std, Xte)
        f1s.append(macro_f1(yte, pred))
        print(f"    seed {seed}: F1 {f1s[-1]:.4f}")
    return {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)), "per_seed": f1s}


def axis_X(args, out):
    A = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-UNSW-NB15-v2"), max_rows=args.max_rows)
    B = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-CSE-CIC-IDS2018-v2"), max_rows=args.max_rows)
    A, B = drop_identifiers(A), drop_identifiers(B)
    feats = sorted(set(feature_columns(A)) & set(feature_columns(B)))
    A, B = clean_features(A, feats), clean_features(B, feats)
    res = {}
    for tag, TR, TE in (("cross_AtoB", A, B), ("cross_BtoA", B, A)):
        TEc, _ = dedup_across(TR, TE, feats)
        print(f"  [{tag}]")
        res[tag] = run_setting(TR, TEc, feats, NFV2_LABEL, 2)
    for tag, df in (("within_A", A), ("within_B", B)):
        d2, _ = dedup_within(df, feats)
        tr, te = train_test_split(d2, test_size=0.2, stratify=d2[NFV2_LABEL], random_state=0)
        te, _ = dedup_across(tr, te, feats)
        print(f"  [{tag}]")
        res[tag] = run_setting(tr, te, feats, NFV2_LABEL, 2)
    f1_within = np.mean([res["within_A"]["f1_mean"], res["within_B"]["f1_mean"]])
    f1_cross = np.mean([res["cross_AtoB"]["f1_mean"], res["cross_BtoA"]["f1_mean"]])
    card = Scorecard(model="ftt", task="nids_binary_nfv2")
    card.f1_iid = float(f1_within); card.delta_X = float(f1_within - f1_cross)
    card.hardware = f"{platform.platform()} / {DEVICE}"
    card.extras = {"detail": res, "epochs": EPOCHS, "max_rows": args.max_rows}
    card.save(out)
    line = f"ftt     F1_within {f1_within:.4f}  F1_cross {f1_cross:.4f}  ΔX {f1_within-f1_cross:+.4f}"
    (out / "summary_ftt.txt").write_text(line + "\n")
    print(line)


def axis_E(args, out):
    import run_axis_E_exporter_pair as E
    e1 = E.load_cic(args.cic_dir, 15_000 if args.smoke else E.ROWS_PER_CIC_FILE, args.smoke)
    e2 = load_nfv2(find_nfv2_csv(args.nfv2_root, "NF-CSE-CIC-IDS2018-v2"),
                   max_rows=100_000 if args.smoke else E.NFV2_CAP)
    e2 = drop_identifiers(e2); e2["y"] = e2[NFV2_LABEL].astype(int)
    c1, c2 = E.to_common(e1, "cic"), E.to_common(e2, "nfv2")
    res = {}
    for tag, TR, TE in (("cross_E1toE2", c1, c2), ("cross_E2toE1", c2, c1)):
        TEc, _ = dedup_across(TR, TE, E.COMMON_FEATS)
        print(f"  [{tag}]")
        res[tag] = run_setting(TR, TEc, E.COMMON_FEATS, "y", 2)
    wc = {}
    for tag, df in (("E1", c1), ("E2", c2)):
        d2, _ = dedup_within(df, E.COMMON_FEATS)
        tr, te = train_test_split(d2, test_size=0.2, stratify=d2["y"], random_state=0)
        te, _ = dedup_across(tr, te, E.COMMON_FEATS)
        print(f"  [within_{tag}]")
        wc[tag] = run_setting(tr, te, E.COMMON_FEATS, "y", 2)
    f1_within = np.mean([wc["E1"]["f1_mean"], wc["E2"]["f1_mean"]])
    f1_cross = np.mean([res["cross_E1toE2"]["f1_mean"], res["cross_E2toE1"]["f1_mean"]])
    card = Scorecard(model="ftt", task="nids_binary_exporter_pair")
    card.f1_iid = float(f1_within); card.delta_E = float(f1_within - f1_cross)
    card.hardware = f"{platform.platform()} / {DEVICE}"
    card.extras = {"within_common": wc, "transfer": res, "epochs": EPOCHS, "smoke": args.smoke}
    card.save(out)
    line = f"ftt     F1_within(common) {f1_within:.4f}  F1_cross {f1_cross:.4f}  ΔE {f1_within-f1_cross:+.4f}"
    (out / "summary_ftt.txt").write_text(line + "\n")
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=["X", "E"])
    ap.add_argument("--nfv2-root", default=data_path("nfv2"))
    ap.add_argument("--cic-dir", default=data_path("cic_corrected/CSECICIDS2018_improved"))
    ap.add_argument("--max-rows", type=int, default=500_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(f"results/axis_{args.axis}"); out.mkdir(parents=True, exist_ok=True)
    print(f"== FT-Transformer baseline, Axis {args.axis}, device={DEVICE} ==")
    (axis_X if args.axis == "X" else axis_E)(args, out)


if __name__ == "__main__":
    main()
