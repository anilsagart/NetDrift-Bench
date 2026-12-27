#!/usr/bin/env python3
"""
NetDrift-Bench — CESNET dataset profiler (Axis T raw material).
Downloads (on first use) and profiles a CESNET DataZoo dataset:
time periods, classes, per-week sample counts, features.
Writes profiles/<dataset>_<size>.json + a readable .txt summary.

Usage:
  python profile_cesnet.py --dataset TLS22       --size XS
  python profile_cesnet.py --dataset QUIC22      --size S
  python profile_cesnet.py --dataset TLS_YEAR22  --size ORIG
"""
import argparse, json, sys, traceback
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="TLS22",
                    choices=["TLS22", "QUIC22", "TLS_YEAR22", "QUICEXT_25"])
    ap.add_argument("--size", default="XS",
                    help="Dataset size variant: XS/S/M/L/ORIG (not all sizes exist for all datasets)")
    ap.add_argument("--data-root", default="./data",
                    help="Where DataZoo stores downloaded data")
    ap.add_argument("--sample-weeks", type=int, default=4,
                    help="How many weekly periods to count flows for (0 = skip counts)")
    args = ap.parse_args()

    from cesnet_datazoo.datasets import (CESNET_TLS22, CESNET_QUIC22,
                                         CESNET_TLS_Year22, CESNET_QUICEXT_25)
    cls = {"TLS22": CESNET_TLS22, "QUIC22": CESNET_QUIC22,
           "TLS_YEAR22": CESNET_TLS_Year22, "QUICEXT_25": CESNET_QUICEXT_25}[args.dataset]

    Path(args.data_root).mkdir(parents=True, exist_ok=True)
    Path("profiles").mkdir(exist_ok=True)

    print(f"== Initializing {args.dataset} size={args.size} (downloads on first use) ==")
    try:
        ds = cls(data_root=args.data_root, size=args.size)
    except Exception as e:
        print(f"Init failed: {e}\nIf the size is invalid, retry with --size ORIG (or S).")
        sys.exit(1)

    profile = {
        "dataset": getattr(ds, "name", args.dataset),
        "size_variant": args.size,
        "bucket_url": getattr(ds, "bucket_url", None),
        "time_periods": {},
        "weekly_periods": [],
        "classes": None,
        "features": None,
        "week_flow_counts": {},
        "notes": [],
    }

    # --- time periods (no data loading needed) ---
    periods = getattr(ds, "time_periods", {}) or {}
    profile["time_periods"] = {k: {"n_days": len(v), "first": v[0], "last": v[-1]}
                               for k, v in periods.items()}
    weekly = sorted([k for k in periods if k.startswith("W-")],
                    key=lambda s: int(s.split("-")[-1]))
    profile["weekly_periods"] = weekly
    print(f"Periods: {len(periods)} total, {len(weekly)} weekly")
    short = [k for k in weekly if len(periods[k]) < 7]
    if short:
        profile["notes"].append(f"Short weeks (outages/boundaries): {short}")
        print(f"  short weeks: {short}")

    # --- load one small split to profile classes/features/counts ---
    if args.sample_weeks > 0 and weekly:
        try:
            from cesnet_datazoo.config import DatasetConfig
            sample = weekly[: args.sample_weeks]
            for wk in sample:
                cfg = DatasetConfig(
                    dataset=ds,
                    need_train_set=True, need_val_set=False, need_test_set=False,
                    train_period_name=wk,
                )
                ds.set_dataset_config_and_initialize(cfg)
                df = ds.get_train_df(flatten_ppi=False)
                profile["week_flow_counts"][wk] = int(len(df))
                if profile["features"] is None:
                    profile["features"] = list(map(str, df.columns))
                if profile["classes"] is None and "APP" in df.columns:
                    profile["classes"] = {"n_apps": int(df["APP"].nunique())}
                    if "CATEGORY" in df.columns:
                        profile["classes"]["n_categories"] = int(df["CATEGORY"].nunique())
                    vc = df["APP"].value_counts()
                    profile["classes"]["imbalance_top1_share"] = round(float(vc.iloc[0]) / len(df), 4)
                    profile["classes"]["min_class_count"] = int(vc.iloc[-1])
                print(f"  {wk}: {len(df):,} flows")
                del df
        except Exception as e:
            profile["notes"].append(f"Per-week profiling failed: {e}")
            print("Per-week profiling failed (periods profile still saved):")
            traceback.print_exc()

    out = Path("profiles") / f"{args.dataset}_{args.size}.json"
    out.write_text(json.dumps(profile, indent=2))

    txt = Path("profiles") / f"{args.dataset}_{args.size}.txt"
    with open(txt, "w") as f:
        f.write(f"Dataset: {profile['dataset']}  (size={args.size})\n")
        f.write(f"Weekly periods: {len(weekly)}\n")
        if profile["classes"]:
            f.write(f"Classes: {profile['classes']}\n")
        if profile["features"]:
            f.write(f"Features ({len(profile['features'])}): {profile['features']}\n")
        f.write("Week flow counts:\n")
        for k, v in profile["week_flow_counts"].items():
            f.write(f"  {k}: {v:,}\n")
        for n in profile["notes"]:
            f.write(f"NOTE: {n}\n")
    print(f"\nWrote {out} and {txt}")

if __name__ == "__main__":
    main()
