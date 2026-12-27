#!/usr/bin/env python3
"""
NetDrift-Bench — local dataset profiler for manually downloaded corpora
(NF-V2 suite, corrected CIC, MAWIFlow parquet, CIC-DIAD2024).

Profiles every .csv / .csv.gz / .parquet under --dir:
schema, row count, label column detection + class balance,
timestamp-column detection (decides Axis T eligibility),
and a first-pass exact-duplicate rate on a 100k-row sample (H1 pre-check).

Usage:
  python profile_local.py --dir nfv2
  python profile_local.py --dir cic_corrected
"""
import argparse, json, hashlib
from pathlib import Path
import pandas as pd

LABEL_CANDIDATES = ["Label", "label", "LABEL", "Attack", "attack", "class", "Class", "APP", "type"]
TIME_CANDIDATES = ["Timestamp", "timestamp", "TIME_FIRST", "ts", "Stime", "FLOW_START_MILLISECONDS",
                   "flow_start", "StartTime", "Date first seen"]

def profile_file(path: Path, sample_rows: int) -> dict:
    p = {"file": str(path), "format": path.suffix}
    try:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, nrows=sample_rows, low_memory=False,
                             compression="infer", on_bad_lines="skip")
        p["rows_sampled"] = int(len(df))
        p["columns"] = list(map(str, df.columns))
        label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
        p["label_column"] = label_col
        if label_col:
            vc = df[label_col].astype(str).value_counts()
            p["classes"] = {str(k): int(v) for k, v in vc.head(30).items()}
            p["n_classes"] = int(vc.size)
            p["top1_share"] = round(float(vc.iloc[0]) / len(df), 4)
        time_col = next((c for c in TIME_CANDIDATES if c in df.columns), None)
        p["timestamp_column"] = time_col
        p["axis_T_eligible"] = bool(time_col)
        # first-pass exact-duplicate rate (feature columns only)
        feat = df.drop(columns=[c for c in [label_col, time_col] if c], errors="ignore")
        n = len(feat)
        if n > 1000:
            hashes = pd.util.hash_pandas_object(feat, index=False)
            p["exact_dup_rate_sample"] = round(1.0 - hashes.nunique() / n, 4)
        p["ok"] = True
    except Exception as e:
        p["ok"] = False
        p["error"] = str(e)
    return p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Folder (relative to this script) to profile")
    ap.add_argument("--sample-rows", type=int, default=100_000)
    args = ap.parse_args()

    base = Path(__file__).parent / args.dir
    files = [f for f in base.rglob("*") if f.suffix in (".csv", ".gz", ".parquet")]
    if not files:
        print(f"No csv/parquet files under {base} — download data there first (see README_DATASETS.md).")
        return
    Path(Path(__file__).parent / "profiles").mkdir(exist_ok=True)
    results = [profile_file(f, args.sample_rows) for f in sorted(files)]
    out = Path(__file__).parent / "profiles" / f"local_{args.dir}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nProfiled {len(results)} files -> {out}")
    for r in results:
        status = "OK " if r.get("ok") else "ERR"
        extra = (f"label={r.get('label_column')} classes={r.get('n_classes','?')} "
                 f"T-eligible={r.get('axis_T_eligible')} dup~{r.get('exact_dup_rate_sample','?')}"
                 if r.get("ok") else r.get("error", ""))
        print(f"  [{status}] {Path(r['file']).name}: {extra}")

if __name__ == "__main__":
    main()
