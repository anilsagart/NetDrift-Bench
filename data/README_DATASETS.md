> **Where the data lives (updated 2026-12-08).** The raw corpora are ~46 GB and are
> deliberately kept OUTSIDE this git repository, at `~/research-data/netdrift/`.
> Code resolves that location through `code/netdrift/paths.py`, which honours the
> `NETDRIFT_DATA` environment variable and otherwise defaults to `~/research-data/netdrift`.
> Paths written as `datasets/<x>` below mean `~/research-data/netdrift/<x>`.
> This folder keeps only the manifests, the profiling scripts and the measured profiles.

# NetDrift-Bench — Dataset Acquisition & Profiling
**Step 1 of the build phase.** Run everything here on your Mac (or a lab machine with disk space). Estimated disk: 5–40 GB depending on choices below.

## Quick start (CESNET, fully automated)

```bash
cd "$NETDRIFT_DATA"
bash setup_and_profile.sh
```

This creates a Python virtualenv, installs `cesnet-datazoo`, downloads a small CESNET dataset variant, and writes profile reports into `profiles/`. First run downloads data — allow time and disk.

Defaults are deliberately small: `CESNET-TLS22`, size `XS` (a sampled variant) to validate the pipeline end-to-end. When that works, profile the real T-axis corpus:

```bash
source .venv/bin/activate
python profile_cesnet.py --dataset TLS_YEAR22 --size ORIG          # the full year — large download
python profile_cesnet.py --dataset QUIC22 --size S                 # cross-protocol pair
```

The profiler writes, per dataset: available time periods (weeks/months), class counts, per-week flow counts for a sample of weeks, feature list, and a JSON profile — everything Section 6 and Appendix B of the paper need.

## Manual downloads (forms / no API — do these in your browser)

1. **NF-V2 suite** (Axis E + Axis X, NIDS): NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2, NF-UQ-NIDS
   → https://staff.itee.uq.edu.au/marius/NIDS_datasets/ (University of Queensland; free, may ask for a short form).
   Save into `datasets/nfv2/`.
2. **Corrected CIC labels**:
   - Engelen/DistriNet corrected CIC-IDS2017 → https://intrusion-detection.distrinet-research.be/WTMC2021/ (dataset + tooling downloads)
   - LycoS-IDS2017 → search "LycoS-IDS2017 download" (Unicas mirror) — grab LycoS-Unicas-IDS2018 too if available.
   Save into `datasets/cic_corrected/`.
3. **MAWIFlow** (long-horizon T axis): reproducible pipeline at https://github.com/TheLurps/MAWIFlow (DVC-based; heavy — clone and `dvc repro`, or use their released Parquet artifacts if published). Defer until the CESNET + NF-V2 axes work; MAWIFlow is drift-deltas-only in the protocol.
4. **CIC-DIAD2024** (auxiliary shift source): from the Canadian Institute for Cybersecurity datasets page — defer, low priority.

After manual downloads, run `python profile_local.py --dir nfv2` / `--dir cic_corrected` to profile whatever landed there (column schemas, class balance, timestamps present or not — the timestamp check decides which datasets can join Axis T).

## What "profiled" must answer per dataset (fills the paper's Appendix B)

- Time span + granularity of timestamps (→ eligible for Axis T?)
- Label schema + provenance (original/corrected/heuristic) (→ H2, H4 provenance field)
- Feature set + exporter (→ Axis E pairing)
- Class counts & imbalance (→ H4 disclosure)
- Flow counts per period (→ split sizing)
- Exact/near-duplicate rate estimate (→ H1 dedup report; profile_local.py samples 100k flows and reports exact-dup rate as a first pass)

## Order of operations

1. `setup_and_profile.sh` (validates pipeline, small download) -- automated
2. NF-V2 manual download → `profile_local.py --dir nfv2`
3. CIC corrected → `profile_local.py --dir cic_corrected`
4. TLS_YEAR22 ORIG download (big; overnight) → re-run profiler
5. Send me the `profiles/*.json` outputs — I'll turn them into Appendix B tables and finalize split sizes in the YAML definitions.
