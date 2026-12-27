"""NetDrift-Bench — drift-aware unified benchmark for ML-based NIDS and encrypted-traffic classification.

Protocol v0.2. Modules:
  splits   — load & enforce declarative YAML split definitions
  hygiene  — H1 dedup, identifier guards, dedup reports
  evaluate — metrics, multi-seed runs, bootstrap CIs, Wilcoxon+Holm, scorecards
  data     — dataset loaders (NF-V2 CSVs; CESNET via cesnet-datazoo)
"""
__version__ = "0.1.0"
PROTOCOL_VERSION = "0.2"
