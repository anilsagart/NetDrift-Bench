# Axis E result files

Axis E is **exploratory**. The two representations were sampled independently and
individual flows were not matched; the paper's Axis E limits say why.

| File | What it is |
|---|---|
| `scorecard_*.json` | The run the paper reports. Six model families, full samples (600,000 rows per representation). Kendall tau = 0.40. |
| `dedup_*.json` | Deduplication reports for the same run. `dedup_cross_E1toE2.json` records that the ten-feature shared subspace collapses 518,307 of 600,000 NetFlow rows into exact duplicates. |
| `summary.txt`, `summary_ftt.txt` | Text summaries of the reported run. |
| `smoke_summary_cloud.txt` | **Not the reported run.** A reduced-sample smoke test used while developing the runner. It gives Kendall tau = 0.800 and a different E1 ordering (Random Forest third rather than first). It is kept for provenance; do not quote it as a result. The paper notes it when discussing rank stability. |

Base rates: `base_rate_provenance` in the scorecards reads "E1 corrected labels;
E2 as shipped; no rebalancing". The per-class shares themselves were not written
to these files. The E2 benign share (88.0%) is in `data/profiles/local_nfv2.json`;
the E1 share is not recorded anywhere, which is why the paper gives an
always-benign floor for the E1->E2 direction only.
