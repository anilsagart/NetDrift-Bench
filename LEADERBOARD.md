# NetDrift-Bench leaderboard

Every model that has been scored under the protocol, by axis. Lower is better in all
four tables: the figure is how much macro-F1 a model **loses** when the distribution
shifts, so a model that holds up under shift sits at the top.

Within-distribution F1 is shown beside it, because the whole point of the benchmark is
that the two do not track each other. A model can lead on the first column and sit last
on the second.

Scores are comparable **within** a protocol version and are not compared across versions.

To add your model, see [CONTRIBUTING.md](CONTRIBUTING.md). Submissions are pull requests
carrying the scorecards one protocol run produces; this file is then regenerated with
`python make_leaderboard.py`, so no number here is typed in by hand.

### Axis T -- temporal

CESNET-TLS-Year22, 179-class TLS service. Train on weeks 11-18 of 2022, test on NEAR (weeks 21-28) and FAR (weeks 45-51).

| # | Model | Within-distribution F1 | Δ_T (lower is better) | Protocol | Scorecard |
|---|---|---|---|---|---|
| 1 | Logistic regression | -- | **+0.1006** | 0.2 | [`results/axis_T/scorecard_logreg_tls_service_multiclass_cesnet.json`](results/axis_T/scorecard_logreg_tls_service_multiclass_cesnet.json) |
| 2 | k-nearest neighbours | -- | **+0.1516** | 0.2 | [`results/axis_T/scorecard_knn_tls_service_multiclass_cesnet.json`](results/axis_T/scorecard_knn_tls_service_multiclass_cesnet.json) |
| 3 | Random Forest | -- | **+0.1820** | 0.2 | [`results/axis_T/scorecard_rf_tls_service_multiclass_cesnet.json`](results/axis_T/scorecard_rf_tls_service_multiclass_cesnet.json) |

### Axis X -- cross-network

NF-UNSW-NB15-v2 and NF-CSE-CIC-IDS2018-v2, binary NIDS. Byte-identical 45-column schema, so no feature harmonisation is involved.

| # | Model | Within-distribution F1 | Δ_X (lower is better) | Protocol | Scorecard |
|---|---|---|---|---|---|
| 1 | Logistic regression | 0.9505 | **+0.3991** | 0.2 | [`results/axis_X/scorecard_logreg_nids_binary_nfv2.json`](results/axis_X/scorecard_logreg_nids_binary_nfv2.json) |
| 2 | k-nearest neighbours | 0.9629 | **+0.4198** | 0.2 | [`results/axis_X/scorecard_knn_nids_binary_nfv2.json`](results/axis_X/scorecard_knn_nids_binary_nfv2.json) |
| 3 | FT-Transformer | 0.9640 | **+0.4659** | 0.2 | [`results/axis_X/scorecard_ftt_nids_binary_nfv2.json`](results/axis_X/scorecard_ftt_nids_binary_nfv2.json) |
| 4 | Random Forest | 0.9623 | **+0.5233** | 0.2 | [`results/axis_X/scorecard_rf_nids_binary_nfv2.json`](results/axis_X/scorecard_rf_nids_binary_nfv2.json) |

### Axis E -- week-10 natural experiment

CESNET-TLS-Year22 across the week-10 exporter change, against a drift-matched control over the same gap inside one regime. This is the controlled measurement; the figure is the difference of the two drops, so ordinary temporal drift is subtracted out.

| # | Model | Within-distribution F1 | Δ_E (lower is better) | Protocol | Scorecard |
|---|---|---|---|---|---|
| 1 | Logistic regression | -- | **+0.2673** | 0.2 | [`results/axis_E_natural/scorecard_logreg_tls_service_multiclass_cesnet_week10.json`](results/axis_E_natural/scorecard_logreg_tls_service_multiclass_cesnet_week10.json) |
| 2 | k-nearest neighbours | -- | **+0.3191** | 0.2 | [`results/axis_E_natural/scorecard_knn_tls_service_multiclass_cesnet_week10.json`](results/axis_E_natural/scorecard_knn_tls_service_multiclass_cesnet_week10.json) |
| 3 | Random Forest | -- | **+0.4056** | 0.2 | [`results/axis_E_natural/scorecard_rf_tls_service_multiclass_cesnet_week10.json`](results/axis_E_natural/scorecard_rf_tls_service_multiclass_cesnet_week10.json) |

### Axis E -- cross-exporter (exploratory)

CSE-CIC-IDS2018 through CICFlowMeter and NetFlow-v2, ten shared features. **Exploratory, and the order below is not a ranking.** The two samples are unmatched, so this bounds the combined effect of exporter, sampling, labels and feature mapping rather than measuring the exporter. In the CICFlowMeter to NetFlow-v2 direction every model scores below the always-benign floor, so these figures record models that have failed, not models that differ.

| # | Model | Within-distribution F1 | Δ_E (lower is better) | Protocol | Scorecard |
|---|---|---|---|---|---|
| 1 | Logistic regression | 0.7601 | **+0.3051** | 0.2 | [`results/axis_E/scorecard_logreg_nids_binary_exporter_pair.json`](results/axis_E/scorecard_logreg_nids_binary_exporter_pair.json) |
| 2 | HistGradientBoosting | 0.9963 | **+0.4997** | 0.2 | [`results/axis_E/scorecard_hgb_nids_binary_exporter_pair.json`](results/axis_E/scorecard_hgb_nids_binary_exporter_pair.json) |
| 3 | FT-Transformer | 0.9918 | **+0.5162** | 0.2 | [`results/axis_E/scorecard_ftt_nids_binary_exporter_pair.json`](results/axis_E/scorecard_ftt_nids_binary_exporter_pair.json) |
| 4 | k-nearest neighbours | 0.9943 | **+0.5396** | 0.2 | [`results/axis_E/scorecard_knn_nids_binary_exporter_pair.json`](results/axis_E/scorecard_knn_nids_binary_exporter_pair.json) |
| 5 | Random Forest | 0.9969 | **+0.5455** | 0.2 | [`results/axis_E/scorecard_rf_nids_binary_exporter_pair.json`](results/axis_E/scorecard_rf_nids_binary_exporter_pair.json) |
| 6 | Multilayer perceptron | 0.9936 | **+0.5528** | 0.2 | [`results/axis_E/scorecard_mlp_nids_binary_exporter_pair.json`](results/axis_E/scorecard_mlp_nids_binary_exporter_pair.json) |

## Reading these numbers

The four tables are **not** comparable with one another. Axes T and the week-10
experiment score 179-class TLS service classification on backbone traffic; axes X and E
score binary intrusion detection on testbed captures. A Delta of 0.40 means something
different in each.

Nor is a small Delta on its own a good result. A model that predicts a single class
scores the same under shift as it does in distribution, so its Delta is near zero while
it detects nothing. Read Delta together with the within-distribution column, and with
the trivial-classifier floors the paper states for each axis.

Generated by `make_leaderboard.py` from 16 scorecards.
