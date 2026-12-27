# NetDrift-Bench

`https://github.com/anilsagart/NetDrift-Bench` · protocol v0.2 · MIT

**A unified benchmark for temporal, cross-network, and cross-exporter generalization
in machine-learning-based network traffic analysis.**

Most ML models for network intrusion detection and encrypted-traffic classification are
evaluated with a random split of a single dataset. NetDrift-Bench scores a model on the
three distribution shifts a deployed model actually meets — **time (T)**, **network (X)**,
and **feature pipeline (E)** — in one scorecard, under hygiene rules and statistics that
are enforced by code rather than by convention.

| Axis | What is held constant | What changes | Measured on |
|---|---|---|---|
| **T** temporal | one network, one exporter | test window moves 2 → 8 months past training | CESNET-TLS-Year22 |
| **X** cross-network | same period, identical feature schema | train on network A, test on network B | NF-V2 suite |
| **E** cross-exporter | same traffic, same instant | two flow exporters over the same packets | CSE-CIC-IDS2018 |

Axis E has no precedent in a published benchmark.

## Headline findings (full-run results in `results/`)

- Cross-network macro-F1 falls from 0.96 to 0.44 (Δ_X up to **+0.52**); the best
  within-network model becomes the worst across networks.
- 172-class TLS classification loses **18 macro-F1 points** between a NEAR and a FAR
  window inside one exporter regime — pure temporal drift.
- Model ranking is unstable across flow exporters: **Kendall τ = 0.40**; the top model on
  CICFlowMeter features ranks fourth on NetFlow-v2 features for the same traffic.
- Duplicate contamination reaches **82%** of sampled flows in a widely used corpus — but
  removing it moves scores by only 1–3 points, while distribution shift moves them by 30–55.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python ≥ 3.10
pip install -r requirements.txt
```

`torch` is needed only for the transformer baseline; everything else runs on
scikit-learn. `cesnet-datazoo` is needed only for Axis T.

## Repository layout

```
netdrift/                  library — the protocol implementation
  splits.py                loads and validates declarative split definitions
  hygiene.py               H1 dedup, identifier guards, dedup reports
  evaluate.py              metrics, seeds, bootstrap CIs, Wilcoxon–Holm, scorecards
  data.py                  memory-safe loaders with disclosed sampling caps
  transformers.py          FT-Transformer baseline (modality-matched)
splits/*.yaml              THE PROTOCOL — versioned, declarative split definitions
run_axis_T_cesnet.py       Axis T experiment (CESNET-TLS-Year22)
run_axis_X_nfv2.py         Axis X experiment (NF-V2 pair)
run_axis_E_exporter_pair.py  Axis E experiment (two exporters, one corpus)
run_axis_E_natural.py      Axis E week-10 natural experiment (CESNET, drift-matched control)
run_transformer_baselines.py transformer baseline for Axes X and E
run_verdict.py             hygiene-versus-shift audit
results/                   scorecards, dedup reports, significance tables
LEADERBOARD.md             every model scored under the protocol, by axis
make_leaderboard.py        regenerates LEADERBOARD.md from results/
docs/                      supplementary material for the paper (PDF)
figures/                   figure- and document-generation scripts
```

Dataset manifests and measured profiles are in `data/`. The manuscript is not
redistributed here; cite the published paper instead.

The split YAML files are normative: the prose in the paper describes them, but the files
define the protocol. `netdrift/splits.py` rejects any configuration in which a window
appears in two partitions, and the loaders expose no shuffled-split path for time-stamped
corpora.

## Reproducing the results

Datasets are not redistributed here, and they are not inside this repository at all:
the raw corpora are ~46 GB and live at `~/research-data/netdrift/`. See
`data/README_DATASETS.md` for acquisition; all are public.

`netdrift/paths.py` resolves that location. It honours `$NETDRIFT_DATA` and otherwise
defaults to `~/research-data/netdrift`, so on a machine where the data sits elsewhere:

```bash
export NETDRIFT_DATA=/path/to/netdrift-data
```

Every `--*-root` flag still overrides it explicitly.

```bash
# Axis X — cross-network (NF-V2 pair)
python run_axis_X_nfv2.py --max-rows 500000      # --nfv2-root to override

# Axis T — temporal (CESNET-TLS-Year22, size S)
python run_axis_T_cesnet.py --smoke        # 2-minute pipeline check
python run_axis_T_cesnet.py                # full run, 1–3 h

# Axis E — cross-exporter
python run_axis_E_exporter_pair.py

# Axis E, week-10 natural experiment (~25 min, CESNET size S)
python run_axis_E_natural.py --smoke      # pipeline check
python run_axis_E_natural.py              # full run

# Transformer baseline
python run_transformer_baselines.py --axis X
python run_transformer_baselines.py --axis E

# Hygiene-versus-shift verdict
python run_verdict.py
```

Every run writes a scorecard JSON, a deduplication report, and a significance table into
`results/<axis>/`, so each number in the paper is recomputable from its own artifact.

## The scorecard

A submitted model receives exactly one row:

```
{F1_iid, Δ_T, Δ_X, Δ_E, τ_E, TPR@op, base-rate provenance, train/infer cost}
```

Reporting fewer than all three axes voids the scorecard. The per-axis profile *is* the
result: the protocol forbids collapsing it into a single scalar, because the axes fail
differently — Axis T degrades without reranking, Axes X and E rerank.

## Hygiene rules

| Rule | Requirement |
|---|---|
| H1 | Exact and near-duplicate removal across split boundaries; dedup report is mandatory |
| H2 | CIC-family corpora enter only in Engelen-corrected form |
| H3 | No temporal snooping: transforms, feature selection, and tuning use train+val only |
| H4 | Base rates preserved and disclosed with provenance (natural / sampled / unknown) |
| H5 | Versioned label-harmonization tables; class drops are symmetric and reported |
| H6 | Compute disclosure: wall-clock and hardware are scorecard fields |

Statistics: five seeds, bootstrap 95% confidence intervals, paired Wilcoxon signed-rank
with Holm correction. Accuracy on imbalanced tasks, single-seed results, and cross-axis
averaging are prohibited.

## Submitting a model

See `CONTRIBUTING.md`. In short: run the protocol unmodified, and open a pull request
containing your scorecard JSON and dedup reports. Every submission is checked against the
protocol version it declares.

## Citation

See `CITATION.cff`. The manuscript is under review; this README will carry the DOI once
it is published. The paper's supplementary material is in `docs/`.

## License

MIT — see `LICENSE`. Datasets remain under their original licenses and are not
redistributed here.
