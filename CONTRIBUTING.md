# Submitting a model to the NetDrift-Bench leaderboard

A submission is a pull request containing the artifacts one protocol run produces.
Nothing else is required, and nothing less is accepted.

## 1. Run the protocol unmodified

Add your model to the `make_models` / `make_model` factory of the relevant runner and
execute it. Do not change the split definitions, the hygiene modules, or the seed count:
those are the protocol. If your model needs a different data representation, open an
issue first — representation changes affect comparability and are handled case by case.

```bash
python run_axis_T_cesnet.py
python run_axis_X_nfv2.py --nfv2-root <path>
python run_axis_E_exporter_pair.py
```

## 2. Include every artifact

Your PR must contain, per axis:

- `scorecard_<model>_<task>.json` — the scorecard, including the `protocol_version` field
- `dedup_*.json` — the deduplication reports the run emitted
- `significance.json` — the pairwise comparison table

A submission reporting fewer than all three axes is incomplete: the per-axis profile is
the result, and a single-axis number is exactly what this benchmark exists to replace.

## 3. Disclose

The scorecard fields for sampling caps, base-rate provenance, hardware, and wall-clock
are not optional. A capped or subsampled run is acceptable and common; an undisclosed
one is not.

## 4. Protocol versions

Scorecards are comparable within a protocol version and are not compared across
versions. Tag which version you ran; [LEADERBOARD.md](LEADERBOARD.md) groups by it.

The leaderboard is generated, never edited by hand: a maintainer runs
`python make_leaderboard.py` after merging, and every figure in it is read back out of a
scorecard in `results/`. Do not edit `LEADERBOARD.md` in your pull request; add your
scorecards and it will pick them up.

## Reporting a problem with the protocol

Issues that argue a rule is wrong are welcome and are the point of releasing this. Please
include the artifact that demonstrates the problem — a dedup report, a split file, or a
scorecard — rather than a description alone.
