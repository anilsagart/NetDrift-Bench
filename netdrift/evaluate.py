"""Metrics, multi-seed evaluation, bootstrap CIs, Wilcoxon+Holm, scorecards (protocol §6)."""
from dataclasses import dataclass, field, asdict
import json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon

SEEDS = [0, 1, 2, 3, 4]  # protocol §6: 5 seeds


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


def fpr_at_threshold(y_true, y_score, target_fpr: float = 0.001):
    """Threshold chosen on scores to hit target FPR on benign class; returns (tpr, thr)."""
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    benign_scores = np.sort(y_score[y_true == 0])
    if len(benign_scores) == 0:
        return float("nan"), float("nan")
    k = max(0, int(np.ceil(len(benign_scores) * (1 - target_fpr))) - 1)
    thr = benign_scores[k]
    pred = (y_score > thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    return float(tpr), float(thr)


def bootstrap_ci(y_true, y_pred, metric=macro_f1, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    n = len(y_true)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = metric(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def wilcoxon_holm(per_seed_scores: dict[str, list[float]], alpha: float = 0.05):
    """Pairwise Wilcoxon signed-rank over seed-paired scores with Holm correction.

    per_seed_scores: {model_name: [score_seed0, ...]}. Returns list of comparison dicts.
    """
    names = list(per_seed_scores)
    comps = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = per_seed_scores[names[i]], per_seed_scores[names[j]]
            try:
                stat, p = wilcoxon(a, b)
            except ValueError:  # identical scores
                stat, p = 0.0, 1.0
            comps.append({"a": names[i], "b": names[j], "statistic": float(stat), "p_raw": float(p),
                          "mean_diff": float(np.mean(a) - np.mean(b))})
    comps.sort(key=lambda c: c["p_raw"])
    m = len(comps)
    for rank, c in enumerate(comps):
        c["p_holm"] = float(min(1.0, c["p_raw"] * (m - rank)))
        c["significant"] = c["p_holm"] < alpha
    return comps


@dataclass
class Scorecard:
    """One row per model: the protocol's headline object (§6)."""
    model: str
    task: str
    protocol_version: str = "0.2"
    f1_iid: float = float("nan")
    f1_iid_ci: tuple = (float("nan"), float("nan"))
    delta_T: float = float("nan")
    delta_X: float = float("nan")
    delta_E: float = float("nan")
    tau_E: float = float("nan")
    tpr_at_op: float = float("nan")
    op_fpr: float = 0.001
    base_rate_provenance: str = "unknown"
    train_seconds: float = float("nan")
    infer_seconds: float = float("nan")
    hardware: str = ""
    extras: dict = field(default_factory=dict)

    def save(self, out_dir):
        p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
        f = p / f"scorecard_{self.model}_{self.task}.json"
        f.write_text(json.dumps(asdict(self), indent=2, default=str))
        return f


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
