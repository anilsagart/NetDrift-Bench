"""H-rules enforcement: H1 dedup across split boundaries, identifier guards, reports."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Identifier / shortcut columns never allowed as features (protocol §5, Axis X yaml)
IDENTIFIER_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
                      "Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp"]


@dataclass
class DedupReport:
    n_before: int
    n_exact_dups_within: int
    n_cross_boundary_dups: int
    n_after: int
    boundary: str
    protocol_version: str = "0.2"

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def drop_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
    return df.drop(columns=cols)


def _row_hashes(df: pd.DataFrame, feature_cols) -> pd.Series:
    return pd.util.hash_pandas_object(df[feature_cols], index=False)


def dedup_within(df: pd.DataFrame, feature_cols) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate feature rows within one set (keep first)."""
    h = _row_hashes(df, feature_cols)
    keep = ~h.duplicated(keep="first")
    return df[keep], int((~keep).sum())


def dedup_across(train: pd.DataFrame, test: pd.DataFrame, feature_cols) -> tuple[pd.DataFrame, DedupReport]:
    """H1: remove test rows whose exact feature vector appears in train.

    Returns (clean_test, report). Near-duplicate pass (numeric tolerance) is a
    documented v0.2 extension — run `near_dup_rate` to estimate before enabling.
    """
    n0 = len(test)
    test, n_within = dedup_within(test, feature_cols)
    train_h = set(_row_hashes(train, feature_cols))
    test_h = _row_hashes(test, feature_cols)
    mask = ~test_h.isin(train_h)
    clean = test[mask]
    rep = DedupReport(n_before=n0, n_exact_dups_within=n_within,
                      n_cross_boundary_dups=int((~mask).sum()),
                      n_after=len(clean), boundary="train/test")
    return clean, rep


def near_dup_rate(df: pd.DataFrame, feature_cols, decimals: int = 2, sample: int = 200_000) -> float:
    """Estimate near-duplicate rate by rounding numeric features before hashing."""
    s = df if len(df) <= sample else df.sample(sample, random_state=0)
    num = s[feature_cols].select_dtypes(include=[np.number]).round(decimals)
    h = pd.util.hash_pandas_object(num, index=False)
    return float(1.0 - h.nunique() / len(s))
