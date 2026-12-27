"""Dataset loaders. NF-V2 CSVs here; CESNET corpora load via cesnet-datazoo directly."""
from pathlib import Path
import numpy as np
import pandas as pd

NFV2_LABEL = "Label"        # binary 0/1
NFV2_ATTACK = "Attack"      # multiclass family


def find_nfv2_csv(root: str | Path, name: str) -> Path:
    hits = list(Path(root).rglob(f"{name}.csv"))
    if not hits:
        raise FileNotFoundError(f"{name}.csv not found under {root}")
    return hits[0]


def load_nfv2(path: str | Path, max_rows: int | None = None, seed: int = 0,
              chunksize: int = 500_000) -> pd.DataFrame:
    """Load an NF-V2 CSV with memory-safe chunking and optional stratified row cap.

    Row cap keeps class proportions (per binary Label) via per-chunk reservoir-ish
    sampling: each chunk is sampled at rate max_rows/total_estimate, then trimmed.
    """
    path = Path(path)
    if max_rows is None:
        return _downcast(pd.read_csv(path, low_memory=False))
    # Two-pass sampler: read in chunks, keep a fraction of each, then trim to an
    # exact stratified cap. Sampling rate is derived from the first chunk's memory
    # footprint, so the loader never materializes the whole file.
    parts = []
    reader = pd.read_csv(path, chunksize=chunksize, low_memory=False)
    first = next(reader)
    bytes_per_row = first.memory_usage(deep=False).sum() / max(len(first), 1)
    est_total = max(int(path.stat().st_size / bytes_per_row * 0.5), len(first))
    rate = min(1.0, (max_rows * 1.3) / est_total)
    for chunk in [first, *reader]:
        parts.append(chunk.sample(frac=rate, random_state=seed) if rate < 1 else chunk)
    df = pd.concat(parts, ignore_index=True)
    if len(df) > max_rows:                      # stratified trim to the exact cap
        n_total = len(df)
        keep = []
        for _, g in df.groupby(NFV2_LABEL):
            k = min(len(g), max(1, int(round(len(g) / n_total * max_rows))))
            keep.append(g.sample(k, random_state=seed).index)
        df = df.loc[np.concatenate([i.to_numpy() for i in keep])].reset_index(drop=True)
    return _downcast(df)


FEATURE_CLIP = 1e15  # NF-V2 throughput/bytes fields can exceed float32 range; clip + disclose


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    # ints only — float32 downcast overflows on NF-V2 extreme values (measured on real data)
    for c in df.select_dtypes(include=["int64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def clean_features(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Replace inf/NaN and clip extremes; float64 throughout. Disclosed in scorecards."""
    import numpy as np
    block = df[feats].astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df[feats] = block.clip(-FEATURE_CLIP, FEATURE_CLIP)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric feature columns: everything except labels and identifiers."""
    from .hygiene import IDENTIFIER_COLUMNS
    drop = set(IDENTIFIER_COLUMNS) | {NFV2_LABEL, NFV2_ATTACK}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
