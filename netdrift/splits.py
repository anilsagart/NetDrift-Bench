"""Load and validate NetDrift-Bench declarative split definitions (YAML)."""
from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class SplitDef:
    axis: str
    raw: dict = field(default_factory=dict)

    @property
    def dataset(self):
        return self.raw.get("dataset") or self.raw.get("datasets")

    def windows(self, name: str):
        return self.raw.get("splits", {}).get(name, [])


def load_split(path: str | Path) -> SplitDef:
    raw = yaml.safe_load(Path(path).read_text())
    if "axis" not in raw:
        raise ValueError(f"{path}: missing 'axis' field")
    sd = SplitDef(axis=str(raw["axis"]), raw=raw)
    _validate(sd, path)
    return sd


def _validate(sd: SplitDef, path):
    if sd.axis == "T":
        splits = sd.raw.get("splits", {})
        for req in ("train", "test_near", "test_far"):
            if not splits.get(req):
                raise ValueError(f"{path}: Axis T requires non-empty '{req}'")
        # H3: no window may appear in more than one split
        seen = {}
        for name, wins in splits.items():
            for w in wins:
                if w in seen:
                    raise ValueError(f"{path}: window {w} in both '{seen[w]}' and '{name}' (snooping)")
                seen[w] = name
    elif sd.axis == "X":
        if not sd.raw.get("directions"):
            raise ValueError(f"{path}: Axis X requires 'directions'")
    elif sd.axis == "E":
        if not (sd.raw.get("pairs") or sd.raw.get("representations")):
            raise ValueError(f"{path}: Axis E requires 'pairs' or 'representations'")
    else:
        raise ValueError(f"{path}: unknown axis {sd.axis!r}")


def load_all(splits_dir: str | Path) -> dict[str, SplitDef]:
    out = {}
    for p in sorted(Path(splits_dir).glob("*.yaml")):
        out[p.stem] = load_split(p)
    return out
