"""Where the raw corpora live.

The datasets are 46 GB and are deliberately NOT inside the git repository.
They sit outside it, and the location is resolved in this order:

1. the ``NETDRIFT_DATA`` environment variable, if set;
2. ``~/research-data/netdrift`` (the default used for the published runs).

Every ``run_axis_*.py`` script still accepts an explicit ``--*-root`` flag,
which overrides both. See ``../data/README_DATASETS.md`` for acquisition.
"""
import os
from pathlib import Path

DEFAULT_DATA_ROOT = Path.home() / "research-data" / "netdrift"


def data_root() -> Path:
    return Path(os.environ.get("NETDRIFT_DATA", DEFAULT_DATA_ROOT)).expanduser()


def data_path(*parts: str) -> str:
    return str(data_root().joinpath(*parts))
