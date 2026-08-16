"""Read data/interim/manifest.csv with the correct dtypes.

The manifest itself is built by scripts/build_manifest.py; this module is the only
place downstream code should load it from.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import config_path

# bui is a zero-padded code, not a number: read it as a string or "00000" becomes 0.
MANIFEST_DTYPES = {
    "path_h": "string",
    "path_l": "string",
    "bui": "string",
    "recording_id": "string",
    "segment_idx": "int64",
    "y_presence": "int64",
    "y_model": "string",
    "y_mode": "Int64",   # nullable: empty for background
}


def load_manifest(path: Path | None = None) -> pd.DataFrame:
    """Load the segment manifest. One row per segment."""
    path = Path(path) if path is not None else config_path("paths", "manifest")
    if not path.exists():
        raise FileNotFoundError(
            f"manifest not found at {path} - run: python scripts/build_manifest.py"
        )
    return pd.read_csv(path, dtype=MANIFEST_DTYPES)
