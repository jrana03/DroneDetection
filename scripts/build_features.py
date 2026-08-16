"""Build both feature tracks in one pass over the data, caching to data/processed/.

    data/processed/features_tabular.parquet   (n_segments, ~290)  track A, the baseline
    data/processed/spectrograms.npy           (n_segments, F, T, 1) track B, the CNN
    data/processed/spectrograms_index.parquet row -> recording_id, segment_idx, labels, fold

ONE pass, both tracks. Each segment is framed and transformed exactly once
(src.framing.segment_stft) and both feature builders read that same FramedSegment. Running
the tracks separately would double the ~25 minutes of CSV parsing for no benefit.

Segments are processed grouped by recording so the file cache in src.io is hit: the two
CSVs of a recording are parsed once and serve all 100 of its segments.

Usage:
    python scripts/build_features.py                  # everything
    python scripts/build_features.py --limit-recordings 4   # smoke test
    python scripts/build_features.py --track tabular  # one track only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, project_path, project_root_relative  # noqa: E402
from src.features_spectro import N_FREQ_BINS, spectrogram, tensor_shape  # noqa: E402
from src.features_tabular import segment_features  # noqa: E402
from src.framing import frame_resolution, segment_stft  # noqa: E402
from src.manifest import load_manifest  # noqa: E402

OUT_DIR = project_path("data", "processed")
TABULAR_PATH = OUT_DIR / "features_tabular.parquet"
SPECTRO_PATH = OUT_DIR / "spectrograms.npy"
INDEX_PATH = OUT_DIR / "spectrograms_index.parquet"

META_COLS = ["recording_id", "segment_idx", "bui", "y_presence", "y_model", "y_mode"]


def _with_folds(manifest: pd.DataFrame) -> pd.DataFrame:
    """Attach the saved fold assignment if it exists - never generate splits here."""
    try:
        from src.splits import attach_folds
        return attach_folds(manifest)
    except FileNotFoundError:
        print("  note: data/interim/splits.csv not found, index will have no fold column",
              file=sys.stderr)
        return manifest


def build(limit_recordings: int | None = None, track: str = "both",
          progress_every: int = 10) -> None:
    manifest = _with_folds(load_manifest())
    recordings = list(dict.fromkeys(manifest.recording_id))
    if limit_recordings:
        recordings = recordings[:limit_recordings]
        manifest = manifest[manifest.recording_id.isin(recordings)].reset_index(drop=True)

    n_segments = len(manifest)
    res = frame_resolution()
    do_tab = track in ("both", "tabular")
    do_spec = track in ("both", "spectro")

    print(f"{n_segments:,} segments over {len(recordings)} recordings")
    print(f"  frames/segment {res['n_frames_per_segment']}  df {res['df_hz']/1e3:.2f} kHz")
    if do_spec:
        shape = (n_segments,) + tensor_shape()
        print(f"  spectrogram stack {shape} float32 "
              f"= {np.prod(shape) * 4 / 1e9:.2f} GB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stack = None
    if do_spec:
        stack = np.lib.format.open_memmap(
            SPECTRO_PATH, mode="w+", dtype=np.float32,
            shape=(n_segments,) + tensor_shape())

    rows: list[dict] = []
    order: list[int] = []          # manifest positional index per stack row
    t0 = time.time()
    done = 0

    for r_i, rec in enumerate(recordings):
        sel = manifest.index[manifest.recording_id == rec]
        for pos in sel:
            row = manifest.loc[pos]
            framed = segment_stft(row)          # framed and transformed ONCE

            if do_tab:
                rows.append(segment_features(framed))
            if do_spec:
                stack[len(order)] = spectrogram(framed)
            order.append(pos)
            done += 1

        if (r_i + 1) % progress_every == 0 or r_i == len(recordings) - 1:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed else 0
            remaining = (n_segments - done) / rate if rate else 0
            print(f"  {r_i + 1:>3}/{len(recordings)} recordings  {done:>6,}/{n_segments:,} segments"
                  f"  {elapsed/60:>5.1f} min elapsed  ~{remaining/60:.1f} min left")

    meta = manifest.loc[order, [c for c in META_COLS + ["fold"] if c in manifest.columns]]
    meta = meta.reset_index(drop=True)

    if do_tab:
        design = pd.concat([meta, pd.DataFrame(rows)], axis=1)
        design.to_parquet(TABULAR_PATH, index=False)
        n_feat = design.shape[1] - meta.shape[1]
        print(f"\ntabular : {design.shape[0]:,} rows x {n_feat} features "
              f"(+{meta.shape[1]} meta) -> {project_root_relative(TABULAR_PATH)}")
        print(f"          NaNs: {int(design.isna().sum().sum())}  "
              f"infs: {int(np.isinf(design.select_dtypes('number')).sum().sum())}")

    if do_spec:
        stack.flush()
        meta.to_parquet(INDEX_PATH, index=False)
        print(f"spectro : {stack.shape} float32 -> {project_root_relative(SPECTRO_PATH)}")
        print(f"          index -> {project_root_relative(INDEX_PATH)}")

    print(f"\ntotal {(time.time() - t0)/60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-recordings", type=int, default=None,
                    help="only process the first N recordings (smoke test)")
    ap.add_argument("--track", choices=("both", "tabular", "spectro"), default="both")
    ap.add_argument("--progress-every", type=int, default=10,
                    help="print progress every N recordings")
    args = ap.parse_args()

    build(args.limit_recordings, args.track, args.progress_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
