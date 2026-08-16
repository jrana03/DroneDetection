"""Build data/interim/manifest.csv — one row per segment of the DroneRF dataset.

A row pairs the H and L recordings of the same time window and identifies one
SEGMENT_LEN-sample slice within them:

    path_h, path_l   file paths (relative to the project root, forward slashes)
    bui              full 5-digit BUI code from the filename
    recording_id     BUI + chunk index, i.e. the file the segment came from — grouping key
    segment_idx      position within the recording (0 .. segments_per_file-1)
    y_presence       0 = background, 1 = drone
    y_model          drone model, empty when absent
    y_mode           flight mode 1-4, empty when absent

BUI encoding (see the dataset paper):

    00000    background activity, no drone
    1XXXX    drone present
      100XX  Bebop      101XX  AR       110XX  Phantom
        XXX00 mode 1 (on and connected)   XXX01 mode 2 (hovering)
        XXX10 mode 3 (flying, no video)   XXX11 mode 4 (flying, recording)

Usage:
    python scripts/build_manifest.py
    python scripts/build_manifest.py --verify sample   # count samples in one file per recording
    python scripts/build_manifest.py --verify all      # count samples in every file (slow: ~75 GB of I/O)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

# Established in notebooks/explore_raw.ipynb: FS = 40 MHz, 10,000,000 samples per
# CSV (250 ms), analysed in 100,000-sample (2.5 ms) segments -> 100 segments per file.
SAMPLES_PER_FILE = 10_000_000
SEGMENT_LEN = 100_000
SEGMENTS_PER_FILE = SAMPLES_PER_FILE // SEGMENT_LEN

# filename stem, e.g. "10000H_3" -> bui 10000, band H, chunk 3
STEM_RE = re.compile(r"^(?P<bui>\d{5})(?P<band>[HL])_(?P<chunk>\d+)$")

MODELS = {"00": "Bebop", "01": "AR", "10": "Phantom"}
MODES = {"00": 1, "01": 2, "10": 3, "11": 4}

FIELDNAMES = [
    "path_h",
    "path_l",
    "bui",
    "recording_id",
    "segment_idx",
    "y_presence",
    "y_model",
    "y_mode",
]

# To READ the manifest, use src.manifest.load_manifest() — it sets the dtypes, without
# which the zero-padded bui column ("00000") is silently parsed as the integer 0.


def parse_bui(bui: str) -> tuple[int, str | None, int | None]:
    """Slice a 5-digit BUI into (y_presence, y_model, y_mode).

    Background (00000) has no model or mode; those are left empty in the manifest.
    """
    if len(bui) != 5 or not bui.isdigit():
        raise ValueError(f"not a 5-digit BUI: {bui!r}")

    presence = int(bui[0])
    if presence == 0:
        if bui != "00000":
            raise ValueError(f"BUI starts with 0 but is not background: {bui!r}")
        return 0, None, None

    model = MODELS.get(bui[1:3])
    mode = MODES.get(bui[3:5])
    if model is None:
        raise ValueError(f"unknown model bits {bui[1:3]!r} in BUI {bui!r}")
    if mode is None:
        raise ValueError(f"unknown mode bits {bui[3:5]!r} in BUI {bui!r}")
    return 1, model, mode


def count_samples(path: Path) -> int:
    """Number of values in a single-row comma-separated CSV, without parsing them."""
    commas = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            commas += chunk.count(b",")
    return commas + 1


def discover(raw_root: Path) -> dict[tuple[str, int], dict[str, Path]]:
    """Map (bui, chunk) -> {"H": path, "L": path} over every CSV under raw_root.

    The no-drone recording is split across ...H1/...H2 (and L1/L2) directories, but the
    chunk numbering continues across the split (0-20 then 21-40), so the directory
    suffix carries no information the filename does not already have.
    """
    found: dict[tuple[str, int], dict[str, Path]] = {}
    for path in sorted(raw_root.rglob("*.csv")):
        m = STEM_RE.match(path.stem)
        if not m:
            print(f"  skipping unrecognised filename: {path}", file=sys.stderr)
            continue
        key = (m["bui"], int(m["chunk"]))
        band = m["band"]
        slot = found.setdefault(key, {})
        if band in slot:
            raise ValueError(f"duplicate {band} file for {key}: {slot[band]} and {path}")
        slot[band] = path
    return found


def build_rows(raw_root: Path, project_root: Path, segments_per_file: int, verify: str):
    pairs = discover(raw_root)
    if not pairs:
        raise SystemExit(f"no CSV files found under {raw_root}")

    rows = []
    unpaired = []
    counted = {}
    seen_recordings = set()

    for (bui, chunk), slot in sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if "H" not in slot or "L" not in slot:
            unpaired.append((bui, chunk, sorted(slot)))
            continue

        presence, model, mode = parse_bui(bui)
        recording_id = f"{bui}_{chunk}"
        if recording_id in seen_recordings:
            raise ValueError(f"duplicate recording_id {recording_id}")
        seen_recordings.add(recording_id)

        n_segments = segments_per_file
        if verify == "all" or (verify == "sample" and bui not in counted):
            n_h = count_samples(slot["H"])
            n_l = count_samples(slot["L"])
            counted[bui] = (n_h, n_l)
            if n_h != n_l:
                print(f"  WARNING {recording_id}: H has {n_h:,} samples, L has {n_l:,}"
                      " - using the shorter of the two", file=sys.stderr)
            n_segments = min(n_h, n_l) // SEGMENT_LEN
            if n_segments != segments_per_file:
                print(f"  WARNING {recording_id}: {n_segments} segments, expected"
                      f" {segments_per_file}", file=sys.stderr)

        path_h = slot["H"].relative_to(project_root).as_posix()
        path_l = slot["L"].relative_to(project_root).as_posix()

        for segment_idx in range(n_segments):
            rows.append({
                "path_h": path_h,
                "path_l": path_l,
                "bui": bui,
                "recording_id": recording_id,
                "segment_idx": segment_idx,
                "y_presence": presence,
                "y_model": "" if model is None else model,
                "y_mode": "" if mode is None else mode,
            })

    return rows, unpaired, counted


def summarise(rows) -> None:
    """Print the class breakdown so a bad parse is obvious before anything downstream runs."""
    by_bui: dict[str, int] = {}
    by_presence: dict[int, int] = {}
    recordings: dict[str, set] = {}
    for r in rows:
        by_bui[r["bui"]] = by_bui.get(r["bui"], 0) + 1
        by_presence[r["y_presence"]] = by_presence.get(r["y_presence"], 0) + 1
        recordings.setdefault(r["bui"], set()).add(r["recording_id"])

    print(f"\n{len(rows):,} segments over {sum(len(v) for v in recordings.values())} recordings")
    print(f"  presence 0 (background): {by_presence.get(0, 0):>7,}")
    print(f"  presence 1 (drone)     : {by_presence.get(1, 0):>7,}")
    print(f"\n  {'BUI':<8}{'model':<10}{'mode':<6}{'recordings':>11}{'segments':>10}")
    for bui in sorted(by_bui):
        _, model, mode = parse_bui(bui)
        print(f"  {bui:<8}{model or '-':<10}{str(mode or '-'):<6}"
              f"{len(recordings[bui]):>11}{by_bui[bui]:>10,}")


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=project_root / "data" / "raw",
                    help="root of the raw data tree (default: data/raw)")
    ap.add_argument("--out", type=Path, default=project_root / "data" / "interim" / "manifest.csv",
                    help="output CSV (default: data/interim/manifest.csv)")
    ap.add_argument("--segments-per-file", type=int, default=SEGMENTS_PER_FILE,
                    help=f"segments assumed per CSV when not verifying (default: {SEGMENTS_PER_FILE})")
    ap.add_argument("--verify", choices=("none", "sample", "all"), default="none",
                    help="count samples instead of assuming: 'sample' does one recording per BUI,"
                         " 'all' does every file (~75 GB of I/O)")
    args = ap.parse_args()

    if not args.raw.is_dir():
        raise SystemExit(f"raw data directory not found: {args.raw}")

    print(f"scanning {args.raw}")
    rows, unpaired, counted = build_rows(args.raw, project_root,
                                         args.segments_per_file, args.verify)

    if unpaired:
        print(f"\n  WARNING: {len(unpaired)} chunk(s) missing an H or L counterpart, skipped:",
              file=sys.stderr)
        for bui, chunk, bands in unpaired:
            print(f"    {bui}_{chunk}: only {'/'.join(bands)}", file=sys.stderr)

    if counted:
        print(f"\nverified sample counts ({args.verify}):")
        for bui, (n_h, n_l) in sorted(counted.items()):
            print(f"  {bui}: H {n_h:,}  L {n_l:,}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    summarise(rows)
    print(f"\nwrote {args.out.relative_to(project_root).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
