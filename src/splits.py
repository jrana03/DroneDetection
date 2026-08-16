"""Grouped cross-validation splits, generated once and read from disk thereafter.

Fold assignment is a *recording-level* decision: groups are `recording_id` (BUI +
chunk index), so every segment of a recording lands in the same fold and no recording
is ever split across the train/test boundary. Segments within one recording are
2.5 ms slices of the same continuous capture — putting some in train and others in
test would leak almost perfectly and produce meaningless scores.

The assignment lives in data/interim/splits.csv. Generate it once:

    python src/splits.py                # writes the file, refuses to clobber
    python src/splits.py --force        # regenerate deliberately

and read it everywhere else via `load_splits()` / `attach_folds()` / `iter_folds()`.
Never build folds ad hoc in a training script — a different split makes every
previous number incomparable.

Every training script must call `assert_no_group_leakage(train, test)`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

# Support both `python src/splits.py` and `from src.splits import ...`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import config_path, load_config, project_root_relative  # noqa: E402
from src.manifest import load_manifest  # noqa: E402

SPLITS_DTYPES = {
    "recording_id": "string",
    "bui": "string",
    "y_presence": "int64",
    "y_model": "string",
    "y_mode": "Int64",
    "n_segments": "int64",
    "fold": "int64",
}

METHODS = ("stratified_group_kfold", "group_kfold")


# --------------------------------------------------------------------------------------
# the assertion every training script runs
# --------------------------------------------------------------------------------------

def assert_no_group_leakage(train: pd.DataFrame, test: pd.DataFrame, context: str = "") -> None:
    """Fail loudly if any recording appears on both sides of a split.

    Raises rather than using a bare `assert` on purpose: `python -O` strips assert
    statements, and this is exactly the check that must never be silently skipped.
    """
    for name, df in (("train", train), ("test", test)):
        if "recording_id" not in df.columns:
            raise KeyError(f"{name} frame has no recording_id column - cannot check leakage")

    overlap = set(train.recording_id) & set(test.recording_id)
    if overlap:
        where = f" [{context}]" if context else ""
        shown = sorted(overlap)
        listed = ", ".join(shown[:10]) + (f", ... (+{len(shown) - 10} more)" if len(shown) > 10 else "")
        msg = (
            f"\n{'=' * 78}\n"
            f"GROUP LEAKAGE{where}: {len(overlap)} recording(s) appear in BOTH train and test.\n"
            f"  {listed}\n"
            f"Any score computed from this split is invalid. Do not report it.\n"
            f"Folds come from data/interim/splits.csv - do not build splits ad hoc.\n"
            f"{'=' * 78}"
        )
        print(msg, file=sys.stderr, flush=True)
        raise AssertionError(msg)


# --------------------------------------------------------------------------------------
# generating the assignment
# --------------------------------------------------------------------------------------

def recording_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Collapse the segment manifest to one row per recording (the unit folds are assigned to)."""
    label_cols = ["bui", "y_presence", "y_model", "y_mode"]
    per_rec = (
        manifest.groupby("recording_id", as_index=False)
        .agg(**{c: (c, "first") for c in label_cols}, n_segments=("segment_idx", "size"))
    )

    # a recording must carry exactly one label set, or the manifest is wrong
    inconsistent = manifest.groupby("recording_id")[label_cols].nunique().gt(1).any(axis=1)
    if inconsistent.any():
        bad = list(inconsistent[inconsistent].index)
        raise ValueError(f"recordings with inconsistent labels in the manifest: {bad}")

    return per_rec.sort_values("recording_id").reset_index(drop=True)


def assign_folds(
    recordings: pd.DataFrame,
    n_splits: int,
    method: str = "stratified_group_kfold",
    seed: int = 42,
    stratify_on: str = "bui",
) -> pd.Series:
    """Return a fold index per row of `recordings`.

    Groups are recording_id — one recording per group, so the grouped splitters here
    simply guarantee that a recording is never divided. Stratifying on `bui` is what
    keeps each fold holding some of every drone/mode combination; plain GroupKFold
    balances group *sizes* only, which with 18-41 recordings per class can leave a
    fold with none of a rare class.
    """
    if method not in METHODS:
        raise ValueError(f"unknown split method {method!r}, expected one of {METHODS}")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if n_splits > len(recordings):
        raise ValueError(f"n_splits={n_splits} exceeds the {len(recordings)} recordings available")

    groups = recordings["recording_id"]
    folds = pd.Series(-1, index=recordings.index, dtype="int64")

    if method == "stratified_group_kfold":
        y = recordings[stratify_on]
        smallest = y.value_counts().min()
        if smallest < n_splits:
            print(f"  WARNING: rarest {stratify_on} class has only {smallest} recordings"
                  f" (< n_splits={n_splits}); some folds will not contain it", file=sys.stderr)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(recordings, y, groups)
    else:
        # GroupKFold is deterministic and takes no random_state
        splitter = GroupKFold(n_splits=n_splits)
        iterator = splitter.split(recordings, groups=groups)

    for fold, (_, test_idx) in enumerate(iterator):
        folds.iloc[test_idx] = fold

    if (folds < 0).any():
        raise RuntimeError("some recordings were not assigned a fold")
    return folds


def build_splits(manifest: pd.DataFrame | None = None, **overrides) -> tuple[pd.DataFrame, dict]:
    """Build the recording-level fold assignment. Returns (table, metadata)."""
    cfg = {**load_config()["splits"], **overrides}
    manifest = load_manifest() if manifest is None else manifest

    recordings = recording_table(manifest)
    recordings["fold"] = assign_folds(
        recordings,
        n_splits=cfg["n_splits"],
        method=cfg["method"],
        seed=cfg["seed"],
        stratify_on=cfg["stratify_on"],
    )

    meta = {
        "method": cfg["method"],
        "n_splits": int(cfg["n_splits"]),
        "seed": int(cfg["seed"]),
        "stratify_on": cfg["stratify_on"],
        "n_recordings": int(len(recordings)),
        "n_segments": int(recordings["n_segments"].sum()),
        "groups": "recording_id",
    }
    return recordings, meta


# --------------------------------------------------------------------------------------
# reading it back
# --------------------------------------------------------------------------------------

def load_splits(path: Path | None = None) -> pd.DataFrame:
    """Load the recording-level fold assignment."""
    path = Path(path) if path is not None else config_path("paths", "splits")
    if not path.exists():
        raise FileNotFoundError(
            f"splits not found at {path} - run: python src/splits.py"
        )
    return pd.read_csv(path, dtype=SPLITS_DTYPES)


def attach_folds(manifest: pd.DataFrame | None = None, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add a `fold` column to the segment manifest by joining on recording_id."""
    manifest = load_manifest() if manifest is None else manifest
    splits = load_splits() if splits is None else splits

    missing = set(manifest.recording_id) - set(splits.recording_id)
    if missing:
        raise ValueError(
            f"{len(missing)} recording(s) in the manifest have no fold assignment "
            f"(e.g. {sorted(missing)[:5]}) - the manifest changed since splits.csv was "
            f"written. Rebuild deliberately: python src/splits.py --force"
        )
    return manifest.merge(splits[["recording_id", "fold"]], on="recording_id", how="left")


def iter_folds(manifest: pd.DataFrame | None = None, splits: pd.DataFrame | None = None):
    """Yield (fold, train_df, test_df) over the saved folds, checking leakage each time."""
    df = attach_folds(manifest, splits)
    for fold in sorted(df.fold.unique()):
        train = df[df.fold != fold]
        test = df[df.fold == fold]
        assert_no_group_leakage(train, test, context=f"fold {fold}")
        yield int(fold), train, test


def summarise_folds(recordings: pd.DataFrame) -> None:
    """Print per-fold composition — the point is to see a rare class missing from a fold."""
    n_splits = recordings.fold.nunique()

    print(f"\nfold sizes ({len(recordings)} recordings, "
          f"{recordings.n_segments.sum():,} segments)")
    print(f"  {'fold':<6}{'recordings':>11}{'segments':>10}{'drone':>10}{'background':>12}")
    for fold, g in recordings.groupby("fold"):
        drone = g.loc[g.y_presence == 1, "n_segments"].sum()
        bg = g.loc[g.y_presence == 0, "n_segments"].sum()
        print(f"  {fold:<6}{len(g):>11}{g.n_segments.sum():>10,}{drone:>10,}{bg:>12,}")

    print(f"\nrecordings per BUI per fold")
    table = recordings.pivot_table(index="bui", columns="fold", values="recording_id",
                                  aggfunc="count", fill_value=0)
    header = "".join(f"{f'fold {c}':>9}" for c in table.columns)
    print(f"  {'BUI':<8}{header}{'total':>9}")
    for bui, row in table.iterrows():
        print(f"  {bui:<8}" + "".join(f"{v:>9}" for v in row) + f"{row.sum():>9}")

    empty = [(bui, c) for bui, row in table.iterrows() for c, v in row.items() if v == 0]
    if empty:
        print(f"\n  WARNING: {len(empty)} (BUI, fold) cell(s) are empty - those folds cannot"
              f" score that class:", file=sys.stderr)
        for bui, fold in empty:
            print(f"    BUI {bui} missing from fold {fold}", file=sys.stderr)
    else:
        print(f"\n  every BUI appears in all {n_splits} folds")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate data/interim/splits.csv (once).")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing splits.csv — this invalidates comparison with "
                         "every result produced under the old split")
    ap.add_argument("--n-splits", type=int, default=None, help="override config.yaml splits.n_splits")
    ap.add_argument("--method", choices=METHODS, default=None, help="override config.yaml splits.method")
    ap.add_argument("--seed", type=int, default=None, help="override config.yaml splits.seed")
    args = ap.parse_args()

    out = config_path("paths", "splits")
    if out.exists() and not args.force:
        print(f"{project_root_relative(out)} already exists - refusing to regenerate.\n"
              f"Splits are generated once so results stay comparable. Use --force if you "
              f"really mean to change them.", file=sys.stderr)
        return 1

    overrides = {k: v for k, v in
                 (("n_splits", args.n_splits), ("method", args.method), ("seed", args.seed))
                 if v is not None}

    recordings, meta = build_splits(**overrides)

    out.parent.mkdir(parents=True, exist_ok=True)
    recordings.to_csv(out, index=False)
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"method={meta['method']}  n_splits={meta['n_splits']}  seed={meta['seed']}  "
          f"groups={meta['groups']}")
    summarise_folds(recordings)

    # prove the saved file is leakage-free before anyone trains on it
    for fold, train, test in iter_folds():
        pass
    print(f"\nleakage check passed for all {meta['n_splits']} folds")
    print(f"wrote {project_root_relative(out)} and {project_root_relative(meta_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
