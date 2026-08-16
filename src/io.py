"""Raw segment access, plus the whole-segment spectral view.

Two entry points, for two different jobs:

    load_segment(row)      -> SegmentSamples(l, h)   RAW TIME-DOMAIN samples, no transform
    segment_spectrum(row)  -> 1-D joined spectrum    whole segment transformed at once

`load_segment` is what the pipeline actually runs on. It returns time-domain samples
because framing has to happen before any transform: src.framing frames each half, applies
the Hann window per frame, rffts each frame, and only then joins the halves per frame.
Transforming here would make that impossible.

`segment_spectrum` is the diagnostic view from step 4 - one transform over all 100,000
samples, so no time resolution within the segment. Used by notebooks/verify_pipeline.ipynb to check the seam
and what normalisation costs. Not the CNN input.

WHEREVER THE JOIN HAPPENS, IT HAPPENS IN THE FREQUENCY DOMAIN, not the time domain.

    L samples --rfft--> |L| in dB --normalise--> \
                                                  concat --> full-band spectrum
    H samples --rfft--> |H| in dB --normalise--> /

The two receivers observe *different frequency ranges* over the *same* time window: L is
the lower 40 MHz of the monitored 2.4 GHz band, H the upper 40 MHz. Concatenating their
raw time-domain samples would be meaningless - it would splice two different signals end
to end and imply a 500 ms capture that never happened. Transforming first and then
concatenating along the frequency axis is the only join that corresponds to anything
physical: the result is one spectrum covering the whole 80 MHz band at one instant.

Bin k of a half's rfft is mapped linearly onto that receiver's 40 MHz sub-band. The
absolute frequency axis (2.400-2.480 GHz) is nominal - it comes from the dataset
description, not from anything recorded in the CSVs - and is used for plotting only.
Downstream code should depend on bin *positions*, not on the absolute axis.

Seam: the join point is a real discontinuity (two independent receivers, each with its
own filter roll-off at its band edge). `seam_bins` bins either side are dropped by
default; see `SEAM_BINS`.

Normalisation - read this before choosing a method:

    Each half is normalised *independently*, so the receivers' different gains cannot
    become a feature. But per-segment normalisation (`robust_z`, `zscore`, `median_db`)
    also removes the segment's absolute power level, and on this dataset that level is
    by far the strongest presence cue: a transmitting L segment sits ~47 dB above the
    noise floor, while its peak-to-floor *contrast* is the same ~31 dB as a silent one
    (see notebooks/explore_raw.ipynb). Normalising per segment throws the 47 dB away
    and keeps only the 31 dB that does not discriminate.

    `reference_db` exists for that reason: it subtracts a *fixed* per-band constant
    measured once on no-drone data, which equalises the receivers without touching
    per-segment level. Use it when the model needs to see absolute power (presence
    detection); use `robust_z` when it should see spectral shape only.

Usage:

    from src.io import load_segment, segment_spectrum
    from src.manifest import load_manifest

    manifest = load_manifest()
    row = manifest.iloc[0]

    l, h = load_segment(row)          # raw time-domain halves -> src.framing
    x = segment_spectrum(row)         # whole-segment joined spectrum -> diagnostics
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import NamedTuple
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, project_path  # noqa: E402

_CFG = load_config()
FS = float(_CFG["signal"]["fs_hz"])
SEGMENT_LEN = int(_CFG["signal"]["segment_len"])

# Nominal band edges (dataset description, not recorded in the files). Plotting only.
BAND_START_HZ = 2.400e9
HALF_BW_HZ = 40e6

NORMALISE_METHODS = ("robust_z", "zscore", "median_db", "reference_db", "none")
SEAM_BINS = int(_CFG.get("features", {}).get("seam_bins", 8))
DEFAULT_NORMALISE = str(_CFG.get("features", {}).get("normalise", "robust_z"))

_EPS = 1e-12


# --------------------------------------------------------------------------------------
# raw file access
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _load_file_cached(path_str: str) -> np.ndarray:
    """Parse one 10-million-sample CSV. Cached: consecutive segments reuse the same file.

    np.loadtxt, not pd.read_csv. These files are ONE row of 10 million comma-separated
    values, so pandas builds a 10-million-COLUMN DataFrame - measured at 102 s per file
    against 3.3 s for np.loadtxt, for byte-identical output. Over the 454 files in the
    dataset that is 12.9 hours versus 25 minutes.

    Each cached array is ~80 MB, so the cache holds a few hundred MB at maxsize=4 -
    enough for the H and L of the current recording plus one being switched away from.
    """
    arr = np.loadtxt(path_str, delimiter=",", dtype=np.float64)
    arr.setflags(write=False)   # cached and shared - never mutate in place
    return arr


def clear_file_cache() -> None:
    _load_file_cached.cache_clear()


def read_segment_samples(path, segment_idx: int, segment_len: int = SEGMENT_LEN) -> np.ndarray:
    """Raw time-domain ADC counts for one segment of one file."""
    path = Path(path)
    if not path.is_absolute():
        path = project_path(str(path))
    x = _load_file_cached(str(path))

    start = segment_idx * segment_len
    stop = start + segment_len
    if stop > x.size:
        raise IndexError(
            f"segment {segment_idx} needs samples [{start}:{stop}) but {path.name} "
            f"has only {x.size:,}"
        )
    return x[start:stop]


# --------------------------------------------------------------------------------------
# spectra and normalisation
# --------------------------------------------------------------------------------------

def half_spectrum_db(seg: np.ndarray) -> np.ndarray:
    """rFFT magnitude of one half's segment, in dB. Length = len(seg)//2 + 1."""
    return 20.0 * np.log10(np.abs(np.fft.rfft(seg)) + _EPS)


def normalise_half(db: np.ndarray, method: str = DEFAULT_NORMALISE,
                   reference_db: float | None = None) -> np.ndarray:
    """Normalise one half-band spectrum. See the module docstring on what each costs.

    robust_z      (db - median) / (1.4826 * MAD)   per segment; median/MAD ignore bursts
    zscore        (db - mean) / std                per segment; bursts pull both stats
    median_db      db - median                     per segment; keeps dB units and shape
    reference_db   db - reference_db               FIXED constant; keeps absolute level
    none           unchanged
    """
    if method == "none":
        return db.astype(np.float64, copy=True)

    if method == "robust_z":
        centre = np.median(db)
        mad = np.median(np.abs(db - centre))
        scale = 1.4826 * mad
        return (db - centre) / (scale if scale > _EPS else 1.0)

    if method == "zscore":
        std = db.std()
        return (db - db.mean()) / (std if std > _EPS else 1.0)

    if method == "median_db":
        return db - np.median(db)

    if method == "reference_db":
        if reference_db is None:
            raise ValueError("method='reference_db' needs a reference_db value "
                             "(see config.yaml calibration)")
        return db - reference_db

    raise ValueError(f"unknown normalise method {method!r}, expected one of {NORMALISE_METHODS}")


def _reference_for(band: str) -> float:
    cal = _CFG.get("calibration", {})
    key = "h_floor_db" if band == "H" else "l_floor_db"
    if key not in cal:
        raise ValueError(f"config.yaml has no calibration.{key} - needed for reference_db")
    return float(cal[key])


# --------------------------------------------------------------------------------------
# joining
# --------------------------------------------------------------------------------------

def joined_freqs_hz(n_half_bins: int) -> np.ndarray:
    """Nominal absolute frequency of every bin of the joined spectrum (plotting only)."""
    l_edge = BAND_START_HZ + np.linspace(0.0, HALF_BW_HZ, n_half_bins, endpoint=False)
    h_edge = BAND_START_HZ + HALF_BW_HZ + np.linspace(0.0, HALF_BW_HZ, n_half_bins, endpoint=False)
    return np.concatenate([l_edge, h_edge])


def seam_mask(n_half_bins: int, seam_bins: int = SEAM_BINS) -> np.ndarray:
    """Boolean mask over joined bins: True = keep, False = at the seam.

    The seam sits between the last L bin and the first H bin. Both sides are affected:
    each receiver rolls off at its own band edge, so the bins nearest the join are
    filter skirt rather than signal.
    """
    mask = np.ones(2 * n_half_bins, dtype=bool)
    if seam_bins > 0:
        mask[n_half_bins - seam_bins: n_half_bins + seam_bins] = False
    return mask


@dataclass
class Segment:
    """A joined segment plus everything needed to interpret or plot it."""
    values: np.ndarray          # joined, normalised spectrum (seam handled per policy)
    freqs_hz: np.ndarray        # same length as values
    keep_mask: np.ndarray       # over the FULL joined axis; False at the seam
    n_half_bins: int
    seam_index: int             # index of the join on the full axis
    normalise: str
    seam_policy: str
    recording_id: str | None = None
    segment_idx: int | None = None

    @property
    def seam_dropped(self) -> bool:
        return self.seam_policy == "drop"


def join_halves(db_l: np.ndarray, db_h: np.ndarray, seam_bins: int = SEAM_BINS,
                seam_policy: str = "drop") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate two normalised half spectra, L first (lower band), then H.

    Returns (values, freqs_hz, keep_mask). keep_mask is always over the full axis;
    values has the seam removed when seam_policy='drop'.
    """
    if db_l.shape != db_h.shape:
        raise ValueError(f"halves differ in length: L {db_l.shape}, H {db_h.shape}")
    if seam_policy not in ("drop", "flag", "none"):
        raise ValueError(f"unknown seam_policy {seam_policy!r}, expected drop/flag/none")

    n_half = db_l.size
    values = np.concatenate([db_l, db_h])
    freqs = joined_freqs_hz(n_half)
    mask = seam_mask(n_half, seam_bins if seam_policy != "none" else 0)

    if seam_policy == "drop":
        return values[mask], freqs[mask], mask
    return values, freqs, mask


# --------------------------------------------------------------------------------------
# the entry point: raw time-domain halves
# --------------------------------------------------------------------------------------

class SegmentSamples(NamedTuple):
    """The two receivers' time-domain samples for one segment, in raw ADC counts.

    L first, matching the order the halves are concatenated in after transforming.
    Unpacks as a tuple (`l, h = load_segment(row)`) and converts to a (2, N) array
    via np.asarray().
    """
    l: np.ndarray
    h: np.ndarray


def load_segment(row, segment_len: int = SEGMENT_LEN) -> SegmentSamples:
    """Load one manifest row as RAW TIME-DOMAIN samples for both halves.

    No transform, no normalisation, no join - deliberately. Framing has to happen on
    the time-domain signal (src/framing.py), the window is applied per frame, and the
    halves are only joined after each frame has been transformed. Normalising or
    transforming here would foreclose all of that.

    For the whole-segment joined spectrum (the step-4 diagnostic view), use
    `segment_spectrum()` below.

    row  a manifest row (pd.Series or dict) with path_h, path_l, segment_idx

    Returns SegmentSamples(l, h), each of length segment_len.
    """
    get = row.get if hasattr(row, "get") else row.__getitem__
    segment_idx = int(get("segment_idx"))
    return SegmentSamples(
        l=read_segment_samples(get("path_l"), segment_idx, segment_len),
        h=read_segment_samples(get("path_h"), segment_idx, segment_len),
    )


# --------------------------------------------------------------------------------------
# whole-segment spectrum (one transform over all SEGMENT_LEN samples)
# --------------------------------------------------------------------------------------

def segment_spectrum(row, normalise: str = DEFAULT_NORMALISE, seam_bins: int = SEAM_BINS,
                     seam_policy: str = "drop", bin_avg: int | None = None,
                     detail: bool = False):
    """One manifest row -> a joined, normalised full-band spectrum for the WHOLE segment.

    This transforms all SEGMENT_LEN samples at once, so it has no time resolution within
    the segment - it is the diagnostic view (is the seam visible? does normalisation
    preserve level?), not the CNN input. For the time-frequency tensor, frame first:
    see src.framing.segment_stft().

    row         a manifest row (pd.Series or dict) with path_h, path_l, segment_idx
    normalise   per-half normalisation, see normalise_half()
    seam_bins   bins dropped/flagged either side of the join
    seam_policy 'drop' (default), 'flag' (keep values, return mask), or 'none'
    bin_avg     average every N adjacent bins to shrink the vector (None = full resolution)
    detail      return a Segment dataclass instead of a bare array

    Returns np.ndarray, or Segment when detail=True.
    """
    if normalise not in NORMALISE_METHODS:
        raise ValueError(f"unknown normalise method {normalise!r}, expected one of {NORMALISE_METHODS}")

    get = row.get if hasattr(row, "get") else row.__getitem__
    segment_idx = int(get("segment_idx"))

    seg_l = read_segment_samples(get("path_l"), segment_idx)
    seg_h = read_segment_samples(get("path_h"), segment_idx)

    db_l = half_spectrum_db(seg_l)
    db_h = half_spectrum_db(seg_h)

    ref_l = _reference_for("L") if normalise == "reference_db" else None
    ref_h = _reference_for("H") if normalise == "reference_db" else None
    db_l = normalise_half(db_l, normalise, ref_l)
    db_h = normalise_half(db_h, normalise, ref_h)

    values, freqs, mask = join_halves(db_l, db_h, seam_bins, seam_policy)

    if bin_avg and bin_avg > 1:
        values, freqs = _bin_average(values, freqs, bin_avg)

    if not detail:
        return values

    n_half = db_l.size
    return Segment(
        values=values,
        freqs_hz=freqs,
        keep_mask=mask,
        n_half_bins=n_half,
        seam_index=n_half,
        normalise=normalise,
        seam_policy=seam_policy,
        recording_id=get("recording_id") if _has(row, "recording_id") else None,
        segment_idx=segment_idx,
    )


def _has(row, key: str) -> bool:
    try:
        return key in row
    except TypeError:
        return False


def _bin_average(values: np.ndarray, freqs: np.ndarray, factor: int):
    """Average adjacent bins. Trailing bins that do not fill a group are dropped."""
    n = (values.size // factor) * factor
    return (values[:n].reshape(-1, factor).mean(axis=1),
            freqs[:n].reshape(-1, factor).mean(axis=1))


# --------------------------------------------------------------------------------------
# the sanity check: is the seam visible?
# --------------------------------------------------------------------------------------

def seam_step_db(row, normalise: str = DEFAULT_NORMALISE, seam_bins: int = SEAM_BINS,
                 window: int = 200) -> dict:
    """Measure the step across the seam - the quantitative form of 'is the seam visible?'.

    Compares the mean level of `window` bins either side of the dropped seam region.
    A step near zero means per-half normalisation is doing its job; a large step means
    the halves are still on different scales and the join is a feature the model will find.
    """
    seg = segment_spectrum(row, normalise=normalise, seam_bins=seam_bins,
                           seam_policy="flag", detail=True)
    n_half = seg.n_half_bins
    left = seg.values[n_half - seam_bins - window: n_half - seam_bins]
    right = seg.values[n_half + seam_bins: n_half + seam_bins + window]

    raw = segment_spectrum(row, normalise="none", seam_bins=seam_bins,
                           seam_policy="flag", detail=True)
    raw_left = raw.values[n_half - seam_bins - window: n_half - seam_bins]
    raw_right = raw.values[n_half + seam_bins: n_half + seam_bins + window]

    return {
        "normalise": normalise,
        "step_normalised": float(right.mean() - left.mean()),
        "step_raw_db": float(raw_right.mean() - raw_left.mean()),
        "left_mean": float(left.mean()),
        "right_mean": float(right.mean()),
        "window": window,
        "seam_bins": seam_bins,
    }
