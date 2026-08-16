"""Track A - per-frame spectral features, aggregated to one row per segment.

Two levels:

    frame_features(mag, freqs)   -> (n_frames, n_frame_features)  spectral shape + occupancy
    segment_features(framed)     -> dict, one row of the design matrix

Frame-level features are aggregated to segment level with six statistics each (mean, std,
min, max, p25, p75), and a handful of genuinely segment-level features are added on top:
burst duty cycle, burst/gap durations, and the hopping indicator. Those last ones describe
the *sequence* of frames and have no per-frame value to aggregate.

Everything here is computed from the LINEAR magnitude spectrum carried on FramedSegment
(`mag_l`, `mag_h`), joined across the two halves. The signal is framed and transformed once
in src/framing.py; this module never re-frames or re-transforms.

Why linear and not the dB tensor the CNN uses: a centroid weights frequency by magnitude,
entropy needs a non-negative distribution that can be normalised to sum 1, and flatness is
a ratio of geometric to arithmetic mean. dB values are negative below the reference and the
weighting is no longer proportional to energy, so all three are meaningless on dB input.

Scale invariance: band *ratios*, centroid, spread, rolloff, entropy, flatness, occupied
bandwidth and peak counts are all invariant to overall gain. Band energies in dB, total
power and the noise floor estimate are not - they are referenced to the frame-level
calibration (src.framing.frame_reference_db) so they stay comparable across recordings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.framing import (  # noqa: E402
    FRAME_SEAM_BINS,
    FramedSegment,
    frame_reference_db,
    segment_stft,
)
from src.io import joined_freqs_hz, seam_mask  # noqa: E402

_CFG = load_config()
_TAB = _CFG.get("features_tabular", {})

N_SUBBANDS = int(_TAB.get("n_subbands", 16))
ROLLOFF_FRACTIONS = tuple(_TAB.get("rolloff_fractions", (0.85, 0.95)))
OCCUPIED_FRACTION = float(_TAB.get("occupied_fraction", 0.99))
PEAK_K = float(_TAB.get("peak_k", 6.0))              # peaks above median + k*MAD
ACTIVE_SUBBAND_DB = float(_TAB.get("active_subband_db", 6.0))   # dB over noise floor
BURST_DB = float(_TAB.get("burst_db", 6.0))          # frame power over noise floor
AGGREGATIONS = ("mean", "std", "min", "max", "p25", "p75")

_EPS = 1e-20


# --------------------------------------------------------------------------------------
# per-frame features
# --------------------------------------------------------------------------------------

def _subband_edges(n_bins: int, n_subbands: int = N_SUBBANDS) -> np.ndarray:
    return np.linspace(0, n_bins, n_subbands + 1).astype(int)


def frame_features(mag: np.ndarray, freqs: np.ndarray, n_subbands: int = N_SUBBANDS,
                   ref_db: float = 0.0) -> tuple[np.ndarray, list[str]]:
    """Spectral-shape and occupancy features for every frame.

    mag     (n_frames, n_bins) LINEAR magnitude
    freqs   (n_bins,) bin frequencies in Hz
    ref_db  noise-floor reference subtracted from the dB-valued features

    Returns (values (n_frames, n_features), feature names).
    """
    mag = np.asarray(mag, dtype=np.float64)
    if mag.ndim != 2:
        raise ValueError(f"expected (n_frames, n_bins), got {mag.shape}")
    if freqs.size != mag.shape[1]:
        raise ValueError(f"freqs has {freqs.size} bins, mag has {mag.shape[1]}")

    n_frames, n_bins = mag.shape
    power = mag ** 2
    total_power = power.sum(axis=1) + _EPS

    cols: list[np.ndarray] = []
    names: list[str] = []

    # --- band energies and ratios ---------------------------------------------------
    edges = _subband_edges(n_bins, n_subbands)
    band_power = np.stack([power[:, edges[i]:edges[i + 1]].sum(axis=1)
                           for i in range(n_subbands)], axis=1)
    band_db = 10.0 * np.log10(band_power + _EPS) - ref_db
    band_ratio = band_power / total_power[:, None]

    for i in range(n_subbands):
        cols.append(band_db[:, i]); names.append(f"band{i:02d}_db")
    for i in range(n_subbands):
        cols.append(band_ratio[:, i]); names.append(f"band{i:02d}_ratio")

    # --- centroid and spread (power-weighted moments of frequency) -------------------
    centroid = (freqs[None, :] * power).sum(axis=1) / total_power
    var = ((freqs[None, :] - centroid[:, None]) ** 2 * power).sum(axis=1) / total_power
    spread = np.sqrt(np.maximum(var, 0.0))
    cols += [centroid, spread]; names += ["centroid_hz", "spread_hz"]

    # --- rolloff: frequency below which a fraction of energy lies --------------------
    cumulative = np.cumsum(power, axis=1)
    for frac in ROLLOFF_FRACTIONS:
        idx = (cumulative >= frac * total_power[:, None]).argmax(axis=1)
        cols.append(freqs[idx]); names.append(f"rolloff{int(frac * 100)}_hz")

    # --- entropy and flatness --------------------------------------------------------
    p = power / total_power[:, None]
    entropy = -(p * np.log(p + _EPS)).sum(axis=1) / np.log(n_bins)   # normalised to [0, 1]
    log_mag = np.log(mag + _EPS)
    flatness = np.exp(log_mag.mean(axis=1)) / (mag.mean(axis=1) + _EPS)
    cols += [entropy, flatness]; names += ["entropy", "flatness"]

    # --- peaks -----------------------------------------------------------------------
    peak_bin = mag.argmax(axis=1)
    peak_freq = freqs[peak_bin]
    peak_to_mean = mag.max(axis=1) / (mag.mean(axis=1) + _EPS)

    median = np.median(mag, axis=1, keepdims=True)
    mad = np.median(np.abs(mag - median), axis=1, keepdims=True)
    n_peaks = (mag > median + PEAK_K * 1.4826 * mad).sum(axis=1).astype(np.float64)
    cols += [peak_freq, peak_to_mean, n_peaks]
    names += ["peak_freq_hz", "peak_to_mean", "n_peaks"]

    # --- occupancy -------------------------------------------------------------------
    # occupied bandwidth: the contiguous span holding OCCUPIED_FRACTION of the energy,
    # taken symmetrically about the median of the energy distribution
    tail = (1.0 - OCCUPIED_FRACTION) / 2.0
    lo_idx = (cumulative >= tail * total_power[:, None]).argmax(axis=1)
    hi_idx = (cumulative >= (1.0 - tail) * total_power[:, None]).argmax(axis=1)
    occupied_bw = freqs[hi_idx] - freqs[lo_idx]

    mag_db = 20.0 * np.log10(mag + _EPS)
    noise_floor_db = np.percentile(mag_db, 10, axis=1) - ref_db     # reported as-is

    # Thresholding needs a floor in the POWER domain, and it must be the noise MEAN, not
    # a low percentile of magnitude. Two corrections, both of which bit here:
    #   1. bin power of a noise-only spectrum is ~Exponential, whose median is mean*ln2,
    #      so the mean power per bin is median(power)/ln2;
    #   2. a sub-band sums `width` bins, so its noise level sits 10*log10(width) higher.
    # Comparing a summed band energy against a 10th-percentile magnitude floor instead
    # leaves a ~9.8 dB systematic gap - larger than the 6 dB threshold - so every band of
    # a silent segment reads as active.
    noise_power_bin = np.median(power, axis=1) / np.log(2.0)
    widths = np.diff(edges).astype(np.float64)
    band_floor = 10.0 * np.log10(noise_power_bin[:, None] * widths[None, :] + _EPS) - ref_db
    active = (band_db - band_floor) > ACTIVE_SUBBAND_DB
    n_active = active.sum(axis=1).astype(np.float64)
    total_db = 10.0 * np.log10(total_power) - ref_db

    cols += [occupied_bw, n_active, noise_floor_db, total_db]
    names += ["occupied_bw_hz", "n_active_subbands", "noise_floor_db", "total_power_db"]

    # --- spectral flux: change from the previous frame --------------------------------
    flux = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 1:
        diff = np.diff(p, axis=0)          # on the normalised spectrum: shape change only
        flux[1:] = (diff ** 2).sum(axis=1)
    cols.append(flux); names.append("flux")

    return np.stack(cols, axis=1), names


# --------------------------------------------------------------------------------------
# frame -> segment aggregation
# --------------------------------------------------------------------------------------

def aggregate_frames(values: np.ndarray, names: list[str]) -> dict[str, float]:
    """Six statistics per frame-level feature: mean, std, min, max, p25, p75."""
    q25, q75 = np.percentile(values, [25, 75], axis=0)
    stats = {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "p25": q25,
        "p75": q75,
    }
    return {f"{name}_{stat}": float(arr[i])
            for stat, arr in stats.items()
            for i, name in enumerate(names)}


def burst_statistics(total_power_db: np.ndarray, noise_floor_db: np.ndarray,
                     hop_s: float, n_bins: int, threshold_db: float = BURST_DB) -> dict[str, float]:
    """Burst structure over the segment: duty cycle, burst and gap durations.

    A frame is 'active' when its total power exceeds the segment's noise floor by
    threshold_db. Runs of active frames are bursts; runs of inactive frames are gaps.

    The reference is the segment's OWN quiet level: the 10th percentile of per-frame total
    power. Deriving it from noise_floor_db instead does not work - that is a percentile of
    magnitude while total power is a sum of squares, and the two differ by a systematic
    ~9.8 dB (Rayleigh magnitude vs mean power), which swamps a 6 dB threshold and pins
    duty cycle at 1.0 for every segment including pure noise.

    Consequence worth knowing: on a segment that is entirely burst, duty cycle is 1.0, and
    on one that is entirely quiet it is ~0.0 - both correct, but it means duty cycle
    describes structure WITHIN the segment, not absolute occupancy. total_power_db_mean
    carries the absolute level.
    """
    floor = np.percentile(total_power_db, 10)
    active = total_power_db > (floor + threshold_db)
    n = active.size

    runs, lengths = [], []
    if n:
        change = np.flatnonzero(np.diff(active.astype(np.int8))) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [n]])
        runs = active[starts]
        lengths = ends - starts

    burst_len = np.array([l for r, l in zip(runs, lengths) if r], dtype=np.float64)
    gap_len = np.array([l for r, l in zip(runs, lengths) if not r], dtype=np.float64)

    def _stats(arr, prefix):
        if arr.size == 0:
            return {f"{prefix}_mean_s": 0.0, f"{prefix}_std_s": 0.0}
        return {f"{prefix}_mean_s": float(arr.mean() * hop_s),
                f"{prefix}_std_s": float(arr.std() * hop_s)}

    out = {
        "duty_cycle": float(active.mean()),
        "n_bursts": float(burst_len.size),
    }
    out.update(_stats(burst_len, "burst_duration"))
    out.update(_stats(gap_len, "interburst"))
    return out


def hopping_statistics(mag: np.ndarray) -> dict[str, float]:
    """Does the peak frequency move between frames? Std / range of the peak bin index."""
    peak_bin = mag.argmax(axis=1).astype(np.float64)
    return {
        "peak_bin_std": float(peak_bin.std()),
        "peak_bin_range": float(np.ptp(peak_bin)),
        "peak_bin_unique_frac": float(np.unique(peak_bin).size / peak_bin.size),
    }


# --------------------------------------------------------------------------------------
# the entry point
# --------------------------------------------------------------------------------------

def joined_magnitude(framed: FramedSegment, seam_bins: int = FRAME_SEAM_BINS):
    """Join the two halves' LINEAR magnitudes per frame, dropping the seam bins.

    The halves are gain-matched to within 0.07 dB at frame level (see
    data/interim/frame_calibration.json), so joining linear magnitudes directly is sound.
    """
    n_half = framed.mag_l.shape[1]
    mag = np.concatenate([framed.mag_l, framed.mag_h], axis=1)
    freqs = joined_freqs_hz(n_half)
    mask = seam_mask(n_half, seam_bins)
    return mag[:, mask], freqs[mask]


def segment_features(framed: FramedSegment, n_subbands: int = N_SUBBANDS,
                     seam_bins: int = FRAME_SEAM_BINS) -> dict[str, float]:
    """One segment -> one row of the design matrix."""
    mag, freqs = joined_magnitude(framed, seam_bins)

    ref = frame_reference_db(framed.meta["frame_len"], framed.meta["window"])
    ref_db = 0.5 * (ref["l_floor_db"] + ref["h_floor_db"])

    values, names = frame_features(mag, freqs, n_subbands, ref_db)
    row = aggregate_frames(values, names)

    total_db = values[:, names.index("total_power_db")]
    floor_db = values[:, names.index("noise_floor_db")]
    row.update(burst_statistics(total_db, floor_db, framed.meta["hop_duration_s"],
                                n_bins=mag.shape[1]))
    row.update(hopping_statistics(mag))
    return row


def features_for_row(row, **kwargs) -> dict[str, float]:
    """Manifest row -> feature dict, framing the segment on the way."""
    return segment_features(segment_stft(row), **kwargs)


def feature_names(n_subbands: int = N_SUBBANDS, n_bins: int = 1022) -> list[str]:
    """The design matrix's columns, without computing anything."""
    dummy = np.ones((2, n_bins))
    _, names = frame_features(dummy, np.linspace(0, 1, n_bins), n_subbands)
    cols = [f"{name}_{stat}" for stat in AGGREGATIONS for name in names]
    cols += ["duty_cycle", "n_bursts", "burst_duration_mean_s", "burst_duration_std_s",
             "interburst_mean_s", "interburst_std_s",
             "peak_bin_std", "peak_bin_range", "peak_bin_unique_frac"]
    return cols


def to_frame(rows: list[dict], meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature dicts -> design matrix, optionally prefixed with manifest/label columns."""
    df = pd.DataFrame(rows)
    if meta is not None:
        df = pd.concat([meta.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    return df
