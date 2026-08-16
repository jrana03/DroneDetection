"""Track B - the spectrogram tensor for the CNN.

    STFT (same framing as track A)  ->  |S|  ->  20*log10(|S| + eps)
      -> per-spectrogram normalisation (subtract mean, divide by std)
      -> average the frequency axis down to N_FREQ_BINS
      -> (freq_bins, time_frames, 1) float32

Stored as ONE .npy memmap of shape (n_segments, freq_bins, time_frames, 1) plus an index
parquet carrying recording_id, segment_idx, labels and fold for every row. The memmap means
training reads a slice off disk instead of holding ~2 GB of tensor in memory, and the index
is what joins a row back to its manifest entry - never rely on positional order alone.

Per-spectrogram normalisation, and what it does:

    Subtracting each spectrogram's own mean and dividing by its own std removes the
    segment's overall level while preserving contrast *within* the spectrogram - which
    frames are loud relative to the others, and which bins. That is deliberate here: it is
    the standard CNN input treatment and makes the network invariant to gain and distance.

    The cost is the same one measured in notebook 02: a segment that is uniformly loud and
    one that is uniformly quiet both normalise to mean 0, so absolute presence level is not
    available to the network - it has to detect drones from time-frequency *structure*
    instead. Set `features_spectro.normalise: reference_db` in config.yaml to keep absolute
    level instead (uses the frame-level calibration).

Frequency downsampling: 1022 joined bins averaged into 128 (config
`features_spectro.n_freq_bins`). Averaging in the dB domain is a geometric mean of
magnitude, which is the right way to pool a log-scaled quantity and is less peak-dominated
than an arithmetic mean of power.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.framing import (  # noqa: E402
    FRAME_SEAM_BINS,
    FramedSegment,
    frame_reference_db,
    segment_stft,
    to_db,
)
from src.io import joined_freqs_hz, seam_mask  # noqa: E402

_CFG = load_config()
_SPEC = _CFG.get("features_spectro", {})

N_FREQ_BINS = int(_SPEC.get("n_freq_bins", 128))
NORMALISE = str(_SPEC.get("normalise", "zscore"))     # 'zscore' | 'reference_db' | 'none'
DTYPE = np.dtype(_SPEC.get("dtype", "float32"))

_EPS = 1e-12


def downsample_freq(spec: np.ndarray, n_out: int = N_FREQ_BINS) -> np.ndarray:
    """Average the frequency axis down to n_out bins. spec is (n_frames, n_bins).

    Bins are split into n_out near-equal groups; a trailing remainder is distributed
    rather than dropped, so the full band is represented.
    """
    n_frames, n_bins = spec.shape
    if n_out >= n_bins:
        return spec.astype(np.float64, copy=True)

    edges = np.linspace(0, n_bins, n_out + 1).astype(int)
    out = np.empty((n_frames, n_out), dtype=np.float64)
    for i in range(n_out):
        out[:, i] = spec[:, edges[i]:edges[i + 1]].mean(axis=1)
    return out


def downsampled_freqs(n_half_bins: int, n_out: int = N_FREQ_BINS,
                      seam_bins: int = FRAME_SEAM_BINS) -> np.ndarray:
    """Centre frequency of each downsampled bin - for plotting and interpretation."""
    freqs = joined_freqs_hz(n_half_bins)[seam_mask(n_half_bins, seam_bins)]
    edges = np.linspace(0, freqs.size, n_out + 1).astype(int)
    return np.array([freqs[edges[i]:edges[i + 1]].mean() for i in range(n_out)])


def normalise_spectrogram(spec: np.ndarray, method: str = NORMALISE,
                          reference_db: float | None = None) -> np.ndarray:
    """Normalise one whole spectrogram (not per frame, not per bin)."""
    if method == "none":
        return spec.astype(np.float64, copy=True)

    if method == "zscore":
        std = spec.std()
        return (spec - spec.mean()) / (std if std > _EPS else 1.0)

    if method == "reference_db":
        if reference_db is None:
            raise ValueError("reference_db normalisation needs a frame-level reference; "
                             "run: python src/framing.py --calibrate")
        return spec - reference_db

    raise ValueError(f"unknown normalise method {method!r} "
                     f"(expected zscore, reference_db or none)")


def spectrogram(framed: FramedSegment, n_freq_bins: int = N_FREQ_BINS,
                normalise: str = NORMALISE, seam_bins: int = FRAME_SEAM_BINS,
                dtype=DTYPE) -> np.ndarray:
    """One FramedSegment -> (freq_bins, time_frames, 1) tensor.

    Built from the LINEAR magnitudes on the FramedSegment, so this track applies its own
    normalisation rather than inheriting whatever `segment_stft` used for its dB view.
    """
    n_half = framed.mag_l.shape[1]
    mask = seam_mask(n_half, seam_bins)
    mag = np.concatenate([framed.mag_l, framed.mag_h], axis=1)[:, mask]

    spec = to_db(mag)                                   # (n_frames, n_bins)

    ref = None
    if normalise == "reference_db":
        cal = frame_reference_db(framed.meta["frame_len"], framed.meta["window"])
        ref = 0.5 * (cal["l_floor_db"] + cal["h_floor_db"])
    spec = normalise_spectrogram(spec, normalise, ref)

    spec = downsample_freq(spec, n_freq_bins)            # (n_frames, n_freq_bins)
    return spec.T[..., None].astype(dtype, copy=False)   # (freq, time, 1)


def spectrogram_for_row(row, **kwargs) -> np.ndarray:
    """Manifest row -> tensor, framing the segment on the way."""
    return spectrogram(segment_stft(row), **kwargs)


def tensor_shape(n_freq_bins: int = N_FREQ_BINS, n_frames: int | None = None) -> tuple:
    from src.framing import frame_resolution
    if n_frames is None:
        n_frames = frame_resolution()["n_frames_per_segment"]
    return (n_freq_bins, n_frames, 1)


def open_memmap(path, n_segments: int, n_freq_bins: int = N_FREQ_BINS,
                n_frames: int | None = None, mode: str = "r", dtype=DTYPE):
    """Open the cached tensor stack. Use mode='r' for training reads."""
    shape = (n_segments,) + tensor_shape(n_freq_bins, n_frames)
    return np.lib.format.open_memmap(Path(path), mode=mode, dtype=dtype, shape=shape)
