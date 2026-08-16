"""Spectrogram augmentation for the CNN. Train split only - never validation or test.

At this data size (227 recordings, and only 18-41 per class) augmentation does more for
generalisation than architecture does. The transforms here are the ones that correspond to
something physically plausible for an RF capture:

    additive noise      a weaker signal / a more distant drone / a noisier receiver
    gain + contrast     a different receiver gain setting
    frequency masking   a notch, an interferer, a band the receiver did not see cleanly
    time masking        a dropout in the capture
    circular time shift the segment boundary is arbitrary - the 2.5 ms window could have
                        started anywhere

NO PITCH / FREQUENCY SHIFT. In audio SpecAugment a frequency shift is harmless because
pitch is relative, but here the frequency axis is absolute: bin k is a real place in the
2.4 GHz band, and drone control channels sit at particular frequencies. Shifting the
frequency axis would move a WiFi channel to where no WiFi channel exists and teach the
model that carrier position does not matter, which is the opposite of true.

A caveat about units, since it changes what these knobs mean:

    The cached tensors are per-spectrogram z-scored log-magnitude (features_spectro
    normalise: zscore), so they are dimensionless, mean 0, std 1 - not dB.

    * "Additive noise at varied SNR" is therefore applied in the LOG domain, where true
      noise addition is not exactly linear. It is a reasonable perturbation, not a
      physically exact re-simulation of a lower-SNR capture. Doing that properly means
      augmenting the linear magnitude before the log, which would mean regenerating
      tensors per epoch rather than reading the cache.
    * A constant GAIN offset is close to a no-op: per-spectrogram z-scoring has already
      removed any constant offset, and the model sees the tensor after that normalisation.
      Contrast scaling (multiplying the normalised tensor) is the part that actually
      changes what the model sees. Both are provided; expect the offset to do little.

Everything operates on (freq, time, 1) float32 arrays, matching the cached tensor layout.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402

_CFG = load_config()
_AUG = _CFG.get("cnn", {}).get("augment", {})


@dataclass
class AugmentConfig:
    """Probabilities and ranges for each transform. Set a probability to 0 to disable."""
    noise_prob: float = 0.5
    noise_snr_db: tuple[float, float] = (5.0, 30.0)

    gain_prob: float = 0.3
    gain_offset: tuple[float, float] = (-0.3, 0.3)      # in units of the tensor's own std
    contrast_prob: float = 0.3
    contrast_scale: tuple[float, float] = (0.8, 1.25)

    freq_mask_prob: float = 0.5
    freq_mask_max: int = 16                             # bins, of 128
    freq_mask_count: int = 2

    time_mask_prob: float = 0.5
    time_mask_max: int = 24                             # frames, of 194
    time_mask_count: int = 2

    time_shift_prob: float = 0.5                        # circular, always full-range

    @classmethod
    def from_config(cls, overrides: dict | None = None) -> "AugmentConfig":
        cfg = {**_AUG, **(overrides or {})}
        fields = {f: cfg[f] for f in cls.__dataclass_fields__ if f in cfg}
        for k in ("noise_snr_db", "gain_offset", "contrast_scale"):
            if k in fields:
                fields[k] = tuple(fields[k])
        return cls(**fields)


# --------------------------------------------------------------------------------------
# individual transforms
# --------------------------------------------------------------------------------------

def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise at a target SNR relative to the tensor's own variance."""
    signal_power = float(np.var(x))
    if signal_power <= 0:
        return x
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    return x + rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype(x.dtype)


def apply_gain(x: np.ndarray, offset: float) -> np.ndarray:
    """Constant offset, in units of the tensor's std. Largely neutralised by z-scoring."""
    return x + np.float32(offset * float(np.std(x)))


def apply_contrast(x: np.ndarray, scale: float) -> np.ndarray:
    """Scale deviations about the mean - the part of 'gain' that survives normalisation."""
    m = float(np.mean(x))
    return ((x - m) * np.float32(scale) + m).astype(x.dtype)


def freq_mask(x: np.ndarray, max_width: int, count: int, rng: np.random.Generator,
              fill: float = 0.0) -> np.ndarray:
    """SpecAugment frequency masking: zero out contiguous bands of the frequency axis."""
    x = x.copy()
    n_freq = x.shape[0]
    for _ in range(count):
        w = int(rng.integers(0, max_width + 1))
        if w == 0 or w >= n_freq:
            continue
        start = int(rng.integers(0, n_freq - w))
        x[start:start + w] = fill
    return x


def time_mask(x: np.ndarray, max_width: int, count: int, rng: np.random.Generator,
              fill: float = 0.0) -> np.ndarray:
    """SpecAugment time masking: zero out contiguous spans of frames."""
    x = x.copy()
    n_time = x.shape[1]
    for _ in range(count):
        w = int(rng.integers(0, max_width + 1))
        if w == 0 or w >= n_time:
            continue
        start = int(rng.integers(0, n_time - w))
        x[:, start:start + w] = fill
    return x


def circular_time_shift(x: np.ndarray, shift: int) -> np.ndarray:
    """Roll along time. Valid because the 2.5 ms segment boundary is arbitrary."""
    return np.roll(x, shift, axis=1)


# --------------------------------------------------------------------------------------
# the pipeline
# --------------------------------------------------------------------------------------

def augment(x: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Apply the configured transforms to one (freq, time, 1) spectrogram.

    Order is deliberate: level changes and noise first (they model the capture), then
    masking (which models missing data), then the time shift (which is a relabelling of
    where the window starts and should not interact with mask positions).
    """
    out = np.asarray(x, dtype=np.float32)

    if cfg.noise_prob and rng.random() < cfg.noise_prob:
        out = add_noise(out, float(rng.uniform(*cfg.noise_snr_db)), rng)

    if cfg.gain_prob and rng.random() < cfg.gain_prob:
        out = apply_gain(out, float(rng.uniform(*cfg.gain_offset)))

    if cfg.contrast_prob and rng.random() < cfg.contrast_prob:
        out = apply_contrast(out, float(rng.uniform(*cfg.contrast_scale)))

    if cfg.freq_mask_prob and rng.random() < cfg.freq_mask_prob:
        out = freq_mask(out, cfg.freq_mask_max, cfg.freq_mask_count, rng)

    if cfg.time_mask_prob and rng.random() < cfg.time_mask_prob:
        out = time_mask(out, cfg.time_mask_max, cfg.time_mask_count, rng)

    if cfg.time_shift_prob and rng.random() < cfg.time_shift_prob:
        out = circular_time_shift(out, int(rng.integers(0, out.shape[1])))

    return out
