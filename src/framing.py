"""Framing and the STFT tensor: the CNN's input, and the shared array the tabular track reuses.

Pipeline, in order:

    load_segment(row)         raw time-domain samples, per half        (src.io)
      |
      +-- frame_signal(l)  -> (n_frames, frame_len)   Hann applied ONCE, here
      +-- frame_signal(h)  -> (n_frames, frame_len)
      |
      +-- rfft per frame   -> (n_frames, frame_len//2 + 1) log-magnitude, per half
      |
      +-- normalise each half
      |
      +-- join per frame   -> (n_frames, n_joined_bins)   <- the STFT tensor
                                                             frequency axis, seam dropped

The halves are framed and transformed *separately* and joined *per frame*, after the FFT.
Same reason as step 4: L and H cover different frequency ranges over the same time window,
so the only meaningful concatenation is along frequency, never along time.

FRAME ONCE. `segment_stft()` returns a FramedSegment carrying both the framed time-domain
arrays and the spectra derived from them, so the spectrogram track (CNN) and the tabular
track (per-frame amplitude statistics) consume the same framed array instead of each
framing the signal themselves.

Resolution trade-off, worth being explicit about:

    df = fs / N          at 40 MSps, N=1024 -> 39.06 kHz per bin
    frame duration = N / fs                 -> 25.6 us
    hop = N//2 (50% overlap)                -> a new frame every 12.8 us
    100,000-sample segment                  -> 194 frames

    39 kHz bins resolve WiFi-scale occupancy and burst structure. They cannot resolve
    anything narrowband - a carrier, a tone, fine harmonic structure all land inside one
    bin. The features this supports are about *when the band is occupied and how widely*,
    not about fine spectral detail. Raising N buys frequency resolution at the cost of
    time resolution and frame count; the burst structure is the signal here, so short
    frames are the right side of that trade.

Normalisation scope matters as much as method:

    scope='segment'  one statistic for the whole segment's spectrogram (default).
                     Preserves contrast *between* frames - which frame is loud is exactly
                     what the CNN should see.
    scope='frame'    per-frame statistics. Normalises every frame to look alike and
                     destroys the burst structure. Almost never what you want here.
    reference_db     a fixed constant; scope is irrelevant. Needs calibration at THIS
                     frame length - see `frame_reference_db()`, the dB floor depends on N.

Usage:

    from src.framing import segment_stft
    fs = segment_stft(row)
    fs.stft          # (n_frames, n_bins) float32 - the CNN input
    fs.frames_l      # (n_frames, frame_len) - raw framed samples for the tabular track
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import get_window

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import config_path, load_config, project_path, project_root_relative  # noqa: E402
from src.io import (  # noqa: E402
    FS,
    SEGMENT_LEN,
    NORMALISE_METHODS,
    joined_freqs_hz,
    load_segment,
    read_segment_samples,
    seam_mask,
)

_CFG = load_config()
_FR = _CFG.get("framing", {})

FRAME_LEN = int(_FR.get("frame_len", 1024))
HOP = int(_FR.get("hop", FRAME_LEN // 2))          # 50% overlap
WINDOW = str(_FR.get("window", "hann"))
NORMALISE = str(_FR.get("normalise", "reference_db"))
NORM_SCOPE = str(_FR.get("norm_scope", "segment"))
FRAME_SEAM_BINS = int(_FR.get("seam_bins", 2))
DTYPE = np.dtype(_FR.get("dtype", "float32"))

NORM_SCOPES = ("segment", "frame", "none")
CALIBRATION_PATH = project_path("data", "interim", "frame_calibration.json")

_EPS = 1e-12


# --------------------------------------------------------------------------------------
# framing
# --------------------------------------------------------------------------------------

def window_values(name: str = WINDOW, frame_len: int = FRAME_LEN) -> np.ndarray:
    """Periodic (fftbins=True) window - the correct choice for an overlapping STFT."""
    return get_window(name, frame_len, fftbins=True).astype(np.float64)


def n_frames_for(n_samples: int = SEGMENT_LEN, frame_len: int = FRAME_LEN,
                 hop: int = HOP) -> int:
    if n_samples < frame_len:
        return 0
    return 1 + (n_samples - frame_len) // hop


def frame_signal(x: np.ndarray, frame_len: int = FRAME_LEN, hop: int = HOP,
                 window: str | np.ndarray | None = WINDOW,
                 return_raw: bool = False):
    """Cut `x` into overlapping frames and apply the window. The window is applied HERE.

    x           1-D time-domain signal (one half's segment)
    frame_len   samples per frame
    hop         samples between frame starts; frame_len//2 gives 50% overlap
    window      window name, an explicit array, or None for no window
    return_raw  also return the unwindowed frames (a zero-copy view of x)

    Returns (n_frames, frame_len) windowed frames, or (windowed, raw) if return_raw.

    The raw frames are a strided *view*, so asking for them costs nothing. Use them for
    amplitude statistics (RMS, kurtosis): a Hann window attenuates the frame edges, which
    is right for the transform but biases time-domain moments.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = n_frames_for(x.size, frame_len, hop)
    if n == 0:
        raise ValueError(f"signal of {x.size} samples is shorter than one {frame_len}-sample frame")

    raw = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]
    if n != raw.shape[0]:
        raw = raw[:n]

    if window is None:
        windowed = raw.copy()
    else:
        w = window if isinstance(window, np.ndarray) else window_values(window, frame_len)
        if w.size != frame_len:
            raise ValueError(f"window length {w.size} != frame_len {frame_len}")
        windowed = raw * w        # broadcasts over frames; this is the copy

    return (windowed, raw) if return_raw else windowed


def frame_times_s(n_frames: int, frame_len: int = FRAME_LEN, hop: int = HOP,
                  fs: float = FS) -> np.ndarray:
    """Centre time of each frame, in seconds from the start of the segment."""
    return (np.arange(n_frames) * hop + frame_len / 2.0) / fs


def frame_resolution(frame_len: int = FRAME_LEN, hop: int = HOP, fs: float = FS) -> dict:
    """The numbers behind the resolution trade-off, for the record."""
    return {
        "frame_len": frame_len,
        "hop": hop,
        "overlap": 1.0 - hop / frame_len,
        "df_hz": fs / frame_len,
        "frame_duration_s": frame_len / fs,
        "hop_duration_s": hop / fs,
        "n_bins": frame_len // 2 + 1,
        "n_frames_per_segment": n_frames_for(SEGMENT_LEN, frame_len, hop),
    }


# --------------------------------------------------------------------------------------
# spectra
# --------------------------------------------------------------------------------------

def frame_magnitudes(frames: np.ndarray) -> np.ndarray:
    """LINEAR magnitude spectrum of every frame. (n_frames, frame_len) -> (n_frames, n_bins).

    Linear, not dB, because the spectral-shape features in src/features_tabular.py are
    defined on a magnitude spectrum: a centroid weights frequencies by magnitude, entropy
    needs a normalisable non-negative distribution, and flatness is a ratio of means.
    Feeding dB into any of those is meaningless - dB values go negative and the weighting
    is no longer proportional to energy.
    """
    return np.abs(np.fft.rfft(frames, axis=-1))


def to_db(mag: np.ndarray) -> np.ndarray:
    """Linear magnitude -> dB."""
    return 20.0 * np.log10(mag + _EPS)


def frame_spectra_db(frames: np.ndarray) -> np.ndarray:
    """Log-magnitude spectrum of every frame. (n_frames, frame_len) -> (n_frames, n_bins)."""
    return to_db(frame_magnitudes(frames))


def normalise_spectra(spec: np.ndarray, method: str = NORMALISE,
                      scope: str = NORM_SCOPE, reference_db: float | None = None) -> np.ndarray:
    """Normalise one half's spectrogram. See the module docstring on scope.

    scope='segment' uses one statistic over the whole (n_frames, n_bins) block;
    scope='frame' computes it per frame, which flattens the burst structure.
    reference_db ignores scope - the constant is fixed.
    """
    if method not in NORMALISE_METHODS:
        raise ValueError(f"unknown normalise method {method!r}, expected one of {NORMALISE_METHODS}")
    if scope not in NORM_SCOPES:
        raise ValueError(f"unknown norm scope {scope!r}, expected one of {NORM_SCOPES}")

    if method == "none" or scope == "none":
        return spec.astype(np.float64, copy=True)

    if method == "reference_db":
        if reference_db is None:
            raise ValueError(
                "method='reference_db' needs a frame-length-specific reference. The dB "
                "floor scales with FFT length, so config.yaml's segment-level calibration "
                "does NOT apply here. Run: python src/framing.py --calibrate"
            )
        return spec - reference_db

    axis = 1 if scope == "frame" else None
    keep = scope == "frame"

    if method == "robust_z":
        centre = np.median(spec, axis=axis, keepdims=keep)
        mad = np.median(np.abs(spec - centre), axis=axis, keepdims=keep)
        scale = 1.4826 * mad
        scale = np.where(scale > _EPS, scale, 1.0) if keep else (scale if scale > _EPS else 1.0)
        return (spec - centre) / scale

    if method == "zscore":
        centre = spec.mean(axis=axis, keepdims=keep)
        scale = spec.std(axis=axis, keepdims=keep)
        scale = np.where(scale > _EPS, scale, 1.0) if keep else (scale if scale > _EPS else 1.0)
        return (spec - centre) / scale

    if method == "median_db":
        return spec - np.median(spec, axis=axis, keepdims=keep)

    raise ValueError(f"unhandled normalise method {method!r}")


def join_frame_spectra(spec_l: np.ndarray, spec_h: np.ndarray,
                       seam_bins: int = FRAME_SEAM_BINS, seam_policy: str = "drop"):
    """Join two spectrograms along FREQUENCY, per frame. L first (lower band), then H.

    spec_l, spec_h  (n_frames, n_bins) each
    Returns (stft, freqs_hz, keep_mask); stft is (n_frames, n_joined_bins).
    """
    if spec_l.shape != spec_h.shape:
        raise ValueError(f"halves differ in shape: L {spec_l.shape}, H {spec_h.shape}")
    if seam_policy not in ("drop", "flag", "none"):
        raise ValueError(f"unknown seam_policy {seam_policy!r}, expected drop/flag/none")

    n_half = spec_l.shape[1]
    stft = np.concatenate([spec_l, spec_h], axis=1)
    freqs = joined_freqs_hz(n_half)
    mask = seam_mask(n_half, seam_bins if seam_policy != "none" else 0)

    if seam_policy == "drop":
        return stft[:, mask], freqs[mask], mask
    return stft, freqs, mask


# --------------------------------------------------------------------------------------
# the entry point
# --------------------------------------------------------------------------------------

@dataclass
class FramedSegment:
    """One segment, framed once. Both feature tracks read from this.

    frames_l/frames_h   (n_frames, frame_len) RAW framed samples (unwindowed view)
                        -> the tabular track: per-frame RMS, kurtosis, occupancy
    mag_l/mag_h         (n_frames, n_bins) LINEAR magnitude, unnormalised
                        -> the tabular track: centroid, entropy, flatness, band energies
    stft                (n_frames, n_joined_bins) normalised log-magnitude, seam handled
                        -> the CNN

    Both tracks read from this one object, so the signal is framed and transformed once.
    """
    frames_l: np.ndarray
    frames_h: np.ndarray
    mag_l: np.ndarray
    mag_h: np.ndarray
    stft: np.ndarray
    freqs_hz: np.ndarray
    times_s: np.ndarray
    keep_mask: np.ndarray
    n_half_bins: int
    meta: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return self.stft.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        return self.stft.shape


def segment_stft(row, frame_len: int = FRAME_LEN, hop: int = HOP, window: str = WINDOW,
                 normalise: str = NORMALISE, norm_scope: str = NORM_SCOPE,
                 seam_bins: int = FRAME_SEAM_BINS, seam_policy: str = "drop",
                 dtype=DTYPE, samples=None) -> FramedSegment:
    """One manifest row -> the STFT tensor, framing the signal exactly once.

    row       manifest row (path_h, path_l, segment_idx); ignored if `samples` is given
    samples   optional (l, h) time-domain arrays, to avoid re-reading the files

    Returns FramedSegment. `.stft` is the CNN input; `.frames_l` / `.frames_h` are the
    same framed arrays the tabular track should use rather than framing again.
    """
    l, h = load_segment(row) if samples is None else samples

    w = window_values(window, frame_len)
    win_l, raw_l = frame_signal(l, frame_len, hop, w, return_raw=True)
    win_h, raw_h = frame_signal(h, frame_len, hop, w, return_raw=True)

    # one FFT per half; both tracks derive from these magnitudes
    mag_l = frame_magnitudes(win_l)
    mag_h = frame_magnitudes(win_h)
    spec_l = to_db(mag_l)
    spec_h = to_db(mag_h)

    ref_l = ref_h = None
    if normalise == "reference_db":
        ref = frame_reference_db(frame_len, window)
        ref_l, ref_h = ref["l_floor_db"], ref["h_floor_db"]
    spec_l = normalise_spectra(spec_l, normalise, norm_scope, ref_l)
    spec_h = normalise_spectra(spec_h, normalise, norm_scope, ref_h)

    stft, freqs, mask = join_frame_spectra(spec_l, spec_h, seam_bins, seam_policy)

    meta = frame_resolution(frame_len, hop)
    meta.update(window=window, normalise=normalise, norm_scope=norm_scope,
                seam_bins=seam_bins, seam_policy=seam_policy)
    if hasattr(row, "get"):
        meta.update(recording_id=row.get("recording_id"), segment_idx=row.get("segment_idx"))

    return FramedSegment(
        frames_l=raw_l,
        frames_h=raw_h,
        mag_l=mag_l,
        mag_h=mag_h,
        stft=stft.astype(dtype, copy=False),
        freqs_hz=freqs,
        times_s=frame_times_s(stft.shape[0], frame_len, hop),
        keep_mask=mask,
        n_half_bins=spec_l.shape[1],
        meta=meta,
    )


# --------------------------------------------------------------------------------------
# frame-length-specific calibration for reference_db
# --------------------------------------------------------------------------------------

def _calibration_key(frame_len: int, window: str) -> str:
    return f"{window}_{frame_len}"


def load_frame_calibration(path: Path | None = None) -> dict:
    path = Path(path) if path is not None else CALIBRATION_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def frame_reference_db(frame_len: int = FRAME_LEN, window: str = WINDOW) -> dict:
    """Per-band noise floor AT THIS FRAME LENGTH.

    The dB floor of an rFFT scales with the transform length (roughly 10*log10(N)), so
    the constants in config.yaml - measured on the 100,000-point whole-segment transform -
    are wrong by ~20 dB for a 1024-point frame. This reads the frame-level calibration
    written by `python src/framing.py --calibrate`.
    """
    cal = load_frame_calibration()
    key = _calibration_key(frame_len, window)
    if key not in cal:
        raise FileNotFoundError(
            f"no frame calibration for {key} in {project_root_relative(CALIBRATION_PATH)}. "
            f"The dB floor depends on frame length, so config.yaml's segment-level "
            f"calibration does not transfer. Run: python src/framing.py --calibrate"
        )
    return cal[key]


def calibrate(frame_len: int = FRAME_LEN, hop: int = HOP, window: str = WINDOW,
              recordings: list[str] | None = None, segments_per_recording: int = 5) -> dict:
    """Measure the per-band frame-level noise floor on no-drone data.

    Uses the median of the unnormalised log-magnitude over every frame and bin of the
    sampled background segments - the same definition as the segment-level calibration in
    notebook 01, just at this frame length.
    """
    from src.manifest import load_manifest

    manifest = load_manifest()
    if recordings is None:
        recordings = ["00000_0", "00000_20", "00000_40"]

    probe = np.linspace(0, 99, segments_per_recording, dtype=int)
    w = window_values(window, frame_len)
    floors = {"L": [], "H": []}

    for rec in recordings:
        rows = manifest[manifest.recording_id == rec]
        if rows.empty:
            raise ValueError(f"recording {rec} not in the manifest")
        r = rows.iloc[0]
        if int(r.y_presence) != 0:
            raise ValueError(f"{rec} is not a no-drone recording (y_presence={r.y_presence})")

        for band, path in (("L", r.path_l), ("H", r.path_h)):
            for seg_idx in probe:
                x = read_segment_samples(path, int(seg_idx))
                spec = frame_spectra_db(frame_signal(x, frame_len, hop, w))
                floors[band].append(float(np.median(spec)))
        print(f"  {rec}: L {np.mean(floors['L'][-len(probe):]):.2f} dB   "
              f"H {np.mean(floors['H'][-len(probe):]):.2f} dB")

    l = np.array(floors["L"])
    h = np.array(floors["H"])
    return {
        "frame_len": frame_len,
        "hop": hop,
        "window": window,
        "l_floor_db": float(l.mean()),
        "h_floor_db": float(h.mean()),
        "l_floor_std": float(l.std()),
        "h_floor_std": float(h.std()),
        "h_minus_l_db": float(h.mean() - l.mean()),
        "recordings": list(recordings),
        "segments_per_recording": int(segments_per_recording),
        "n_measurements_per_band": int(l.size),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Framing utilities and frame-level calibration.")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure the frame-level noise floor on no-drone data and save it")
    ap.add_argument("--frame-len", type=int, default=FRAME_LEN)
    ap.add_argument("--hop", type=int, default=None, help="default: frame_len // 2")
    ap.add_argument("--window", default=WINDOW)
    ap.add_argument("--segments", type=int, default=5, help="segments per recording to probe")
    args = ap.parse_args()

    hop = args.hop if args.hop is not None else args.frame_len // 2
    res = frame_resolution(args.frame_len, hop)

    print(f"frame_len {res['frame_len']}  hop {res['hop']}  overlap {res['overlap']:.0%}"
          f"  window {args.window}")
    print(f"  df               {res['df_hz']/1e3:.2f} kHz per bin")
    print(f"  frame duration   {res['frame_duration_s']*1e6:.2f} us")
    print(f"  new frame every  {res['hop_duration_s']*1e6:.2f} us")
    print(f"  bins per half    {res['n_bins']:,}")
    print(f"  frames/segment   {res['n_frames_per_segment']:,}")

    if not args.calibrate:
        cal = load_frame_calibration()
        key = _calibration_key(args.frame_len, args.window)
        print(f"\ncalibration for {key}: "
              f"{'present' if key in cal else 'MISSING - run with --calibrate'}")
        return 0

    print(f"\nmeasuring frame-level noise floor on no-drone data...")
    entry = calibrate(args.frame_len, hop, args.window, segments_per_recording=args.segments)

    cal = load_frame_calibration()
    cal[_calibration_key(args.frame_len, args.window)] = entry
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    print(f"\n  L floor {entry['l_floor_db']:.2f} +- {entry['l_floor_std']:.2f} dB")
    print(f"  H floor {entry['h_floor_db']:.2f} +- {entry['h_floor_std']:.2f} dB")
    print(f"  H - L   {entry['h_minus_l_db']:+.2f} dB")
    print(f"\nwrote {project_root_relative(CALIBRATION_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
