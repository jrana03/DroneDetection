# Drone RF Detection

Detecting and classifying drones from raw 2.4 GHz RF captures, using the
[DroneRF dataset](https://data.mendeley.com/datasets/f4c2b4n755/1). Two model tracks are
built from the same signal pipeline and compared on identical grouped cross-validation
folds: gradient boosting on hand-built spectral features, and a small 2D CNN on
spectrogram tensors.

**The headline result is that LightGBM wins, and that the presence task is not what it
appears to be.** Both are documented in the results notebooks.

## Pipeline

```
data/raw/**.csv                     43 GB, 227 recordings x 2 receivers
   │  scripts/build_manifest.py
   ▼
data/interim/manifest.csv           22,700 rows, one per 2.5 ms segment
   │  src/splits.py
   ▼
data/interim/splits.csv             5 grouped folds, generated once, never ad hoc
   │  scripts/build_features.py     one pass, both tracks, ~35 min
   ├──────────────────────────────┬──────────────────────────────
   ▼                              ▼
features_tabular.parquet       spectrograms.npy
(22700, 285)                   (22700, 128, 194, 1)  2.25 GB memmap
   │  scripts/train_lightgbm.py            │  scripts/train_cnn.py
   ▼                              ▼
results/baseline_*             results/cnn_*
```

Each segment is framed and transformed **once** (`src/framing.segment_stft`); both feature
tracks read the same `FramedSegment`.

### Signal constants

| quantity | value |
|---|---|
| sample rate | 40 MHz (stated by the dataset, not recorded in the files) |
| samples per CSV | 10,000,000 (250 ms) |
| segment | 100,000 samples = **2.5 ms**, 100 per file |
| frame / hop | 1024 / 512 (50% overlap) → 194 frames, Δf = 39.06 kHz, 25.6 µs per frame |
| bands | `H` / `L` = upper / lower 40 MHz of the 2.4 GHz ISM band, same time window |

**The H and L halves are joined in the frequency domain, never the time domain.** They are
two receivers watching different frequency ranges over the *same* instant; concatenating
their samples would splice two different signals end to end and imply a capture twice as
long as anything that happened. Each half is framed, windowed, and transformed separately,
and the halves are joined per frame after the FFT.

---

## Layout

```
src/                library code: imported, never run directly (except src/splits.py)
  config.py         config.yaml access
  manifest.py       typed manifest loader
  splits.py         grouped folds + assert_no_group_leakage
  io.py             raw segment access, whole-segment spectra
  framing.py        framing, windowing, STFT tensor, frame-level calibration
  features_tabular.py   285 spectral/occupancy/temporal features
  features_spectro.py   spectrogram tensors for the CNN
  augment.py        SpecAugment + noise/gain/shift, train split only
  models.py         LightGBM, three heads, nested Optuna
  cnn.py            2D CNN, grouped CV, nested Optuna
  evaluate.py       mean ± std reporting helpers

scripts/            entry points: argparse plumbing that calls into src/
notebooks/          LightGBM_results · CNN_results
results/            saved scores, reports, importances, predictions
config.yaml         every constant and hyperparameter, one place
```

---

## My Contributions

This project follows the DroneRF paper's dataset and general setup but changes the
methodology in three ways:

* **Recording grouped cross validation** (`GroupKFold`/`StratifiedGroupKFold` on
  `recording_id`), instead of the paper's plain stratified *segment* level splitting, the
  segments from the same continuous recording can no longer land on both sides of a split.
* **Diagnosed the session level confound behind the headline number.** All background
  segments come from one recording session; all drone segments come from nine others.
  Grouped CV alone can't fix a confound at the *class* level and this project proved that
  with a same recording only ablation and documented it rather than reporting the
  inflated figure at face value.
* **Nested Optuna tuning**: hyperparameter search runs *inside* each outer fold's training
  data only, so the held out fold never leaks into model selection. The paper used fixed
  architectures with no tuning.

## Data

DroneRF: Allahham, M. S., Al-Sa'd, M. F., Al-Ali, A., Mohamed, A., Khattab, T., &
Erbad, A. (2019). *DroneRF dataset: A dataset of drones for RF-based detection,
classification, and identification.* Data in Brief.
Not redistributed here — download it into `data/raw/`.
