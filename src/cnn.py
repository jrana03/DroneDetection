"""Track B - a small 2D CNN over the cached spectrogram tensors.

Architecture: 4 blocks of (conv3x3 -> BatchNorm -> ReLU -> maxpool2x2), 16/32/64/128
channels, global average pooling, dropout, one dense layer. About 100k parameters at the
default width - comfortably under the 500k ceiling, and deliberately so: 227 recordings
is not enough data to fit a large network, and the fold-to-fold variance of the baseline
(+/- 0.02 macro F1) is already the size of the differences worth detecting.

    (1, 128, 194) -> 16 -> 32 -> 64 -> 128 -> GAP -> dropout -> dense -> logits
                     /2    /4    /8    /16

THE COMPARISON IS ONLY HONEST IF THE SPLITS MATCH. This module reads the same
data/interim/splits.csv the baseline used, defines its tasks with the same
`src.models.Head` objects, and reports the same metric (macro F1, mean +/- std over the
five grouped folds). Early stopping uses a grouped validation split carved out of each
fold's TRAINING recordings - never the test fold, and never a random split, which would
put segments from one recording on both sides.

Optuna tuning is nested by default, matching the baseline: the search runs inside each
outer fold's training data. That costs n_folds x n_trials trainings (50 at the defaults),
so `--tune-mode single` is provided to tune once on fold 0's training data and reuse those
hyperparameters everywhere. Single mode is cheaper and slightly optimistic - the tuning
data overlaps other folds' test recordings - and is labelled as such in the output.

Requires torch. Run it in the GPU container:  .\\train_gpu_headless.ps1 scripts/train_cnn.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.augment import AugmentConfig, augment  # noqa: E402
from src.config import load_config, project_path  # noqa: E402
from src.models import Head, default_heads  # noqa: E402
from src.splits import assert_no_group_leakage  # noqa: E402

_CFG = load_config()
_CNN = _CFG.get("cnn", {})

SEED = int(_CFG.get("splits", {}).get("seed", 42))
SPECTRO_PATH = project_path("data", "processed", "spectrograms.npy")
INDEX_PATH = project_path("data", "processed", "spectrograms_index.parquet")
RESULTS = project_path("results")

CHANNELS = tuple(_CNN.get("channels", (16, 32, 64, 128)))
DROPOUT = float(_CNN.get("dropout", 0.3))
BATCH_SIZE = int(_CNN.get("batch_size", 64))
EPOCHS = int(_CNN.get("epochs", 60))
PATIENCE = int(_CNN.get("patience", 8))
LR = float(_CNN.get("lr", 1e-3))
WEIGHT_DECAY = float(_CNN.get("weight_decay", 1e-4))
VAL_FRACTION = float(_CNN.get("val_fraction", 0.2))
N_TRIALS = int(_CNN.get("n_trials", 10))
NUM_WORKERS = int(_CNN.get("num_workers", 0 if sys.platform == "win32" else 4))


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------

def load_index(path: Path | None = None) -> pd.DataFrame:
    """Row i of this table describes row i of the spectrogram memmap."""
    path = Path(path) if path is not None else INDEX_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"spectrogram index not found at {path} - run: python scripts/build_features.py")
    df = pd.read_parquet(path)
    if "fold" not in df.columns:
        raise ValueError("spectrogram index has no fold column - rebuild features after "
                         "generating data/interim/splits.csv")
    return df


def open_tensors(path: Path | None = None) -> np.ndarray:
    """Memmap the (n_segments, freq, time, 1) stack. Never loaded into RAM in full."""
    path = Path(path) if path is not None else SPECTRO_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"spectrogram stack not found at {path} - run: python scripts/build_features.py")
    return np.load(path, mmap_mode="r")


def head_rows(index: pd.DataFrame, head: Head) -> pd.DataFrame:
    """Rows for one task, keeping the POSITIONAL row id into the memmap.

    Head.select() resets the index, which would lose the mapping back to the tensor stack,
    so the position is captured in a column first.
    """
    idx = index.copy()
    idx["row"] = np.arange(len(idx))
    return head.select(idx)


class SpectrogramDataset(Dataset):
    """Memmap-backed spectrograms, augmented on the fly for the training split only."""

    def __init__(self, tensors: np.ndarray, rows: np.ndarray, labels: np.ndarray,
                 aug: AugmentConfig | None = None, seed: int = SEED):
        self.tensors = tensors
        self.rows = np.asarray(rows)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.aug = aug
        self.seed = seed
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return self.rows.size

    def _rng_for_worker(self) -> np.random.Generator:
        # one generator per worker process, seeded distinctly so workers do not draw
        # identical augmentation streams
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(self.seed + 1000 * wid)
        return self._rng

    def __getitem__(self, i: int):
        x = np.asarray(self.tensors[self.rows[i]], dtype=np.float32)   # (freq, time, 1)
        if self.aug is not None:
            x = augment(x, self.aug, self._rng_for_worker())
        x = np.transpose(x, (2, 0, 1))                                 # -> (1, freq, time)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.labels[i])


def grouped_validation_split(rows: pd.DataFrame, target: str, val_fraction: float = VAL_FRACTION,
                             seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into (train, val) without splitting a recording.

    Early stopping needs a validation set that behaves like unseen data. A random split
    would put 2.5 ms slices of the same capture on both sides and the validation loss
    would stop meaning anything.
    """
    n_splits = max(2, int(round(1.0 / max(val_fraction, 1e-6))))
    n_groups = rows.recording_id.nunique()
    n_splits = min(n_splits, n_groups)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(iter(splitter.split(rows, rows[target], rows.recording_id)))
    return tr_idx, va_idx


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------

class DroneCNN(nn.Module):
    """conv -> BN -> ReLU -> pool, x4; global average pool; dropout; dense."""

    def __init__(self, n_classes: int, channels=CHANNELS, dropout: float = DROPOUT,
                 in_channels: int = 1):
        super().__init__()
        blocks = []
        c_in = in_channels
        for c_out in channels:
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)          # global average pool
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = EPOCHS
    patience: int = PATIENCE
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    batch_size: int = BATCH_SIZE
    dropout: float = DROPOUT
    channels: tuple = CHANNELS
    label_smoothing: float = 0.0

    def with_(self, **kw) -> "TrainConfig":
        return TrainConfig(**{**self.__dict__, **kw})


def _class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights - the counterpart of the baseline's class_weight='balanced'."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, dev: torch.device):
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        logits = model(xb.to(dev, non_blocking=True))
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(yb.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def train_one_fold(tensors, train_rows: pd.DataFrame, test_rows: pd.DataFrame,
                   target: str, classes: list, cfg: TrainConfig,
                   aug: AugmentConfig | None = None, seed: int = SEED,
                   verbose: bool = True) -> dict:
    """Fit on train_rows (minus a grouped validation slice), early stop, predict test_rows."""
    set_seed(seed)
    dev = device()
    class_to_idx = {c: i for i, c in enumerate(classes)}

    tr_i, va_i = grouped_validation_split(train_rows, target, seed=seed)
    tr, va = train_rows.iloc[tr_i], train_rows.iloc[va_i]
    assert_no_group_leakage(tr, va, context=f"{target} inner validation")
    assert_no_group_leakage(tr, test_rows, context=f"{target} train/test")
    assert_no_group_leakage(va, test_rows, context=f"{target} val/test")

    def make_loader(rows, augment_cfg, shuffle):
        ds = SpectrogramDataset(tensors, rows.row.to_numpy(),
                                rows[target].map(class_to_idx).to_numpy(),
                                aug=augment_cfg, seed=seed)
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=NUM_WORKERS, pin_memory=(dev.type == "cuda"),
                          drop_last=False)

    train_loader = make_loader(tr, aug, True)          # augmentation: TRAIN ONLY
    val_loader = make_loader(va, None, False)
    test_loader = make_loader(test_rows, None, False)

    model = DroneCNN(len(classes), cfg.channels, cfg.dropout).to(dev)
    weights = _class_weights(tr[target].map(class_to_idx).to_numpy(), len(classes)).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg.epochs)

    best_f1, best_state, best_epoch, stale = -1.0, None, -1, 0
    history = []

    for epoch in range(cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            total += float(loss) * xb.size(0)
            n += xb.size(0)
        scheduler.step()

        y_true, y_pred = _evaluate(model, val_loader, dev)
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_macro_f1": val_f1})

        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                if verbose:
                    print(f"      early stop at epoch {epoch} "
                          f"(best {best_f1:.4f} @ {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true, y_pred = _evaluate(model, test_loader, dev)
    # Map indices back to class values by indexing an array of the classes, NOT by
    # building an object array. np.array([...], dtype=object) gives dtype=object, and
    # sklearn's type_of_target reports object arrays whose elements are not strings as
    # "unknown", which precision_recall_fscore_support then rejects. Indexing preserves
    # the natural dtype: int64 for presence/mode, unicode for model.
    class_values = np.asarray(classes)
    return {
        "y_true": class_values[y_true],
        "y_pred": class_values[y_pred],
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_accuracy": float((y_true == y_pred).mean()),
        "val_macro_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "history": history,
        "n_params": count_parameters(model),
    }


# --------------------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------------------

@dataclass
class CNNResult:
    head: Head
    classes: list
    fold_macro_f1: list = field(default_factory=list)
    fold_accuracy: list = field(default_factory=list)
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    params: dict = field(default_factory=dict)
    n_params: int = 0
    n_rows: int = 0
    folds: list = field(default_factory=list)

    @property
    def macro_f1(self) -> tuple[float, float]:
        a = np.array(self.fold_macro_f1)
        return float(a.mean()), float(a.std())

    def report(self) -> pd.DataFrame:
        p, r, f, s = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.classes, zero_division=0)
        return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s},
                            index=[str(c) for c in self.classes])

    def confusion(self, normalize: str | None = None) -> pd.DataFrame:
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.classes, normalize=normalize)
        names = [str(c) for c in self.classes]
        return pd.DataFrame(cm, index=[f"true {n}" for n in names],
                            columns=[f"pred {n}" for n in names])


def cross_validate_cnn(head: Head, index: pd.DataFrame | None = None, tensors=None,
                       cfg: TrainConfig | None = None, aug: AugmentConfig | None = None,
                       verbose: bool = True) -> CNNResult:
    """Grouped CV over the saved folds - the same folds the baseline used."""
    index = load_index() if index is None else index
    tensors = open_tensors() if tensors is None else tensors
    cfg = cfg or TrainConfig()
    aug = aug if aug is not None else AugmentConfig.from_config()

    rows = head_rows(index, head)
    classes = sorted(rows[head.target].unique())
    result = CNNResult(head=head, classes=classes, n_rows=len(rows),
                       params=dict(cfg.__dict__))

    if verbose:
        print(f"\n{head.name}: {len(rows):,} rows, {len(classes)} classes {classes}")

    oof_true, oof_pred = [], []
    for fold in sorted(rows.fold.unique()):
        train_rows = rows[rows.fold != fold]
        test_rows = rows[rows.fold == fold]
        if train_rows.empty or test_rows.empty:
            continue

        t0 = time.time()
        out = train_one_fold(tensors, train_rows, test_rows, head.target, classes,
                             cfg, aug, verbose=verbose)
        result.fold_macro_f1.append(out["test_macro_f1"])
        result.fold_accuracy.append(out["test_accuracy"])
        result.n_params = out["n_params"]
        result.folds.append({k: out[k] for k in
                             ("test_macro_f1", "val_macro_f1", "best_epoch", "epochs_run")})
        oof_true.append(out["y_true"])
        oof_pred.append(out["y_pred"])

        if verbose:
            print(f"    fold {fold}: test macro F1 {out['test_macro_f1']:.4f}  "
                  f"(val {out['val_macro_f1']:.4f}, best epoch {out['best_epoch']}, "
                  f"{time.time() - t0:.0f}s)")

    result.y_true = np.concatenate(oof_true)
    result.y_pred = np.concatenate(oof_pred)

    if verbose:
        m, s = result.macro_f1
        print(f"  MACRO F1 {m:.4f} +/- {s:.4f}   ({result.n_params:,} params)")
    return result


# --------------------------------------------------------------------------------------
# Optuna
# --------------------------------------------------------------------------------------

def _suggest(trial) -> dict:
    width = trial.suggest_categorical("width", ["16-32-64-128", "24-48-96-192", "8-16-32-64"])
    return {
        "channels": tuple(int(c) for c in width.split("-")),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.1, 0.6),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15),
    }


def _suggest_aug(trial) -> dict:
    return {
        "noise_prob": trial.suggest_float("noise_prob", 0.0, 0.8),
        "freq_mask_max": trial.suggest_int("freq_mask_max", 4, 32),
        "time_mask_max": trial.suggest_int("time_mask_max", 4, 48),
        "time_shift_prob": trial.suggest_float("time_shift_prob", 0.0, 1.0),
    }


def tune_head(head: Head, index: pd.DataFrame | None = None, tensors=None,
              n_trials: int = N_TRIALS, tune_fold: int = 0, epochs: int | None = None,
              seed: int = SEED, verbose: bool = True) -> tuple[dict, dict, float]:
    """Search hyperparameters on ONE outer fold's TRAINING data.

    The objective is macro F1 on a grouped validation slice of that training data - the
    outer test fold is never touched. Returns (train_params, augment_params, best_value).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    index = load_index() if index is None else index
    tensors = open_tensors() if tensors is None else tensors

    rows = head_rows(index, head)
    classes = sorted(rows[head.target].unique())
    train_rows = rows[rows.fold != tune_fold]
    held_out = rows[rows.fold == tune_fold]

    # inner split of the TRAINING recordings; `held_out` is passed as the scoring set only
    # in the sense that it is NOT used - the objective reads the inner validation score
    tr_i, va_i = grouped_validation_split(train_rows, head.target, seed=seed)
    inner_train, inner_val = train_rows.iloc[tr_i], train_rows.iloc[va_i]
    assert_no_group_leakage(inner_train, inner_val, context=f"tuning {head.name}")
    assert_no_group_leakage(inner_train, held_out, context=f"tuning {head.name} vs held-out")

    base_epochs = epochs if epochs is not None else max(10, EPOCHS // 2)

    def objective(trial):
        params = _suggest(trial)
        aug_params = _suggest_aug(trial)
        cfg = TrainConfig(**{**TrainConfig().__dict__, **params, "epochs": base_epochs})
        aug = AugmentConfig.from_config(aug_params)
        # Fit on inner_train only - NOT on train_rows, which contains inner_val. Passing
        # train_rows here would put the scoring recordings into the training set and trip
        # assert_no_group_leakage inside train_one_fold.
        out = train_one_fold(tensors, inner_train, inner_val, head.target, classes,
                             cfg, aug, seed=seed, verbose=False)
        # score on inner_val (the `test_rows` argument), not on the early-stopping slice
        return out["test_macro_f1"]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = dict(study.best_params)
    width = best.pop("width", "16-32-64-128")
    aug_keys = {"noise_prob", "freq_mask_max", "time_mask_max", "time_shift_prob"}
    aug_params = {k: best.pop(k) for k in list(best) if k in aug_keys}
    best["channels"] = tuple(int(c) for c in width.split("-"))

    if verbose:
        print(f"  best inner macro F1 {study.best_value:.4f}  params {best}  aug {aug_params}")
    return best, aug_params, float(study.best_value)


def run_cnn(heads: list[Head] | None = None, tune: bool = False, tune_mode: str = "nested",
            n_trials: int = N_TRIALS, verbose: bool = True) -> dict[str, CNNResult]:
    """Train every head with grouped CV, optionally tuning first.

    tune_mode='nested'  search inside each outer fold's training data (correct, n_folds x cost)
    tune_mode='single'  search once on fold 0's training data, reuse everywhere (cheaper,
                        slightly optimistic - the tuning data overlaps other folds' tests)
    """
    index = load_index()
    tensors = open_tensors()
    heads = heads or default_heads(index)

    if verbose:
        dev = device()
        print(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})"
                                 if dev.type == "cuda" else ""))
        print(f"tensors {tensors.shape} {tensors.dtype}")
        probe = DroneCNN(2)
        print(f"model {count_parameters(probe):,} params at default width "
              f"(ceiling 500,000)")

    results = {}
    for head in heads:
        cfg, aug = TrainConfig(), AugmentConfig.from_config()

        if tune and tune_mode == "single":
            best, aug_params, _ = tune_head(head, index, tensors, n_trials, verbose=verbose)
            cfg = TrainConfig(**{**TrainConfig().__dict__, **best})
            aug = AugmentConfig.from_config(aug_params)
        elif tune and tune_mode == "nested":
            # nested search happens per fold inside cross_validate_cnn via tune_per_fold
            results[head.name] = _cv_nested(head, index, tensors, n_trials, verbose)
            continue

        results[head.name] = cross_validate_cnn(head, index, tensors, cfg, aug, verbose)
    return results


def _cv_nested(head: Head, index: pd.DataFrame, tensors, n_trials: int,
               verbose: bool) -> CNNResult:
    """Grouped CV where each outer fold gets its own Optuna search on its training data."""
    rows = head_rows(index, head)
    classes = sorted(rows[head.target].unique())
    result = CNNResult(head=head, classes=classes, n_rows=len(rows))

    if verbose:
        print(f"\n{head.name}: {len(rows):,} rows, {len(classes)} classes "
              f"(nested tuning, {n_trials} trials per fold)")

    oof_true, oof_pred = [], []
    for fold in sorted(rows.fold.unique()):
        train_rows = rows[rows.fold != fold]
        test_rows = rows[rows.fold == fold]
        if train_rows.empty or test_rows.empty:
            continue

        best, aug_params, inner = tune_head(head, index, tensors, n_trials,
                                            tune_fold=fold, verbose=False)
        cfg = TrainConfig(**{**TrainConfig().__dict__, **best})
        aug = AugmentConfig.from_config(aug_params)

        out = train_one_fold(tensors, train_rows, test_rows, head.target, classes,
                             cfg, aug, verbose=False)
        result.fold_macro_f1.append(out["test_macro_f1"])
        result.fold_accuracy.append(out["test_accuracy"])
        result.n_params = out["n_params"]
        result.folds.append({"fold": int(fold), "inner_best": inner,
                             "test_macro_f1": out["test_macro_f1"],
                             "best_epoch": out["best_epoch"], "params": best})
        oof_true.append(out["y_true"])
        oof_pred.append(out["y_pred"])

        if verbose:
            print(f"    fold {fold}: test macro F1 {out['test_macro_f1']:.4f} "
                  f"(inner {inner:.4f})")

    result.y_true = np.concatenate(oof_true)
    result.y_pred = np.concatenate(oof_pred)
    if verbose:
        m, s = result.macro_f1
        print(f"  MACRO F1 {m:.4f} +/- {s:.4f}")
    return result


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------

def compare_to_baseline(results: dict[str, CNNResult],
                        baseline_scores: Path | None = None) -> pd.DataFrame:
    """CNN vs LightGBM on the same folds and the same metric."""
    path = baseline_scores or (RESULTS / "baseline_scores_tuned.csv")
    cnn = pd.DataFrame([{"head": n, "cnn_mean": r.macro_f1[0], "cnn_std": r.macro_f1[1]}
                        for n, r in results.items()]).set_index("head")
    if not Path(path).exists():
        return cnn
    base = (pd.read_csv(path).groupby("head").macro_f1.agg(["mean", "std"])
            .rename(columns={"mean": "baseline_mean", "std": "baseline_std"}))
    out = base.join(cnn, how="outer")
    out["delta"] = out["cnn_mean"] - out["baseline_mean"]
    return out


def save_results(results: dict[str, CNNResult], tag: str = "") -> None:
    """Persist scores first, then the formatted report.

    Order matters: training a head takes hours on this dataset, and a formatting error
    while building the pretty report used to throw all of it away. The machine-readable
    outputs are written before anything that can fail on presentation, and each head's
    report section is guarded so one bad table cannot destroy the rest of the run.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)

    # --- machine-readable first: these must survive any reporting failure ---
    scores = pd.DataFrame([
        {"head": name, "fold": i, "macro_f1": f1, "accuracy": acc, "n_rows": r.n_rows,
         "n_params": r.n_params}
        for name, r in results.items()
        for i, (f1, acc) in enumerate(zip(r.fold_macro_f1, r.fold_accuracy))
    ])
    scores.to_csv(RESULTS / f"cnn_scores{tag}.csv", index=False)

    (RESULTS / f"cnn_folds{tag}.json").write_text(
        json.dumps({n: r.folds for n, r in results.items()}, indent=2, default=str),
        encoding="utf-8")

    predictions = pd.DataFrame([
        {"head": name, "y_true": t, "y_pred": p}
        for name, r in results.items()
        if r.y_true is not None
        for t, p in zip(r.y_true, r.y_pred)
    ])
    if not predictions.empty:
        predictions.to_csv(RESULTS / f"cnn_predictions{tag}.csv", index=False)

    # --- then the human-readable report ---
    lines = []
    for name, r in results.items():
        m, s = r.macro_f1
        lines += [
            "=" * 78,
            f"{name}   rows {r.n_rows:,}   classes {r.classes}   params {r.n_params:,}",
            f"  MACRO F1 {m:.4f} +/- {s:.4f}   accuracy {np.mean(r.fold_accuracy):.4f}",
            f"  per fold: {', '.join(f'{v:.4f}' for v in r.fold_macro_f1)}",
            "",
        ]
        try:
            lines += [
                "  per-class (pooled out-of-fold):",
                "    " + r.report().round(4).to_string().replace("\n", "\n    "),
                "  confusion matrix (rows = true):",
                "    " + r.confusion().to_string().replace("\n", "\n    "),
                "",
            ]
        except Exception as exc:                       # noqa: BLE001 - reporting only
            lines += [f"  per-class report unavailable: {type(exc).__name__}: {exc}",
                      f"  (scores and predictions are still saved; "
                      f"y_true dtype {getattr(r.y_true, 'dtype', '?')})", ""]

    try:
        comparison = compare_to_baseline(results)
        lines += ["=" * 78, "CNN vs LightGBM baseline (same folds, same metric)", "",
                  comparison.round(4).to_string(), ""]
    except Exception as exc:                           # noqa: BLE001 - reporting only
        lines += [f"baseline comparison unavailable: {type(exc).__name__}: {exc}", ""]

    text = "\n".join(lines)
    (RESULTS / f"cnn_report{tag}.txt").write_text(text, encoding="utf-8")
    print(text)
