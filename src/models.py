"""LightGBM baseline on track A: three heads, grouped 5-fold CV, optional Optuna tuning.

The heads are a cascade, each conditioned on the one before it:

    presence   binary,   all 22,700 segments          drone vs background
    model      3-class,  drone segments only          Bebop / AR / Phantom
    mode       per-model, one head per drone model    flight mode 1-4

`model` is 3-class, not 4: the dataset has Bebop, AR and Phantom only. `mode` is fitted
separately per model rather than as one flat 4-way problem, because mode means different
things for different airframes and Phantom has only mode 1 in this dataset - a single flat
head would be scored partly on a class that cannot be wrong.

Metrics are per-class precision/recall/F1 plus a confusion matrix, and the headline is
MACRO F1. Accuracy is deliberately not the headline: background is 18% of the data and the
mode heads are conditioned on subsets, so accuracy flatters a model that ignores the
minority class. Every score is reported mean +/- std over the five folds.

Folds always come from data/interim/splits.csv and every fit asserts no recording spans
the train/test boundary (src.splits.assert_no_group_leakage).

Tuning is NESTED: Optuna searches inside each outer fold's training data using its own
grouped inner split, so the outer test fold is never seen during hyperparameter selection.
Tuning on the outer folds directly would leak the test set into the model choice and
inflate every number here.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, project_path  # noqa: E402
from src.splits import assert_no_group_leakage  # noqa: E402

_CFG = load_config()
_BASE = _CFG.get("baseline", {})

SEED = int(_CFG.get("splits", {}).get("seed", 42))
N_TRIALS = int(_BASE.get("n_trials", 10))
INNER_SPLITS = int(_BASE.get("inner_splits", 3))

FEATURES_PATH = project_path("data", "processed", "features_tabular.parquet")
META_COLS = ["recording_id", "segment_idx", "bui", "y_presence", "y_model", "y_mode", "fold"]

DEFAULT_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "random_state": SEED,
    "verbose": -1,
}


def load_design_matrix(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else FEATURES_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"design matrix not found at {path} - run: python scripts/build_features.py")
    df = pd.read_parquet(path)
    if "fold" not in df.columns:
        raise ValueError("design matrix has no fold column - rebuild features after "
                         "generating data/interim/splits.csv")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


# --------------------------------------------------------------------------------------
# the three heads
# --------------------------------------------------------------------------------------

@dataclass
class Head:
    """One classification task: which rows, which label, what the classes mean."""
    name: str
    target: str
    subset: str = "all"          # 'all', 'drone', or 'model:<Name>'
    description: str = ""

    def select(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.subset == "all":
            out = df
        elif self.subset == "drone":
            out = df[df.y_presence == 1]
        elif self.subset.startswith("model:"):
            out = df[(df.y_presence == 1) & (df.y_model == self.subset.split(":", 1)[1])]
        else:
            raise ValueError(f"unknown subset {self.subset!r}")
        return out[out[self.target].notna()].reset_index(drop=True)


def default_heads(df: pd.DataFrame) -> list[Head]:
    """presence -> model -> mode-per-model, skipping any head with only one class."""
    heads = [
        Head("presence", "y_presence", "all", "drone vs background, all segments"),
        Head("model", "y_model", "drone", "Bebop / AR / Phantom, drone segments only"),
    ]
    for m in sorted(df.loc[df.y_presence == 1, "y_model"].dropna().unique()):
        head = Head(f"mode_{m}", "y_mode", f"model:{m}", f"flight mode, {m} only")
        n_classes = head.select(df)[head.target].nunique()
        if n_classes < 2:
            print(f"  skipping head {head.name}: only {n_classes} class in the data "
                  f"(nothing to discriminate)", file=sys.stderr)
            continue
        heads.append(head)
    return heads


# --------------------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------------------

def _make_model(params: dict, n_classes: int):
    from lightgbm import LGBMClassifier

    p = {**DEFAULT_PARAMS, **params}
    if n_classes > 2:
        p.setdefault("objective", "multiclass")
        p["num_class"] = n_classes
    else:
        p.setdefault("objective", "binary")
    # class_weight balances the minority class without resampling; the headline metric is
    # macro F1, which weights every class equally regardless of support
    p.setdefault("class_weight", "balanced")
    return LGBMClassifier(**p)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                 target: str, params: dict, classes: np.ndarray):
    model = _make_model(params, len(classes))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train[features], train[target])
    return model, model.predict(test[features])


# --------------------------------------------------------------------------------------
# nested Optuna tuning
# --------------------------------------------------------------------------------------

def _suggest(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
    }


def tune_on(train: pd.DataFrame, features: list[str], target: str,
            n_trials: int = N_TRIALS, inner_splits: int = INNER_SPLITS,
            seed: int = SEED) -> tuple[dict, float]:
    """Optuna search INSIDE one outer fold's training data.

    Uses a grouped inner split on recording_id, so a recording never spans the inner
    train/validation boundary either - the same leakage rule as the outer CV.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    y = train[target].to_numpy()
    groups = train["recording_id"].to_numpy()
    classes = np.unique(y)
    n_inner = min(inner_splits, len(np.unique(groups)))

    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    folds = list(inner.split(train, y, groups))

    def objective(trial):
        params = _suggest(trial)
        scores = []
        for tr_idx, va_idx in folds:
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            assert_no_group_leakage(tr, va, context=f"inner tuning, {target}")
            _, pred = _fit_predict(tr, va, features, target, params, classes)
            scores.append(f1_score(va[target], pred, average="macro", zero_division=0))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


# --------------------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------------------

@dataclass
class HeadResult:
    head: Head
    classes: list
    fold_macro_f1: list[float] = field(default_factory=list)
    fold_accuracy: list[float] = field(default_factory=list)
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    oof_index: np.ndarray | None = None    # row positions in head.select(df), aligned to y_pred
    importances: pd.Series | None = None
    best_params: list[dict] = field(default_factory=list)
    n_rows: int = 0

    @property
    def macro_f1(self) -> tuple[float, float]:
        a = np.array(self.fold_macro_f1)
        return float(a.mean()), float(a.std())

    def report(self) -> pd.DataFrame:
        """Per-class precision / recall / F1 / support, pooled over folds."""
        p, r, f, s = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.classes, zero_division=0)
        return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s},
                            index=[str(c) for c in self.classes])

    def confusion(self, normalize: str | None = None) -> pd.DataFrame:
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.classes,
                              normalize=normalize)
        names = [str(c) for c in self.classes]
        return pd.DataFrame(cm, index=[f"true {n}" for n in names],
                            columns=[f"pred {n}" for n in names])

    def text_report(self) -> str:
        return classification_report(self.y_true, self.y_pred, labels=self.classes,
                                     zero_division=0, digits=4)


def cross_validate_head(df: pd.DataFrame, head: Head, features: list[str] | None = None,
                        tune: bool = False, n_trials: int = N_TRIALS,
                        verbose: bool = True) -> HeadResult:
    """Grouped CV over the saved folds. Predictions are pooled out-of-fold."""
    data = head.select(df)
    features = features or feature_columns(df)
    classes = sorted(data[head.target].unique())
    result = HeadResult(head=head, classes=classes, n_rows=len(data))

    if verbose:
        counts = data[head.target].value_counts().sort_index().to_dict()
        print(f"\n{head.name}: {len(data):,} rows, {len(classes)} classes {counts}")

    oof_true, oof_pred, oof_index = [], [], []
    importances = []

    for fold in sorted(data.fold.unique()):
        train = data[data.fold != fold]
        test = data[data.fold == fold]
        if train.empty or test.empty:
            continue
        assert_no_group_leakage(train, test, context=f"{head.name} fold {fold}")

        params = {}
        if tune:
            params, inner_score = tune_on(train, features, head.target, n_trials=n_trials)
            result.best_params.append(params)
            if verbose:
                print(f"  fold {fold}: inner-tuned macro F1 {inner_score:.4f}")

        model, pred = _fit_predict(train, test, features, head.target, params,
                                   np.array(classes))

        oof_true.append(test[head.target].to_numpy())
        oof_pred.append(np.asarray(pred))
        oof_index.append(test.index.to_numpy())
        result.fold_macro_f1.append(
            f1_score(test[head.target], pred, average="macro", zero_division=0))
        result.fold_accuracy.append(float((np.asarray(pred) == test[head.target].to_numpy()).mean()))
        importances.append(pd.Series(model.feature_importances_, index=features))

        if verbose:
            print(f"  fold {fold}: macro F1 {result.fold_macro_f1[-1]:.4f}  "
                  f"({len(train):,} train / {len(test):,} test)")

    result.y_true = np.concatenate(oof_true)
    result.y_pred = np.concatenate(oof_pred)
    result.oof_index = np.concatenate(oof_index)
    result.importances = (pd.concat(importances, axis=1).mean(axis=1)
                          .sort_values(ascending=False))

    if verbose:
        m, s = result.macro_f1
        print(f"  MACRO F1 {m:.4f} +/- {s:.4f}   (accuracy "
              f"{np.mean(result.fold_accuracy):.4f}, not the headline)")
    return result


def run_baseline(df: pd.DataFrame | None = None, tune: bool = False,
                 n_trials: int = N_TRIALS, heads: list[Head] | None = None,
                 verbose: bool = True) -> dict[str, HeadResult]:
    df = load_design_matrix() if df is None else df
    heads = heads or default_heads(df)
    features = feature_columns(df)
    if verbose:
        print(f"{len(df):,} segments x {len(features)} features, "
              f"{df.fold.nunique()} folds, tuning={'on' if tune else 'off'}")
    return {h.name: cross_validate_head(df, h, features, tune, n_trials, verbose)
            for h in heads}


# --------------------------------------------------------------------------------------
# importance / leakage inspection
# --------------------------------------------------------------------------------------

def importance_table(result: HeadResult, top: int = 20) -> pd.DataFrame:
    imp = result.importances
    share = imp / imp.sum()
    return pd.DataFrame({"importance": imp.head(top),
                         "share": share.head(top),
                         "cumulative": share.head(top).cumsum()})


def dominance_check(result: HeadResult, threshold: float = 0.25) -> dict:
    """Flag a single feature carrying an outsized share of total gain.

    A dominant feature is the classic signature of a leak - typically something that
    encodes the recording session (a fixed noise floor, a gain setting) rather than
    anything about the drone. Worth reading before believing the score.
    """
    share = (result.importances / result.importances.sum())
    return {
        "top_feature": str(share.index[0]),
        "top_share": float(share.iloc[0]),
        "top5_share": float(share.head(5).sum()),
        "dominated": bool(share.iloc[0] > threshold),
        "threshold": threshold,
    }


# --------------------------------------------------------------------------------------
# the diagnostic that matters more than the score
# --------------------------------------------------------------------------------------

def silent_segment_audit(df: pd.DataFrame, result: HeadResult) -> pd.DataFrame:
    """Split presence recall by whether the drone was actually TRANSMITTING.

    A drone that is not transmitting puts nothing into the spectrum. If the presence head
    recalls silent drone segments as well as it recalls bursting ones, it is not detecting
    drones - it is recognising something else that correlates with the label, and on this
    dataset that something is the recording session (see `session_confound_note`).

    A dominance check on feature importances will NOT catch this: the session signature is
    spread thinly across many band-energy features rather than concentrated in one.
    """
    data = result.head.select(df).loc[result.oof_index].copy()
    data["pred"] = result.y_pred

    drone = data[data.y_presence == 1]
    bg = data[data.y_presence == 0]
    silent = drone[drone.duty_cycle == 0]
    active = drone[drone.duty_cycle > 0]

    return pd.DataFrame([
        {"group": "drone, transmitting", "n": len(active),
         "recalled_as_drone": float((active.pred == 1).mean())},
        {"group": "drone, SILENT", "n": len(silent),
         "recalled_as_drone": float((silent.pred == 1).mean())},
        {"group": "background", "n": len(bg),
         "recalled_as_drone": float((bg.pred == 1).mean())},
    ])


def session_confound_note(df: pd.DataFrame) -> str:
    """State the dataset limitation behind an implausibly good presence score."""
    bg = df[df.y_presence == 0]
    drone = df[df.y_presence == 1]
    lines = [
        f"All {len(bg):,} background segments come from ONE recording session "
        f"(BUI 00000, {bg.recording_id.nunique()} chunks of a single continuous capture), "
        f"while the {len(drone):,} drone segments come from "
        f"{drone.recording_id.nunique()} chunks across {drone.bui.nunique()} other sessions.",
        "'Background vs drone' is therefore also 'session A vs sessions B-J'. Any "
        "session-level signature - receiver gain drift, ambient RF, temperature - "
        "separates the classes perfectly whether or not a drone is present.",
        "Grouped CV does NOT fix this. The groups are recordings, but the confound is at "
        "the CLASS level: no split of this dataset can break it, because there is only "
        "one background session to split.",
    ]
    return "\n".join(lines)
