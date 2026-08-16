"""Reporting helpers for grouped cross-validation.

With 18-41 recordings per class, a single train/test split is high variance: the number
you get depends heavily on which recordings landed in test. Always run all folds from
data/interim/splits.csv and report mean +/- std, never one fold's number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fmt_mean_std(values, digits: int = 4) -> str:
    """'0.9123 +/- 0.0207 (n=5)' — the only form a headline score should take."""
    v = np.asarray(list(values), dtype=float)
    return f"{v.mean():.{digits}f} +/- {v.std(ddof=0):.{digits}f} (n={v.size})"


def cv_summary(fold_scores: list[dict] | pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Per-metric mean/std/min/max over folds.

    fold_scores: one dict of {metric: value} per fold, or an equivalent DataFrame.
    """
    df = pd.DataFrame(fold_scores)
    if "fold" in df.columns:
        df = df.drop(columns="fold")
    if df.empty:
        raise ValueError("no fold scores to summarise")

    out = pd.DataFrame({
        "mean": df.mean(),
        "std": df.std(ddof=0),
        "min": df.min(),
        "max": df.max(),
        "n_folds": df.notna().sum(),
    })
    return out.round(digits)


def print_cv_summary(fold_scores, title: str = "cross-validation", digits: int = 4) -> pd.DataFrame:
    summary = cv_summary(fold_scores, digits=digits)
    print(f"\n{title} ({int(summary['n_folds'].max())} folds, grouped by recording_id)")
    for metric, row in summary.iterrows():
        print(f"  {metric:<24}{row['mean']:.{digits}f} +/- {row['std']:.{digits}f}"
              f"   [{row['min']:.{digits}f}, {row['max']:.{digits}f}]")
    return summary
