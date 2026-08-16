"""Run the LightGBM baseline over all heads and save results to results/.

    python scripts/train_lightgbm.py                 # untuned baseline, ~1 min
    python scripts/train_lightgbm.py --tune          # + nested Optuna, 10 trials per outer fold
    python scripts/train_lightgbm.py --tune --n-trials 20

Writes results/baseline_scores.csv (per fold and head), results/baseline_report.txt
(per-class precision/recall/F1 and confusion matrices) and results/baseline_importances.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import project_path, project_root_relative  # noqa: E402
from src.models import (  # noqa: E402
    N_TRIALS,
    dominance_check,
    load_design_matrix,
    run_baseline,
)

RESULTS = project_path("results")


def save(results: dict, tag: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    scores = pd.DataFrame([
        {"head": name, "fold": i, "macro_f1": f1, "accuracy": acc, "n_rows": r.n_rows}
        for name, r in results.items()
        for i, (f1, acc) in enumerate(zip(r.fold_macro_f1, r.fold_accuracy))
    ])
    scores.to_csv(RESULTS / f"baseline_scores{tag}.csv", index=False)

    imp = pd.DataFrame({name: r.importances for name, r in results.items()})
    imp.to_csv(RESULTS / f"baseline_importances{tag}.csv")

    lines = []
    for name, r in results.items():
        m, s = r.macro_f1
        d = dominance_check(r)
        lines += [
            "=" * 78,
            f"{name}  ({r.head.description})",
            f"  rows {r.n_rows:,}   classes {r.classes}",
            f"  MACRO F1 {m:.4f} +/- {s:.4f}    accuracy {np.mean(r.fold_accuracy):.4f}",
            f"  per-fold macro F1: {', '.join(f'{v:.4f}' for v in r.fold_macro_f1)}",
            "",
            "  per-class (pooled out-of-fold):",
            "    " + r.text_report().replace("\n", "\n    "),
            "  confusion matrix (rows = true):",
            "    " + r.confusion().to_string().replace("\n", "\n    "),
            "",
            f"  top feature {d['top_feature']} at {d['top_share']:.1%} of total gain; "
            f"top-5 {d['top5_share']:.1%}"
            + ("   <-- DOMINATED, inspect for leakage" if d["dominated"] else ""),
            "  top 15 features:",
            "    " + r.importances.head(15).to_string().replace("\n", "\n    "),
            "",
        ]
    text = "\n".join(lines)
    (RESULTS / f"baseline_report{tag}.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true",
                    help="nested Optuna search inside each outer fold's training data")
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = ap.parse_args()

    df = load_design_matrix()
    results = run_baseline(df, tune=args.tune, n_trials=args.n_trials)
    tag = "_tuned" if args.tune else ""
    save(results, tag)

    print(f"\nwrote {project_root_relative(RESULTS / f'baseline_report{tag}.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
