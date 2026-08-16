"""Train the 2D CNN on the cached spectrograms and compare it to the LightGBM baseline.

    python scripts/train_cnn.py                              # default hyperparameters
    python scripts/train_cnn.py --tune --n-trials 10         # nested Optuna (expensive)
    python scripts/train_cnn.py --tune --tune-mode single    # one search, reused
    python scripts/train_cnn.py --head model                 # a single head
    python scripts/train_cnn.py --smoke                      # 2 epochs, sanity check only

On the GPU, in Docker:

    .\\train_gpu_headless.ps1 scripts/train_cnn.py --tune --n-trials 10

Writes results/cnn_scores*.csv, results/cnn_report*.txt and results/cnn_folds*.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cnn import (  # noqa: E402
    N_TRIALS,
    DroneCNN,
    TrainConfig,
    count_parameters,
    load_index,
    run_cnn,
    save_results,
)
from src.models import default_heads  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true", help="run Optuna before training")
    ap.add_argument("--tune-mode", choices=("nested", "single"), default="nested",
                    help="nested = search inside every outer fold (correct, n_folds x cost); "
                         "single = search once on fold 0's training data and reuse")
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--head", default=None,
                    help="run one head only (presence, model, mode_AR, mode_Bebop)")
    ap.add_argument("--smoke", action="store_true",
                    help="2 epochs, no tuning - checks the plumbing, not the science")
    ap.add_argument("--tag", default="", help="suffix for the output filenames")
    args = ap.parse_args()

    index = load_index()
    heads = default_heads(index)
    if args.head:
        heads = [h for h in heads if h.name == args.head]
        if not heads:
            raise SystemExit(f"unknown head {args.head!r}; available: "
                             f"{[h.name for h in default_heads(index)]}")

    probe = DroneCNN(2)
    n_params = count_parameters(probe)
    print(f"model {n_params:,} parameters (ceiling 500,000)"
          + ("  <-- OVER BUDGET" if n_params > 500_000 else ""))

    if args.smoke:
        import src.cnn as cnn_mod
        cnn_mod.EPOCHS = 2
        TrainConfig.epochs = 2
        print("SMOKE RUN: 2 epochs, results are not meaningful")

    results = run_cnn(heads=heads, tune=args.tune, tune_mode=args.tune_mode,
                      n_trials=args.n_trials)

    tag = args.tag or ("_tuned" if args.tune else "")
    save_results(results, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
