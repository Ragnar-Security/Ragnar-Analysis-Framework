#!/usr/bin/env python3
"""classify_demo.py — supervised function/binary classification, side by side.

Builds a deterministic synthetic labeled dataset, trains BOTH a scikit-learn
RandomForest and a small torch MLP on it, and prints a side-by-side
evaluation report (accuracy / macro-F1 / confusion matrix) for each. Then it
predicts on a handful of held-out samples to show inference.

This demo runs WITHOUT Binary Ninja — it exercises the classification
*pipeline* (train → eval → predict) over `dataset.synthetic`, which is the
BN-free, demoable path. It DOES require the `ml` extra (scikit-learn +
torch); if the extra is absent it prints a clear message and exits 0.

Limits
------
The synthetic dataset is not real program features. It is clustered
Gaussian blobs that exercise the pipeline. For real use, build a
`LabeledDataset` from a labeled binary corpus via
`dataset.build_from_functions` (per-function) or `dataset.binary_vector`
(per-binary), using the framework's static feature → vector path
(IL-opcode histograms + CFG metrics). Those static features are good for
classic-ML classification, not state-of-the-art learned binary similarity.

Run:

    uv run python examples/classify_demo.py
"""

from __future__ import annotations

import sys


def _missing_extra_message(exc: Exception) -> int:
    print(
        "classify_demo: this demo requires the `ml` extra "
        "(scikit-learn + torch).\n"
        "  Install with:  uv sync --extra ml\n"
        f"  (import error: {exc})"
    )
    return 0


def main() -> int:
    # Probe the extra up front so a missing dep is a graceful exit, not a
    # traceback. The framework modules themselves import fine without it.
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        return _missing_extra_message(exc)

    from ragnar_analysis_framework.analyses.ml.classify import (
        SklearnClassifier,
        TorchMLPClassifier,
    )
    from ragnar_analysis_framework.analyses.ml.dataset import synthetic
    from ragnar_analysis_framework.analyses.ml.evaluate import evaluate, format_eval

    seed = 0
    print("=" * 60)
    print("classify_demo — sklearn RandomForest vs torch MLP")
    print("=" * 60)
    print("dataset  : synthetic (3 classes, 6 features, 80/class) — SYNTHETIC,")
    print("           exercises the pipeline; not real program features.")
    print()

    # Build one synthetic dataset and split it once so both models see the
    # exact same train/test partition (a fair head-to-head).
    # A wider spread on a lower-dimensional space makes the class blobs
    # overlap a little, so the confusion matrix shows real structure (a few
    # off-diagonal misses) instead of a perfect diagonal — more instructive
    # while still clearly above 3-class chance (~0.33).
    dataset = synthetic(
        n_per_class=80, n_classes=3, n_features=6, seed=seed, spread=3.0
    )
    train, test = dataset.train_test_split(test_size=0.25, seed=seed)
    print(
        f"split    : train={len(train)}  test={len(test)}  "
        f"classes={dataset.classes}"
    )
    print()

    X_train, X_test = train.as_array(), test.as_array()

    # --- sklearn RandomForest ---------------------------------------------
    rf = SklearnClassifier("random_forest").fit(X_train, train.y)
    rf_result = evaluate(rf, X_test, test.y)
    print(format_eval(rf_result, title="[1] sklearn RandomForest"))
    print()

    # --- torch MLP --------------------------------------------------------
    mlp = TorchMLPClassifier(hidden_sizes=(64, 32), epochs=200, seed=seed)
    mlp.fit(X_train, train.y)
    mlp_result = evaluate(mlp, X_test, test.y)
    print(format_eval(mlp_result, title="[2] torch MLP"))
    print()

    # --- side-by-side summary ---------------------------------------------
    print("-" * 60)
    print("summary (held-out test set):")
    print(
        f"  {'backend':<22}{'accuracy':>10}{'macro-F1':>10}"
    )
    print(
        f"  {'sklearn RandomForest':<22}"
        f"{rf_result.accuracy:>10.3f}{rf_result.macro_f1:>10.3f}"
    )
    print(
        f"  {'torch MLP':<22}"
        f"{mlp_result.accuracy:>10.3f}{mlp_result.macro_f1:>10.3f}"
    )
    print("-" * 60)

    # --- inference on a few held-out samples ------------------------------
    n_show = min(5, len(test))
    sample_X = X_test[:n_show]
    rf_preds = rf.predict(sample_X)
    mlp_preds = mlp.predict(sample_X)
    print("predictions on the first held-out samples:")
    print(f"  {'true':<10}{'rf':<10}{'mlp':<10}")
    for true_label, rf_p, mlp_p in zip(test.y[:n_show], rf_preds, mlp_preds):
        print(f"  {true_label:<10}{rf_p:<10}{mlp_p:<10}")
    print()
    print(
        "Both backends land well above 3-class chance (~0.33) on this "
        "deliberately-overlapping synthetic data — the point is the working "
        "pipeline (train -> eval -> predict), not the score. Swap in a real "
        "labeled corpus via dataset.build_from_functions / binary_vector for "
        "real results."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
