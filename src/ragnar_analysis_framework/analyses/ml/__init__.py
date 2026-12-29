"""ML analyses: feature extraction, embeddings, similarity, and classification.

Public re-exports for the classification capability (`classify`, `dataset`,
`evaluate`). All three modules are importable WITHOUT the `ml` extra and
without `binaryninja` — the heavy deps (sklearn/torch/numpy) are imported
lazily inside the backends, so this package import never forces them.

The existing feature/embedding/pipeline modules (`features`, `embeddings`,
`pipelines`) are intentionally NOT re-exported here to keep their registry-
touching imports lazy; import them directly when needed.
"""

from __future__ import annotations

from ragnar_analysis_framework.analyses.ml.classify import (
    Classifier,
    SklearnClassifier,
    TorchMLPClassifier,
    available_backends,
    load_classifier,
    make_classifier,
    sklearn_estimators,
)
from ragnar_analysis_framework.analyses.ml.dataset import (
    LabeledDataset,
    binary_vector,
    build_from_functions,
    synthetic,
)
# NOTE: we deliberately do NOT re-export the `evaluate` *function* here — its
# name collides with the `evaluate` *submodule* (`ml.evaluate`), and a package-
# level re-export would shadow the submodule for `from ...ml import evaluate`.
# Import the function as `from ...ml.evaluate import evaluate` when needed.
from ragnar_analysis_framework.analyses.ml.evaluate import (
    EvalResult,
    compute_metrics,
    format_eval,
)

__all__ = [
    # classify
    "Classifier",
    "SklearnClassifier",
    "TorchMLPClassifier",
    "available_backends",
    "load_classifier",
    "make_classifier",
    "sklearn_estimators",
    # dataset
    "LabeledDataset",
    "binary_vector",
    "build_from_functions",
    "synthetic",
    # evaluate (the `evaluate` function is intentionally not re-exported —
    # see the import note above re: submodule name collision)
    "EvalResult",
    "compute_metrics",
    "format_eval",
]
