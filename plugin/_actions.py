"""Headless-testable action helpers for the three new plugin commands.

Each helper in this module is a pure function that:

1. Accepts ``bv`` and ``function`` (or just ``bv``) as already-resolved
   arguments — no ``binaryninja`` import inside these functions.
2. Calls the analyses layer (``taint_presets``, ``ml.classify``,
   ``ml.dataset``, ``ml.embeddings``, ``ml.features``).
3. Returns a plain string — the text to log via ``binaryninja.log_info``.

This separation lets the logic be unit-tested without a BN license
(see ``tests/unit/test_plugin_actions.py``); the PluginCommand callbacks
in ``plugin/commands.py`` are thin wrappers that call these helpers then
pass the result to ``log_info``.

Model path config
-----------------
The classifier model path is resolved (in priority order) from:

1. The environment variable ``RAF_CLASSIFIER_MODEL``.
2. The module-level default ``~/.ragnar_analysis_framework/classifier.zip``.

Scikit-learn artifacts require an explicit trusted-local opt-in
(``RAF_CLASSIFIER_TRUST_LOCAL=1``) because loading pickle can execute code.
Old bundles without compatibility metadata must be retrained.

Import-time policy: this module imports cleanly without ``binaryninja``
(all BN types are behind ``TYPE_CHECKING``). No top-level ``import binaryninja``
anywhere here — that would prevent unit tests from running without a license.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]

    from ragnar_analysis_framework.analyses.ml.classify import (
        Classifier,
        ClassifierInput,
        CorpusLevel,
    )
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding


# ---------------------------------------------------------------------------
# Model-path resolution
# ---------------------------------------------------------------------------

#: Default classifier model path. Override with the ``RAF_CLASSIFIER_MODEL``
#: environment variable to point at a different file without editing code.
DEFAULT_MODEL_PATH = os.path.expanduser("~/.ragnar_analysis_framework/classifier.zip")

_TRAIN_HINT = (
    "Train one with:\n"
    "  uv run python -m ragnar_analysis_framework classify train "
    '--corpus <binaries> --labels <labels.json> --level {level} --model-out "{path}"\n'
    "For a scikit-learn model you trust, set RAF_CLASSIFIER_TRUST_LOCAL=1 before launching BN."
)


def _resolve_model_path() -> str:
    """Return the classifier model path from env or the built-in default."""
    return os.environ.get("RAF_CLASSIFIER_MODEL", DEFAULT_MODEL_PATH)


# ---------------------------------------------------------------------------
# Helper 1: dangerous-flow report
# ---------------------------------------------------------------------------


def dangerous_flows_report(
    bv: "BinaryView",
    function: "Function",
    *,
    vuln_classes: Optional[list[str]] = None,
) -> str:
    """Return the dangerous-flow report string for ``function`` in ``bv``.

    Runs ``find_dangerous_flows`` over all (or a subset of) vuln-class
    presets and renders the result via ``format_findings``.  Returns a
    ready-to-log string — no BN imports here.

    Args:
        bv: The resolved BinaryView (passed as-is to the taint engine).
        function: The resolved BN Function to audit.
        vuln_classes: Preset slugs to restrict to, or ``None`` for all.

    Returns:
        A multi-line human-readable dangerous-flow report string.
    """
    from ragnar_analysis_framework.analyses.taint_presets import (
        find_dangerous_flows,
        format_findings,
    )

    result = find_dangerous_flows(bv, function, vuln_classes=vuln_classes)
    return format_findings(result, function=function)


# ---------------------------------------------------------------------------
# Helper 2: classify a single function
# ---------------------------------------------------------------------------

def _load_corpus_classifier(
    path: str, level: CorpusLevel
) -> tuple[Classifier, ClassifierInput, FeatureHashEmbedding]:
    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
    from ragnar_analysis_framework.analyses.ml.classify import (
        ClassifierInput,
        ClassifierTrustError,
        load_classifier,
        read_classifier_metadata,
    )
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding

    stored = read_classifier_metadata(path).input_spec
    if stored.level != level or stored.features is None:
        raise ValueError(
            f"classifier input level mismatch: artifact is {stored.level!r}, "
            f"command requires {level!r}; train on a labeled {level} corpus"
        )
    # Only the dimension comes from the artifact. The live seed and
    # preprocessing must match, not follow the artifact's claims.
    embedder = FeatureHashEmbedding(dim=stored.features.dim)
    spec = ClassifierInput.corpus(level, FeatureManifest.for_model(embedder))
    try:
        classifier = load_classifier(
            path, trust_local=os.environ.get("RAF_CLASSIFIER_TRUST_LOCAL") == "1",
            expected_input=spec,
        )
    except ClassifierTrustError as exc:
        raise ClassifierTrustError(
            f"{exc}; set RAF_CLASSIFIER_TRUST_LOCAL=1 only if you trust it"
        ) from exc
    return classifier, spec, embedder


def _classification_line(
    level: str, name: str, clf: Classifier, spec: ClassifierInput, vector: tuple[float, ...]
) -> str:
    matrix = [vector]
    prediction = clf.predict(matrix, input_spec=spec)[0]
    probabilities = clf.predict_proba(matrix, input_spec=spec)[0]
    confidence = float(probabilities[clf.classes_.index(prediction)])
    return (
        f"Ragnar Analysis Framework classify {level}: {name!r} -> {prediction!r} "
        f"(confidence={confidence:.3f})"
    )


def classify_function_report(
    bv: "BinaryView",
    function: "Function",
    model_path: Optional[str] = None,
) -> str:
    """Classify one function with a compatible artifact from a labeled corpus."""
    del bv

    path = model_path or _resolve_model_path()

    if not os.path.isfile(path):
        return (
            f"Ragnar Analysis Framework: no trained classifier found at {path!r}.\n"
            + _TRAIN_HINT.format(path=path, level="function")
        )

    try:
        from ragnar_analysis_framework.analyses.ml.features import extract_function_features

        clf, spec, embedder = _load_corpus_classifier(path, "function")
        vector = embedder.embed_one(extract_function_features(function))
        name = getattr(function, "name", "<unknown>")
        return _classification_line("function", name, clf, spec, vector)
    except Exception as exc:
        return f"Ragnar Analysis Framework: classify_function failed: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Helper 3: classify a whole binary
# ---------------------------------------------------------------------------


def classify_binary_report(
    bv: "BinaryView",
    model_path: Optional[str] = None,
) -> str:
    """Classify a binary using its pooled function vectors and a compatible artifact."""
    path = model_path or _resolve_model_path()

    if not os.path.isfile(path):
        return (
            f"Ragnar Analysis Framework: no trained classifier found at {path!r}.\n"
            + _TRAIN_HINT.format(path=path, level="binary")
        )

    try:
        from ragnar_analysis_framework.analyses.ml.dataset import binary_vector

        clf, spec, embedder = _load_corpus_classifier(path, "binary")
        vector = binary_vector(bv, embedder)
        name = getattr(bv, "filename", "<binary>")
        return _classification_line("binary", name, clf, spec, vector)
    except Exception as exc:
        return f"Ragnar Analysis Framework: classify_binary failed: {type(exc).__name__}: {exc}"


__all__ = [
    "DEFAULT_MODEL_PATH",
    "classify_binary_report",
    "classify_function_report",
    "dangerous_flows_report",
]
