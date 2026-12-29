"""Unit tests for the evaluation harness + binary-level aggregation.

`compute_metrics` / `format_eval` are pure Python (no numpy/sklearn/torch),
so most of this file runs unconditionally. `binary_vector` needs numpy +
fake BN structures, so it's gated and exercised with lightweight fakes.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# compute_metrics (pure Python, runs unconditionally)
# ---------------------------------------------------------------------------


def test_compute_metrics_perfect_prediction():
    from ragnar_analysis_framework.analyses.ml.evaluate import compute_metrics

    y_true = ["a", "b", "c", "a", "b", "c"]
    res = compute_metrics(y_true, y_true)
    assert res.accuracy == 1.0
    assert res.macro_f1 == 1.0
    assert res.labels == ["a", "b", "c"]
    # Confusion matrix is diagonal.
    assert res.confusion == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert res.n_samples == 6


def test_compute_metrics_confusion_shape_and_offdiagonal():
    from ragnar_analysis_framework.analyses.ml.evaluate import compute_metrics

    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", "a"]
    res = compute_metrics(y_true, y_pred)
    assert len(res.confusion) == 2
    assert all(len(row) == 2 for row in res.confusion)
    # a: 1 correct, 1 predicted b ; b: 1 correct, 1 predicted a
    ai = res.labels.index("a")
    bi = res.labels.index("b")
    assert res.confusion[ai][ai] == 1
    assert res.confusion[ai][bi] == 1
    assert res.confusion[bi][bi] == 1
    assert res.confusion[bi][ai] == 1
    assert res.accuracy == 0.5


def test_compute_metrics_per_class_precision_recall():
    from ragnar_analysis_framework.analyses.ml.evaluate import compute_metrics

    # 'a' has 2 true; model predicts 'a' three times (1 wrong from a 'b').
    y_true = ["a", "a", "b"]
    y_pred = ["a", "a", "a"]
    res = compute_metrics(y_true, y_pred)
    # a: tp=2, fp=1 -> precision 2/3; recall 2/2 = 1.0
    assert res.per_class["a"]["precision"] == pytest.approx(2 / 3)
    assert res.per_class["a"]["recall"] == pytest.approx(1.0)
    # b: tp=0 -> precision 0, recall 0
    assert res.per_class["b"]["recall"] == 0.0
    assert res.per_class["b"]["support"] == 1.0


def test_compute_metrics_includes_never_predicted_class():
    """A class present only in y_true must still get a row + column."""
    from ragnar_analysis_framework.analyses.ml.evaluate import compute_metrics

    res = compute_metrics(["a", "c"], ["a", "a"])
    assert "c" in res.labels
    assert res.per_class["c"]["recall"] == 0.0


def test_format_eval_is_readable_text():
    from ragnar_analysis_framework.analyses.ml.evaluate import (
        compute_metrics,
        format_eval,
    )

    res = compute_metrics(["a", "b", "a"], ["a", "b", "b"])
    report = format_eval(res, title="My report")
    assert "My report" in report
    assert "confusion matrix" in report
    assert "accuracy" in report
    assert "per-class metrics" in report
    # Labels appear in the rendered grid.
    assert "a" in report and "b" in report
    # It's a multi-line, recordable block — not a repr.
    assert report.count("\n") > 5


def test_evaluate_runs_classifier_predict():
    """`evaluate(clf, X, y)` should call clf.predict and score the result."""
    from ragnar_analysis_framework.analyses.ml.evaluate import evaluate

    class FakeClf:
        classes_ = ["a", "b"]

        def predict(self, X):
            # Echo a fixed prediction per row index.
            return ["a", "b", "a"][: len(X)]

    res = evaluate(FakeClf(), [[0], [0], [0]], ["a", "b", "b"])
    assert res.n_samples == 3
    assert res.accuracy == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# binary_vector aggregation
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    """Embedder stub returning a fixed vector per fake function."""

    def __init__(self, dim, vectors):
        self.dim = dim
        self._vectors = vectors
        self.name = "fake"

    def embed_one(self, feats):
        return self._vectors[feats]


def test_binary_vector_aggregates_mean_max_std(monkeypatch):
    pytest.importorskip("numpy")
    import numpy as np

    from ragnar_analysis_framework.analyses.ml import dataset as ds_mod

    # Two functions with known 2-D vectors.
    v0 = (0.0, 4.0)
    v1 = (2.0, 0.0)
    embedder = _FakeEmbedder(dim=2, vectors={"f0": v0, "f1": v1})

    # Patch extract_binary_features (imported inside binary_vector) to return
    # our two fake "features" keys, which the fake embedder maps to vectors.
    monkeypatch.setattr(
        "ragnar_analysis_framework.analyses.ml.features.extract_binary_features",
        lambda bv, *, source: ["f0", "f1"],
    )

    vec = ds_mod.binary_vector(bv=object(), embedder=embedder)
    # Length is 3 * dim = 6 (mean | max | std).
    assert len(vec) == 6
    mat = np.array([v0, v1])
    expected = np.concatenate([mat.mean(0), mat.max(0), mat.std(0)])
    assert np.allclose(vec, expected)


def test_binary_vector_empty_binary_is_zero(monkeypatch):
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml import dataset as ds_mod

    embedder = _FakeEmbedder(dim=4, vectors={})
    monkeypatch.setattr(
        "ragnar_analysis_framework.analyses.ml.features.extract_binary_features",
        lambda bv, *, source: [],
    )
    vec = ds_mod.binary_vector(bv=object(), embedder=embedder)
    assert vec == tuple([0.0] * 12)  # 3 * dim


def test_build_from_functions_labels_and_skips(monkeypatch):
    """build_from_functions labels rows and skips falsy-labeled functions."""
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml import dataset as ds_mod
    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest

    digest = "a" * 64
    source = (digest, 0xF00)
    bv = type("View", (), {"image_base": source[1]})()
    monkeypatch.setattr(
        "ragnar_analysis_framework.core.identity.binary_sha256", lambda view: digest
    )

    class FakeFunc:
        def __init__(self, name):
            self.name = name

    class FakeFeats:
        """Hashable feats stub (so the dict-backed fake embedder can key on it)."""

        def __init__(self, name):
            self.binary = "bin"
            self.function_name = name
            self.function_start = 0x1000

        def __hash__(self):
            return hash(self.function_name)

        def __eq__(self, other):
            return getattr(other, "function_name", None) == self.function_name

    feats_keep = FakeFeats("keep")
    feats_drop = FakeFeats("drop")
    embedder = _FakeEmbedder(
        dim=2,
        vectors={feats_keep: (1.0, 0.0), feats_drop: (0.0, 1.0)},
    )
    embedder.artifact_manifest = lambda: FeatureManifest(
        "test-schema", "vector", "none", "fake", "1", None, 2
    )
    monkeypatch.setattr(
        "ragnar_analysis_framework.analyses.ml.features.extract_function_features",
        lambda fn, *, source: feats_keep if fn.name == "keep" else feats_drop,
    )

    funcs = [FakeFunc("keep"), FakeFunc("drop")]

    def label_fn(fn):
        return "good" if fn.name == "keep" else ""  # empty -> skipped

    ds = ds_mod.build_from_functions(
        bv=bv, functions=funcs, label_fn=label_fn, embedder=embedder
    )
    assert len(ds) == 1
    assert ds.y == ["good"]
    assert ds.X == [(1.0, 0.0)]
    assert ds.metadata[0]["function_name"] == "keep"
    assert ds.metadata[0]["binary_sha256"] == digest
    assert ds.metadata[0]["function_rva"] == 0x100
    assert ds.training_sources[0].function_rva == 0x100
