"""Unit tests for the classification backends + dataset helpers.

These tests train REAL classifiers (sklearn + torch) on deterministic,
separable synthetic data and assert clearly-above-chance accuracy, plus a
persistence round-trip. Each backend is gated with `importorskip` so a bare
CI environment without the `ml` extra skips cleanly rather than erroring.

The module under test (`...ml.classify`) is importable WITHOUT the extra; we
verify that property in `test_classify_module_imports_without_extra` (which
runs unconditionally).
"""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from zipfile import ZipFile

import pytest


# ---------------------------------------------------------------------------
# BN-less / extra-less importability (runs unconditionally)
# ---------------------------------------------------------------------------


def test_classify_module_imports_without_extra():
    """`import ...ml.classify` must succeed even without numpy/sklearn/torch.

    The module body must not eagerly import the heavy deps; this import
    exercises that. (In this dev env the deps ARE installed, so this is a
    smoke check that nothing at module scope forces them.)
    """
    mod = importlib.import_module(
        "ragnar_analysis_framework.analyses.ml.classify"
    )
    assert hasattr(mod, "make_classifier")
    assert hasattr(mod, "available_backends")
    assert "random_forest" in mod.available_backends()
    assert "torch_mlp" in mod.available_backends()


def test_accuracy_score_pure_python():
    from ragnar_analysis_framework.analyses.ml.classify import accuracy_score

    assert accuracy_score(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert accuracy_score(["a", "b", "c", "d"], ["a", "x", "c", "x"]) == 0.5
    assert accuracy_score([], []) == 0.0


def test_synthetic_dataset_is_deterministic_and_shaped():
    """`synthetic` needs numpy; gate it but keep the assertions tight."""
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.dataset import synthetic

    ds1 = synthetic(n_per_class=10, n_classes=3, n_features=8, seed=7)
    ds2 = synthetic(n_per_class=10, n_classes=3, n_features=8, seed=7)
    assert len(ds1) == 30
    assert ds1.n_features == 8
    assert ds1.classes == ["class_0", "class_1", "class_2"]
    # Deterministic across constructions with the same seed.
    assert ds1.X == ds2.X
    assert ds1.y == ds2.y


def test_classifier_input_rejects_same_width_different_seed_preprocessing_and_level():
    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding

    manifest = FeatureManifest.for_model(FeatureHashEmbedding(dim=12))
    expected = ClassifierInput("function", manifest, 12)
    with pytest.raises(ValueError, match="seed"):
        expected.require_match(ClassifierInput("function", replace(manifest, seed=7), 12))
    with pytest.raises(ValueError, match="preprocessing"):
        expected.require_match(
            ClassifierInput("function", replace(manifest, preprocessing="different"), 12)
        )
    pooled = ClassifierInput("binary", replace(manifest, dim=4), 12)
    with pytest.raises(ValueError, match="level"):
        expected.require_match(pooled)
    with pytest.raises(ValueError, match="width"):
        ClassifierInput("binary", manifest, 12)


def test_legacy_artifact_requires_retraining_even_with_local_trust(tmp_path):
    from ragnar_analysis_framework.analyses.ml.classify import load_classifier

    path = tmp_path / "old.joblib"
    path.write_bytes(b"\x80\x04}\x94.")
    with pytest.raises(ValueError, match="retrain"):
        load_classifier(path, trust_local=True)


def test_artifact_checks_metadata_before_touching_backend(tmp_path):
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput, load_classifier

    path = tmp_path / "metadata-only.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "version": 1,
            "backend": "logreg",
            "backend_version": "1.7.2",
            "classes": ["a", "b"],
            "input": ClassifierInput("matrix", None, 12).to_dict(),
            "training_sources": [],
        }))
        archive.writestr("model", b"not an estimator")

    with pytest.raises(ValueError, match="trusted-local"):
        load_classifier(path)
    with pytest.raises(ValueError, match="level"):
        load_classifier(path, trust_local=True, expected_input=ClassifierInput.synthetic(12, 3))


def test_cli_eval_rejects_same_width_corpus_before_loading_binary(tmp_path, capsys):
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput
    from ragnar_analysis_framework.headless.cli import main

    path = tmp_path / "synthetic.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "version": 1,
            "backend": "logreg",
            "backend_version": "1.7.2",
            "classes": ["a", "b"],
            "input": ClassifierInput.synthetic(16, 0).to_dict(),
            "training_sources": [],
        }))
        archive.writestr("model", b"not an estimator")

    result = main([
        "classify", "eval", "--model", str(path), "--trust-local-model",
        "--corpus", "does-not-exist", "--dim", "16", "--level", "function",
    ])
    assert result == 1
    assert "level mismatch" in capsys.readouterr().err


def test_cli_sklearn_train_then_eval_requires_explicit_trust(tmp_path, capsys):
    pytest.importorskip("sklearn")
    from ragnar_analysis_framework.headless.cli import main

    path = tmp_path / "local.zip"
    assert main([
        "classify", "train", "--synthetic", "--backend", "logreg",
        "--seed", "4", "--model-out", str(path),
    ]) == 0
    capsys.readouterr()
    args = ["classify", "eval", "--model", str(path), "--synthetic", "--seed", "4"]
    assert main(args) == 1
    assert "trusted-local" in capsys.readouterr().err
    assert main(args + ["--trust-local-model"]) == 0
    assert "accuracy:" in capsys.readouterr().out


@pytest.mark.parametrize("level", ["function", "binary"])
def test_cli_corpus_reads_raw_digest_once_and_closes_view(tmp_path, monkeypatch, level):
    from argparse import Namespace
    from types import SimpleNamespace

    from ragnar_analysis_framework.analyses.ml import features
    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.headless.cli import _build_corpus_dataset

    image = tmp_path / "image.bin"
    image.write_bytes(b"not the raw image exposed by the loaded view")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({
        "image.bin": "binary", "image.bin::one": "a", "image.bin::two": "b",
    }), encoding="utf-8")
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    functions = [
        SimpleNamespace(name="one", start=0x401010),
        SimpleNamespace(name="two", start=0x401020),
    ]
    reads = []

    class View:
        view_type = "Raw"
        length = 3
        start = 0x100
        image_base = 0x401000
        active = False

        def __enter__(self):
            self.active = True
            return self

        def __exit__(self, *_):
            self.active = False

        def read(self, address, count):
            assert self.active
            reads.append((address, count))
            return b"abc"

    bv = View()
    bv.functions = functions

    def extract_function(fn, *, source):
        assert bv.active
        assert source == (digest, 0x401000)
        return features.FunctionFeatures(
            binary="image.bin", function_name=fn.name, function_start=fn.start,
            cfg_nodes=1, cfg_edges=0, cyclomatic_complexity=1, callee_count=0, string_ref_count=0,
        )

    def extract_binary(view, *, source):
        return [extract_function(fn, source=source) for fn in view.functions]

    monkeypatch.setattr("ragnar_analysis_framework.headless.load_binary", lambda _: bv)
    monkeypatch.setattr(features, "extract_function_features", extract_function)
    monkeypatch.setattr(features, "extract_binary_features", extract_binary)
    embedder = FeatureHashEmbedding(dim=5)
    spec = ClassifierInput.corpus(level, FeatureManifest.for_model(embedder))
    args = Namespace(corpus=[str(image)], labels=labels)
    dataset = _build_corpus_dataset(args, embedder, spec)
    assert reads == [(0x100, 3)]
    assert not bv.active
    assert dataset.n_features == (5 if level == "function" else 15)
    assert [row.binary_sha256 for row in dataset.training_sources] == [digest] * len(dataset)
    assert [row.function_rva for row in dataset.training_sources] == (
        [0x10, 0x20] if level == "function" else [None]
    )


def test_train_test_split_covers_every_class():
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.dataset import synthetic

    ds = synthetic(n_per_class=20, n_classes=3, n_features=8, seed=1)
    train, test = ds.train_test_split(test_size=0.25, seed=1)
    assert len(train) + len(test) == len(ds)
    # Every class is represented in both halves (stratified split).
    assert set(train.classes) == set(ds.classes)
    assert set(test.classes) == set(ds.classes)


# ---------------------------------------------------------------------------
# Shared training fixture
# ---------------------------------------------------------------------------


def _separable_split():
    """Build a clean, well-separated 3-class split for above-chance asserts."""
    from ragnar_analysis_framework.analyses.ml.dataset import synthetic

    ds = synthetic(n_per_class=80, n_classes=3, n_features=12, seed=3, spread=0.5)
    return ds.train_test_split(test_size=0.25, seed=3)


# ---------------------------------------------------------------------------
# sklearn backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator", ["random_forest", "svm", "logreg", "gradient_boosting"]
)
def test_sklearn_backends_train_above_chance(estimator):
    pytest.importorskip("sklearn")
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.classify import SklearnClassifier

    train, test = _separable_split()
    clf = SklearnClassifier(estimator)
    clf.fit(train.as_array(), train.y)

    assert sorted(clf.classes_) == ["class_0", "class_1", "class_2"]
    acc = clf.score(test.as_array(), test.y)
    # 3-class chance is ~0.33; clean separable data should be well above 0.8.
    assert acc > 0.8, f"{estimator} accuracy {acc:.3f} not above chance"


def test_sklearn_predict_proba_shape_and_columns():
    pytest.importorskip("sklearn")
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.classify import SklearnClassifier

    train, test = _separable_split()
    clf = SklearnClassifier("random_forest").fit(train.as_array(), train.y)
    proba = clf.predict_proba(test.as_array())
    assert proba.shape == (len(test), len(clf.classes_))
    # Each row is a probability distribution.
    import numpy as np

    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_sklearn_persistence_round_trip(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("numpy")
    pytest.importorskip("joblib")
    from ragnar_analysis_framework.analyses.ml.classify import (
        SklearnClassifier,
        load_classifier,
    )

    train, test = _separable_split()
    clf = SklearnClassifier("random_forest").fit(train.as_array(), train.y)
    before = clf.predict(test.as_array())

    path = tmp_path / "rf.joblib"
    clf.save(path)
    reloaded = SklearnClassifier.load(path, trust_local=True)
    assert reloaded.predict(test.as_array()) == before
    assert load_classifier(path, trust_local=True).predict(test.as_array()) == before
    with pytest.raises(ValueError, match="width"):
        reloaded.predict([[0.0]])


def test_sklearn_artifact_rejects_edited_metadata_and_backend_version(tmp_path):
    pytest.importorskip("sklearn")
    from ragnar_analysis_framework.analyses.ml.classify import SklearnClassifier, load_classifier

    train, _ = _separable_split()
    path = tmp_path / "original.zip"
    SklearnClassifier("logreg").fit(train.as_array(), train.y).save(path)
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("manifest.json"))
        payload = archive.read("model")

    for patch, error in [
        ({"classes": ["fake", "labels"]}, "does not match"),
        ({"backend_version": "0.0.0"}, "version"),
    ]:
        edited = tmp_path / "edited.zip"
        with ZipFile(edited, "w") as archive:
            archive.writestr("manifest.json", json.dumps({**metadata, **patch}))
            archive.writestr("model", payload)
        with pytest.raises(ValueError, match=error):
            load_classifier(edited, trust_local=True)


# ---------------------------------------------------------------------------
# torch backend
# ---------------------------------------------------------------------------


def test_torch_mlp_trains_above_chance():
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.classify import TorchMLPClassifier

    train, test = _separable_split()
    clf = TorchMLPClassifier(hidden_sizes=(32, 16), epochs=150, seed=0)
    clf.fit(train.as_array(), train.y)

    assert clf.classes_ == ["class_0", "class_1", "class_2"]
    acc = clf.score(test.as_array(), test.y)
    assert acc > 0.8, f"torch MLP accuracy {acc:.3f} not above chance"


def test_torch_mlp_predict_proba_softmax():
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    import numpy as np

    from ragnar_analysis_framework.analyses.ml.classify import TorchMLPClassifier

    train, test = _separable_split()
    clf = TorchMLPClassifier(hidden_sizes=(32, 16), epochs=120, seed=0).fit(
        train.as_array(), train.y
    )
    proba = clf.predict_proba(test.as_array())
    assert proba.shape == (len(test), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    # argmax of proba must agree with predict().
    pred_from_proba = [clf.classes_[i] for i in proba.argmax(axis=1)]
    assert pred_from_proba == clf.predict(test.as_array())


def test_torch_mlp_persistence_round_trip(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.classify import (
        TorchMLPClassifier,
        load_classifier,
    )

    train, test = _separable_split()
    clf = TorchMLPClassifier(hidden_sizes=(8,), epochs=1, seed=0).fit(
        train.as_array(), train.y, input_spec=train.input_spec
    )
    before = clf.predict(test.as_array(), input_spec=test.input_spec)

    path = tmp_path / "mlp.pt"
    clf.save(path)
    reloaded = TorchMLPClassifier.load(path)
    assert reloaded.predict(test.as_array(), input_spec=test.input_spec) == before
    assert load_classifier(path).predict(test.as_array(), input_spec=test.input_spec) == before
    with pytest.raises(ValueError, match="input spec"):
        reloaded.predict(test.as_array())


# ---------------------------------------------------------------------------
# make_classifier factory + error paths
# ---------------------------------------------------------------------------


def test_make_classifier_dispatches_backends():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    from ragnar_analysis_framework.analyses.ml.classify import (
        SklearnClassifier,
        TorchMLPClassifier,
        make_classifier,
    )

    assert isinstance(make_classifier("random_forest"), SklearnClassifier)
    assert isinstance(make_classifier("torch_mlp"), TorchMLPClassifier)


def test_make_classifier_rejects_unknown_backend():
    from ragnar_analysis_framework.analyses.ml.classify import make_classifier

    with pytest.raises(ValueError, match="unknown classifier backend"):
        make_classifier("nope")


def test_fit_rejects_1d_input():
    pytest.importorskip("sklearn")
    pytest.importorskip("numpy")
    from ragnar_analysis_framework.analyses.ml.classify import SklearnClassifier

    clf = SklearnClassifier("logreg")
    with pytest.raises(ValueError, match="2-D"):
        clf.fit([1.0, 2.0, 3.0], ["a"])
