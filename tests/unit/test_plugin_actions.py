"""Unit tests for `plugin._actions` — the headless-testable command helpers.

These tests are BN-less: `tests/unit/conftest.py` blocks all `binaryninja`
imports so the helpers are exercised without a BN license.  Fakes for
`bv` and `function` mirror the shapes used in `test_taint_presets.py`.

Coverage:

* `dangerous_flows_report` — positive case (system sink hit, report
  contains a finding); clean case (no-sink binary, clean-run message).
* `classify_function_report` — no model present -> returns the "train
  a model first" message without crashing; with a tiny trained sklearn
  model saved to a temp file -> returns a prediction line.
* `classify_binary_report` — no model present -> returns the "train a
  model first" message; with a saved model -> returns a prediction line.
* Light import-level check that `plugin.__init__` references the new
  commands (guarded so it doesn't import `binaryninja`).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Stitch the repo root onto sys.path so `import plugin._actions` works.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Shared fake infrastructure — same shapes as test_taint_presets.py
# ---------------------------------------------------------------------------


def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _make_reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_X86_64_REGS = {
    "rdi": _make_reg_info("rdi", 0, 8),
    "rsi": _make_reg_info("rsi", 0, 8),
    "rdx": _make_reg_info("rdx", 0, 8),
    "rcx": _make_reg_info("rcx", 0, 8),
}


@dataclass
class _FakeFunction:
    """List-shaped IL stand-in used by the taint engine."""

    instructions: list
    name: str = "handle"
    start: int = 0x1000
    parameter_vars: tuple = ("arg1",)

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


@dataclass
class _Callee:
    """Single-RET fake callee (engine pops straight back to the caller)."""

    name: str
    start: int = 0x4000

    def __post_init__(self):
        self.symbol = SimpleNamespace(short_name=self.name)
        self._body = [_make_inst("LLIL_RET")]

    def __getitem__(self, i):
        return self._body[i]

    def __len__(self):
        return len(self._body)


def _make_bv(
    callees: dict[int, Any] | None = None,
    arch_name: str = "x86_64",
    filename: str = "/tmp/fake.elf",
) -> SimpleNamespace:
    callees = callees or {}
    return SimpleNamespace(
        arch=SimpleNamespace(name=arch_name, regs=_X86_64_REGS),
        get_function_at=lambda addr: callees.get(addr),
        filename=filename,
    )


def _call_program(callee_addr: int = 0x4000) -> list:
    """`CALL <const_ptr callee_addr>; RET` — minimal sink-reaching body."""
    dest = _make_inst("LLIL_CONST_PTR", constant=callee_addr, size=8)
    return [
        _make_inst("LLIL_CALL", dest=dest, size=8),
        _make_inst("LLIL_RET"),
    ]


# ---------------------------------------------------------------------------
# Tests for dangerous_flows_report
# ---------------------------------------------------------------------------


class TestDangerousFlowsReport:
    def test_positive_command_injection_detected(self):
        """system(rdi) with a seeded rdi param -> report contains a finding."""
        from plugin._actions import dangerous_flows_report

        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        report = dangerous_flows_report(bv, fn)

        assert isinstance(report, str)
        assert len(report) > 0
        # The report must flag the command-injection finding.
        assert "Command Injection" in report or "DANGEROUS FLOW" in report
        assert "system" in report

    def test_clean_run_produces_no_findings_message(self):
        """A function that never calls a sink produces the clean-run message."""
        from plugin._actions import dangerous_flows_report

        # Build a body with only a RET — no call to any sink.
        bv = _make_bv({})
        fn = _FakeFunction([_make_inst("LLIL_RET")])

        report = dangerous_flows_report(bv, fn)

        assert isinstance(report, str)
        # The clean message confirms the analysis ran and found nothing.
        assert "no dangerous flows" in report.lower()

    def test_report_includes_memory_caveat(self):
        """Every report (positive or clean) must carry the memory-taint caveat."""
        from plugin._actions import dangerous_flows_report

        bv = _make_bv({})
        fn = _FakeFunction([_make_inst("LLIL_RET")])

        report = dangerous_flows_report(bv, fn)

        assert "register" in report.lower() or "memory" in report.lower(), (
            "caveat about register-only taint must always appear"
        )

    def test_vuln_classes_filter_restricts_to_subset(self):
        """Passing vuln_classes=[...] limits which presets run."""
        from plugin._actions import dangerous_flows_report

        # A strcpy call — buffer-overflow preset.
        bv = _make_bv({0x4000: _Callee("strcpy", start=0x4000)})
        fn = _FakeFunction(_call_program())

        # Run only command-injection — should NOT flag strcpy.
        report = dangerous_flows_report(
            bv, fn, vuln_classes=["command-injection"]
        )
        assert "no dangerous flows" in report.lower()

        # Run all presets (default) — should flag strcpy.
        report_all = dangerous_flows_report(bv, fn)
        assert "Buffer Overflow" in report_all or "strcpy" in report_all


# ---------------------------------------------------------------------------
# Tests for classify_function_report
# ---------------------------------------------------------------------------


class TestClassifyFunctionReport:
    def test_no_model_returns_clear_train_message(self, tmp_path):
        """When the model file does not exist, report says 'train one first'."""
        from plugin._actions import classify_function_report

        missing_path = str(tmp_path / "nonexistent_classifier.pkl")
        bv = _make_bv()
        fn = _FakeFunction([_make_inst("LLIL_RET")])

        result = classify_function_report(bv, fn, model_path=missing_path)

        assert isinstance(result, str)
        # Must reference the missing path and hint at training.
        assert missing_path in result
        assert "train" in result.lower() or "no trained" in result.lower()

    def test_env_var_controls_model_path(self, tmp_path, monkeypatch):
        """RAF_CLASSIFIER_MODEL env var is picked up before the default path."""
        from plugin._actions import classify_function_report, _resolve_model_path

        missing = str(tmp_path / "custom_model.pkl")
        monkeypatch.setenv("RAF_CLASSIFIER_MODEL", missing)

        resolved = _resolve_model_path()
        assert resolved == missing

        bv = _make_bv()
        fn = _FakeFunction([_make_inst("LLIL_RET")])
        result = classify_function_report(bv, fn)  # no model_path -> uses env
        assert missing in result

    def test_with_trained_model_returns_prediction(self, tmp_path, monkeypatch):
        """A local function artifact can supply a non-default embedding dimension."""
        pytest.importorskip("sklearn")

        from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
        from ragnar_analysis_framework.analyses.ml.classify import (
            ClassifierInput,
            SklearnClassifier,
            TrainingSource,
        )
        from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
        from plugin._actions import classify_function_report

        monkeypatch.setenv("RAF_CLASSIFIER_TRUST_LOCAL", "1")

        # Fake function: needs .name for the report header; the taint-engine
        # fakes are NOT used here — classify_function_report calls
        # extract_function_features(function), so we need a richer fake.
        # Use a stub that returns a minimal FunctionFeatures object so no
        # real BN call happens.
        import unittest.mock as mock
        from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures

        fake_feats = FunctionFeatures(
            binary="test.elf",
            function_name="main",
            function_start=0x1000,
            cfg_nodes=1,
            cfg_edges=0,
            cyclomatic_complexity=1,
            callee_count=0,
            string_ref_count=0,
        )
        embedder = FeatureHashEmbedding(dim=13)
        vector = embedder.embed_one(fake_feats)
        spec = ClassifierInput("function", FeatureManifest.for_model(embedder), 13)
        model_path = str(tmp_path / "function.zip")
        SklearnClassifier("logreg").fit(
            [vector, tuple(-v for v in vector)], ["alpha", "beta"],
            input_spec=spec,
            training_sources=[TrainingSource("a" * 64, 0), TrainingSource("a" * 64, 4)],
        ).save(model_path)

        bv = _make_bv()
        fn = SimpleNamespace(name="main")

        with mock.patch(
            "ragnar_analysis_framework.analyses.ml.features.extract_function_features",
            return_value=fake_feats,
        ):
            result = classify_function_report(bv, fn, model_path=model_path)

        assert isinstance(result, str)
        # Must contain a class prediction and a confidence score.
        assert "alpha" in result or "beta" in result
        assert "confidence=" in result


# ---------------------------------------------------------------------------
# Tests for classify_binary_report
# ---------------------------------------------------------------------------


class TestClassifyBinaryReport:
    def test_no_model_returns_clear_train_message(self, tmp_path):
        """When the model file does not exist, report says 'train one first'."""
        from plugin._actions import classify_binary_report

        missing_path = str(tmp_path / "no_clf.pkl")
        bv = _make_bv()

        result = classify_binary_report(bv, model_path=missing_path)

        assert isinstance(result, str)
        assert missing_path in result
        assert "train" in result.lower() or "no trained" in result.lower()

    def test_with_trained_model_returns_prediction(self, tmp_path, monkeypatch):
        """A binary artifact predicts on the actual pooling path at its declared width."""
        pytest.importorskip("sklearn")

        from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
        from ragnar_analysis_framework.analyses.ml.classify import (
            ClassifierInput,
            SklearnClassifier,
            TrainingSource,
        )
        from ragnar_analysis_framework.analyses.ml.dataset import binary_vector
        from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
        from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures
        from plugin._actions import classify_binary_report

        monkeypatch.setenv("RAF_CLASSIFIER_TRUST_LOCAL", "1")
        feats = FunctionFeatures(
            binary="sample.elf", function_name="main", function_start=0x1000,
            cfg_nodes=1, cfg_edges=0, cyclomatic_complexity=1, callee_count=0, string_ref_count=0,
        )
        monkeypatch.setattr(
            "ragnar_analysis_framework.analyses.ml.features.extract_binary_features",
            lambda _, *, source: [feats],
        )
        bv = _make_bv(filename="/tmp/sample.elf")
        embedder = FeatureHashEmbedding(dim=7)
        vector = binary_vector(bv, embedder)
        spec = ClassifierInput("binary", FeatureManifest.for_model(embedder), 21)
        model_path = str(tmp_path / "binary.zip")
        SklearnClassifier("logreg").fit(
            [vector, tuple(-v for v in vector)], ["benign", "other"],
            input_spec=spec,
            training_sources=[TrainingSource("a" * 64), TrainingSource("b" * 64)],
        ).save(model_path)
        result = classify_binary_report(bv, model_path=model_path)

        assert isinstance(result, str)
        assert "benign" in result or "other" in result
        assert "confidence=" in result


@pytest.mark.parametrize("mismatch", ["seed", "preprocessing", "binary", "synthetic", "matrix"])
def test_gui_rejects_incompatible_input_before_backend_or_extraction(tmp_path, mismatch):
    import json
    from dataclasses import replace
    from zipfile import ZipFile

    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from plugin._actions import classify_function_report

    features = FeatureManifest.for_model(FeatureHashEmbedding(dim=12))
    source = {"binary_sha256": "a" * 64, "function_rva": 0}
    if mismatch == "seed":
        spec = ClassifierInput("function", replace(features, seed=7), 12)
    elif mismatch == "preprocessing":
        spec = ClassifierInput("function", replace(features, preprocessing="different"), 12)
    elif mismatch == "binary":
        spec = ClassifierInput("binary", replace(features, dim=4), 12)
        source["function_rva"] = None
    elif mismatch == "synthetic":
        spec = ClassifierInput.synthetic(12, 0)
    else:
        spec = ClassifierInput("matrix", None, 12)

    path = tmp_path / "incompatible.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "version": 1,
            "backend": "logreg",
            "backend_version": "1.7.2",
            "classes": ["a", "b"],
            "input": spec.to_dict(),
            "training_sources": [source] if spec.level in ("function", "binary") else [],
        }))
        archive.writestr("model", b"not an estimator")
    result = classify_function_report(_make_bv(), SimpleNamespace(name="main"), model_path=str(path))
    assert (mismatch if mismatch in ("seed", "preprocessing") else "level mismatch") in result


# ---------------------------------------------------------------------------
# Light import-level check: plugin.__init__ references the new commands
# ---------------------------------------------------------------------------


class TestPluginInitReferencesNewCommands:
    def test_register_commands_source_mentions_new_commands(self):
        """plugin/__init__.py must import all three new command callbacks.

        We inspect the source text rather than importing the module (which
        would require `binaryninja`).  This guards against accidentally
        un-wiring a command.
        """
        init_path = _REPO_ROOT / "plugin" / "__init__.py"
        source = init_path.read_text(encoding="utf-8")

        for name in (
            "cmd_find_dangerous_flows",
            "cmd_classify_function",
            "cmd_classify_binary",
        ):
            assert name in source, (
                f"plugin/__init__.py must import/use {name!r} — "
                "did you forget to register the command?"
            )

    def test_actions_module_imports_without_binaryninja(self):
        """plugin._actions must be importable without binaryninja.

        The conftest already blocks binaryninja, so a clean import here
        proves the module respects the lazy-import policy.
        """
        import importlib

        mod = importlib.import_module("plugin._actions")
        assert hasattr(mod, "dangerous_flows_report")
        assert hasattr(mod, "classify_function_report")
        assert hasattr(mod, "classify_binary_report")

    def test_default_model_path_is_in_home_dir(self):
        """DEFAULT_MODEL_PATH must live under ~ so it's user-writable."""
        from plugin._actions import DEFAULT_MODEL_PATH

        home = os.path.expanduser("~")
        assert DEFAULT_MODEL_PATH.startswith(home), (
            f"DEFAULT_MODEL_PATH {DEFAULT_MODEL_PATH!r} must be under ~ ({home!r})"
        )
