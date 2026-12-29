"""Unit tests for pure helpers in `analyses.ml.features`.

These tests run without `binaryninja` installed; they exercise the
non-BN-dependent helpers and the dataclass schema only.
"""

from __future__ import annotations

import json

import pytest

from ragnar_analysis_framework.analyses.ml.features import (
    FunctionFeatures,
    _cyclomatic_complexity,
    _histogram_from_names,
    features_to_dict,
)


class TestCyclomaticComplexity:
    def test_straight_line_function(self):
        # 1 node, 0 edges → max(1, 0 - 1 + 2) = 1
        assert _cyclomatic_complexity(nodes=1, edges=0) == 1

    def test_single_if_branch(self):
        # Classic if/else: 4 nodes (entry, then, else, join), 4 edges
        # E - N + 2 = 4 - 4 + 2 = 2
        assert _cyclomatic_complexity(nodes=4, edges=4) == 2

    def test_loop(self):
        # Simple loop: 3 nodes, 3 edges → 3 - 3 + 2 = 2
        assert _cyclomatic_complexity(nodes=3, edges=3) == 2

    def test_empty_cfg_returns_zero(self):
        assert _cyclomatic_complexity(nodes=0, edges=0) == 0

    def test_negative_nodes_returns_zero(self):
        # Defensive: BN should never hand us negatives, but the contract holds.
        assert _cyclomatic_complexity(nodes=-1, edges=5) == 0

    def test_clamped_at_one_for_disconnected_or_degenerate(self):
        # Pathological: more nodes than edges + 2 would give 0 or negative.
        # The McCabe definition assumes a connected CFG; we clamp at 1.
        assert _cyclomatic_complexity(nodes=5, edges=0) == 1


class TestHistogramFromNames:
    def test_empty_iterable(self):
        assert _histogram_from_names([]) == {}

    def test_basic_counts(self):
        names = ["LLIL_ADD", "LLIL_ADD", "LLIL_CONST", "LLIL_RET"]
        assert _histogram_from_names(names) == {
            "LLIL_ADD": 2,
            "LLIL_CONST": 1,
            "LLIL_RET": 1,
        }

    def test_output_is_sorted_by_key(self):
        # Determinism: different input orderings produce identical dicts.
        a = _histogram_from_names(["B", "A", "C", "A"])
        b = _histogram_from_names(["A", "C", "A", "B"])
        assert a == b
        assert list(a.keys()) == ["A", "B", "C"]

    def test_accepts_generator(self):
        gen = (op for op in ["MLIL_CALL", "MLIL_CALL"])
        assert _histogram_from_names(gen) == {"MLIL_CALL": 2}


class TestFunctionFeaturesSchema:
    def _sample(self) -> FunctionFeatures:
        return FunctionFeatures(
            binary="/tmp/example.bin",
            function_name="main",
            function_start=0x1000,
            cfg_nodes=3,
            cfg_edges=3,
            cyclomatic_complexity=2,
            callee_count=1,
            string_ref_count=2,
            llil_op_histogram={"LLIL_ADD": 1},
            mlil_op_histogram={"MLIL_CALL": 1},
            hlil_op_histogram={},
        )

    def test_is_frozen(self):
        feat = self._sample()
        with pytest.raises(Exception):
            feat.function_name = "other"  # type: ignore[misc]

    def test_features_to_dict_round_trips_json(self):
        feat = self._sample()
        d = features_to_dict(feat)
        # Must be JSON-serializable without custom encoders.
        encoded = json.dumps(d)
        decoded = json.loads(encoded)
        assert decoded["function_name"] == "main"
        assert decoded["function_start"] == 0x1000
        assert decoded["llil_op_histogram"] == {"LLIL_ADD": 1}
        assert decoded["hlil_op_histogram"] == {}

    def test_default_histograms_are_empty_dicts(self):
        feat = FunctionFeatures(
            binary="b",
            function_name="f",
            function_start=0,
            cfg_nodes=0,
            cfg_edges=0,
            cyclomatic_complexity=0,
            callee_count=0,
            string_ref_count=0,
        )
        assert feat.llil_op_histogram == {}
        assert feat.mlil_op_histogram == {}
        assert feat.hlil_op_histogram == {}


def test_module_importable_without_binaryninja():
    """Confirm the public surface is reachable in a BN-less environment."""
    from ragnar_analysis_framework.analyses.ml import features

    assert hasattr(features, "FunctionFeatures")
    assert hasattr(features, "extract_function_features")
    assert hasattr(features, "extract_binary_features")
    assert hasattr(features, "features_to_dict")
