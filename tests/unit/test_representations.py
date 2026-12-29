"""Unit tests for concrete ML representations."""

from __future__ import annotations

from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures
from ragnar_analysis_framework.analyses.ml.representations.vector import (
    VectorRepresentation,
)
from ragnar_analysis_framework.registry import resolve


def _make_features() -> FunctionFeatures:
    return FunctionFeatures(
        binary="/tmp/example.bin",
        function_name="main",
        function_start=0x1000,
        cfg_nodes=3,
        cfg_edges=2,
        cyclomatic_complexity=1,
        callee_count=4,
        string_ref_count=5,
        llil_op_histogram={"LLIL_RET": 1, "LLIL_ADD": 2},
        mlil_op_histogram={"MLIL_CALL": 3},
        hlil_op_histogram={},
    )


def test_vector_representation_flattens_function_features_deterministically():
    rep = VectorRepresentation().encode(_make_features(), None)

    assert rep.keys == (
        "scalar:cfg_nodes",
        "scalar:cfg_edges",
        "scalar:cyclomatic_complexity",
        "scalar:callee_count",
        "scalar:string_ref_count",
        "llil:LLIL_ADD",
        "llil:LLIL_RET",
        "mlil:MLIL_CALL",
    )
    assert rep.values == (3.0, 2.0, 1.0, 4.0, 5.0, 2.0, 1.0, 3.0)


def test_vector_representation_is_registered():
    assert resolve("representation", "vector") is VectorRepresentation


def test_feature_hash_embedding_parity_with_vector_representation():
    feat = _make_features()
    model = FeatureHashEmbedding(dim=64, seed=42)
    old_path = model.embed_one(feat)
    vector_rep = VectorRepresentation().encode(feat, None)
    new_path = model.embed_one(vector_rep)
    assert new_path == old_path


def test_feature_hash_embedding_golden_value():
    """Pin the embedding algorithm against a pre-verified golden output.

    This catches algorithm drift that the two-input-forms test above
    cannot: both code paths share the same flatten() call now, so they
    move together on any refactor. This test uses a hardcoded expected
    vector computed from the pre-refactor algorithm (dim=16, seed=42)
    and will fail if binning, normalization, or scalar inclusion changes.

    Golden value computed against FeatureHashEmbedding(dim=16, seed=42)
    on _make_features() (cfg_nodes=3, cfg_edges=2, cyclomatic_complexity=1,
    callee_count=4, string_ref_count=5, llil={LLIL_RET:1, LLIL_ADD:2},
    mlil={MLIL_CALL:3}, hlil={}).
    """
    import math

    feat = _make_features()
    vec = FeatureHashEmbedding(dim=16, seed=42).embed_one(feat)

    # Golden tuple — do NOT edit without also verifying against the
    # pre-refactor algorithm and updating this comment.
    expected = (
        0.30460384954008574,
        0.0,
        0.10153461651336192,
        0.0,
        0.0,
        0.0,
        0.30460384954008574,
        0.7107423155935334,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.20306923302672383,
        0.0,
        0.5076730825668095,
    )

    assert len(vec) == len(expected)
    for i, (got, want) in enumerate(zip(vec, expected)):
        assert math.isclose(got, want, abs_tol=1e-12), (
            f"bin {i}: got {got!r}, want {want!r}"
        )
