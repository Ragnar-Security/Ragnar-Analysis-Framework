"""Unit tests for `analyses.ml.embeddings`.

These tests run without `binaryninja` or `torch` installed. Inputs are
constructed in-test as `FunctionFeatures` dataclasses (the `FunctionFeatures`
schema is pure Python and importable without BN).
"""

from __future__ import annotations

import importlib.util
import math

import pytest

from ragnar_analysis_framework.analyses.ml.embeddings import (
    EmbeddingModel,
    FeatureHashEmbedding,
    FunctionEmbedding,
    TorchEmbedding,
    _l2_normalize,
    cosine_similarity,
)
from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures


def _make_features(
    *,
    binary: str = "/tmp/example.bin",
    function_name: str = "main",
    function_start: int = 0x1000,
    cfg_nodes: int = 1,
    cfg_edges: int = 0,
    cyclomatic_complexity: int = 1,
    callee_count: int = 0,
    string_ref_count: int = 0,
    llil: dict[str, int] | None = None,
    mlil: dict[str, int] | None = None,
    hlil: dict[str, int] | None = None,
) -> FunctionFeatures:
    return FunctionFeatures(
        binary=binary,
        function_name=function_name,
        function_start=function_start,
        cfg_nodes=cfg_nodes,
        cfg_edges=cfg_edges,
        cyclomatic_complexity=cyclomatic_complexity,
        callee_count=callee_count,
        string_ref_count=string_ref_count,
        llil_op_histogram=dict(llil or {}),
        mlil_op_histogram=dict(mlil or {}),
        hlil_op_histogram=dict(hlil or {}),
    )


# ---------------------------------------------------------------------------
# FeatureHashEmbedding
# ---------------------------------------------------------------------------


class TestFeatureHashEmbedding:
    def test_dim_matches_constructor(self):
        emb = FeatureHashEmbedding(dim=64)
        vec = emb.embed_one(_make_features())
        assert len(vec) == 64

    def test_returns_tuple_of_floats(self):
        emb = FeatureHashEmbedding(dim=32)
        vec = emb.embed_one(
            _make_features(llil={"LLIL_ADD": 2, "LLIL_RET": 1})
        )
        assert isinstance(vec, tuple)
        assert all(isinstance(x, float) for x in vec)

    def test_deterministic_same_input(self):
        emb = FeatureHashEmbedding(dim=64)
        feat = _make_features(
            llil={"LLIL_ADD": 3, "LLIL_CONST": 2},
            mlil={"MLIL_CALL": 1},
            cfg_nodes=5,
            cfg_edges=6,
        )
        v1 = emb.embed_one(feat)
        v2 = emb.embed_one(feat)
        assert v1 == v2

    def test_deterministic_across_fresh_instances(self):
        # Tests that the seed (not Python's randomized hash()) drives binning,
        # so two freshly-constructed instances in the same process produce
        # identical vectors. Approximates the "stable across runs" property.
        feat = _make_features(llil={"LLIL_ADD": 1, "LLIL_RET": 1})
        v1 = FeatureHashEmbedding(dim=64).embed_one(feat)
        v2 = FeatureHashEmbedding(dim=64).embed_one(feat)
        assert v1 == v2

    def test_l2_normalized(self):
        emb = FeatureHashEmbedding(dim=128)
        feat = _make_features(
            llil={"LLIL_ADD": 5, "LLIL_SUB": 2, "LLIL_RET": 1},
            mlil={"MLIL_CALL": 3},
            cfg_nodes=4,
            cfg_edges=5,
            callee_count=2,
        )
        vec = emb.embed_one(feat)
        norm_sq = sum(x * x for x in vec)
        assert math.isclose(norm_sq, 1.0, abs_tol=1e-9)

    def test_zero_features_yield_zero_vector(self):
        # A function with no scalars and no histogram contributions should
        # produce the zero vector — the embedder doesn't fabricate a norm.
        emb = FeatureHashEmbedding(dim=32)
        empty = _make_features(
            cfg_nodes=0,
            cfg_edges=0,
            cyclomatic_complexity=0,
            callee_count=0,
            string_ref_count=0,
        )
        vec = emb.embed_one(empty)
        assert len(vec) == 32
        assert all(x == 0.0 for x in vec)

    def test_dim_must_be_positive(self):
        with pytest.raises(ValueError):
            FeatureHashEmbedding(dim=0)
        with pytest.raises(ValueError):
            FeatureHashEmbedding(dim=-1)

    def test_seed_changes_binning(self):
        # Different seeds should generally produce different vectors; we
        # don't require strict inequality (rare hash coincidences), but at
        # least one bin should differ on a non-trivial input.
        feat = _make_features(llil={"LLIL_ADD": 1, "LLIL_RET": 1}, cfg_nodes=2)
        v1 = FeatureHashEmbedding(dim=64, seed=1).embed_one(feat)
        v2 = FeatureHashEmbedding(dim=64, seed=2).embed_one(feat)
        assert v1 != v2


class TestFeatureHashSimilarity:
    """Similarity behavior: overlapping histograms should be close.

    These thresholds are chosen empirically with dim=128 — they're loose
    enough to absorb the natural collision rate of feature-hashing but
    tight enough that a regression in the binning logic would flip them.
    """

    def test_overlapping_histograms_are_similar(self):
        emb = FeatureHashEmbedding(dim=128)
        feat_a = _make_features(
            function_name="a",
            llil={"LLIL_ADD": 5, "LLIL_CONST": 4, "LLIL_RET": 1},
            cfg_nodes=3,
            cfg_edges=3,
        )
        feat_b = _make_features(
            function_name="b",
            llil={"LLIL_ADD": 4, "LLIL_CONST": 5, "LLIL_RET": 1},
            cfg_nodes=3,
            cfg_edges=3,
        )
        sim = cosine_similarity(emb.embed_one(feat_a), emb.embed_one(feat_b))
        assert sim > 0.9, f"expected high similarity, got {sim}"

    def test_disjoint_histograms_are_dissimilar(self):
        emb = FeatureHashEmbedding(dim=128)
        feat_a = _make_features(
            function_name="a",
            llil={"LLIL_ADD": 10, "LLIL_CONST": 7},
            cfg_nodes=1,
            cfg_edges=0,
        )
        feat_b = _make_features(
            function_name="b",
            llil={"LLIL_FSQRT": 3, "LLIL_FMUL": 4, "LLIL_FDIV": 5},
            mlil={"MLIL_INTRINSIC": 2},
            cfg_nodes=8,
            cfg_edges=12,
        )
        sim = cosine_similarity(emb.embed_one(feat_a), emb.embed_one(feat_b))
        # Disjoint opcode sets share at most accidental bin collisions; the
        # scalar contributions overlap somewhat, so we use a generous bound.
        assert sim < 0.6, f"expected low similarity, got {sim}"

    def test_identical_features_are_perfectly_similar(self):
        emb = FeatureHashEmbedding(dim=128)
        feat = _make_features(
            llil={"LLIL_ADD": 2, "LLIL_RET": 1},
            cfg_nodes=2,
            cfg_edges=1,
        )
        sim = cosine_similarity(emb.embed_one(feat), emb.embed_one(feat))
        assert math.isclose(sim, 1.0, abs_tol=1e-9)


class TestEmbedMany:
    def test_one_record_per_input(self):
        emb = FeatureHashEmbedding(dim=32)
        feats = [
            _make_features(function_name="f0", function_start=0x1000),
            _make_features(function_name="f1", function_start=0x2000),
            _make_features(function_name="f2", function_start=0x3000),
        ]
        out = emb.embed_many(feats)
        assert len(out) == 3
        assert all(isinstance(e, FunctionEmbedding) for e in out)

    def test_metadata_carries_over(self):
        emb = FeatureHashEmbedding(dim=32)
        feat = _make_features(
            binary="/path/to/bin",
            function_name="my_func",
            function_start=0xDEADBEEF,
            llil={"LLIL_ADD": 1},
        )
        [out] = emb.embed_many([feat])
        assert out.binary == "/path/to/bin"
        assert out.function_name == "my_func"
        assert out.function_start == 0xDEADBEEF
        assert len(out.vector) == 32

    def test_embed_many_consumes_generator(self):
        emb = FeatureHashEmbedding(dim=16)
        gen = (
            _make_features(function_name=f"f{i}", function_start=i)
            for i in range(4)
        )
        out = emb.embed_many(gen)
        assert [e.function_name for e in out] == ["f0", "f1", "f2", "f3"]


class TestFunctionEmbeddingRecord:
    def test_is_frozen(self):
        e = FunctionEmbedding(
            binary="b", function_name="f", function_start=0, vector=(0.0,)
        )
        with pytest.raises(Exception):
            e.function_name = "other"  # type: ignore[misc]

    def test_is_hashable(self):
        # Hashable because `vector` is a tuple of floats — useful for
        # downstream deduplication and as dict keys.
        e = FunctionEmbedding(
            binary="b", function_name="f", function_start=0, vector=(0.1, 0.2)
        )
        {e}  # must not raise




def test_feature_hash_registered_factory_parity():
    from ragnar_analysis_framework.registry import resolve

    feat = _make_features(llil={"LLIL_ADD": 2, "LLIL_RET": 1}, cfg_nodes=3)
    factory = resolve("model", "feature-hash")
    via_registry = factory(dim=128, seed=42).embed_one(feat)
    direct = FeatureHashEmbedding(dim=128, seed=42).embed_one(feat)
    assert via_registry == direct

# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    def test_identical_normalized_vectors(self):
        v = (1.0, 0.0, 0.0)
        assert math.isclose(cosine_similarity(v, v), 1.0, abs_tol=1e-12)

    def test_orthogonal_normalized_vectors(self):
        a = (1.0, 0.0)
        b = (0.0, 1.0)
        assert math.isclose(cosine_similarity(a, b), 0.0, abs_tol=1e-12)

    def test_antiparallel_normalized_vectors(self):
        a = (1.0, 0.0)
        b = (-1.0, 0.0)
        assert math.isclose(cosine_similarity(a, b), -1.0, abs_tol=1e-12)

    def test_symmetric(self):
        a = (0.3, 0.4, 0.5)
        b = (0.1, 0.7, 0.2)
        assert math.isclose(
            cosine_similarity(a, b), cosine_similarity(b, a), abs_tol=1e-12
        )

    def test_bounded_in_unit_interval(self):
        # Property check: cosine of any pair lies in [-1, 1].
        pairs = [
            ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
            ((-1.0, 0.5), (0.5, -1.0)),
            ((0.7, 0.7), (0.7, 0.7)),
            ((1e-9, 1.0), (1.0, 1e-9)),
        ]
        for a, b in pairs:
            sim = cosine_similarity(a, b)
            assert -1.0 <= sim <= 1.0

    def test_zero_vector_returns_zero(self):
        # No "right" answer for cosine against the zero vector; we return 0
        # so callers don't have to special-case empty-feature functions.
        assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0
        assert cosine_similarity((1.0, 0.0), (0.0, 0.0)) == 0.0

    def test_empty_vector_returns_zero(self):
        assert cosine_similarity((), ()) == 0.0

    def test_dim_mismatch_raises(self):
        with pytest.raises(ValueError):
            cosine_similarity((1.0, 0.0), (1.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# TorchEmbedding
# ---------------------------------------------------------------------------


_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class TestTorchEmbedding:
    @pytest.mark.skipif(
        _TORCH_AVAILABLE,
        reason="torch is installed; can't test the missing-extra error path",
    )
    def test_raises_importerror_without_torch_and_with_model(self):
        # When the caller actually intends to use torch (provides a model),
        # we surface the missing-extra error eagerly at construction time.
        with pytest.raises(ImportError):
            TorchEmbedding(model=object(), dim=8)

    def test_construct_without_model_does_not_raise(self):
        # Scaffold case: the caller may construct an unbound TorchEmbedding
        # for type checks or to swap in a model later. Construction must
        # succeed regardless of torch availability, because we only need
        # torch when embedding is actually invoked.
        emb = TorchEmbedding(model=None, dim=16)
        assert emb.dim == 16
        assert emb.name == "torch"

    def test_embed_one_without_model_raises_notimplemented(self):
        emb = TorchEmbedding(model=None, dim=16)
        feat = _make_features()
        with pytest.raises(NotImplementedError):
            emb.embed_one(feat)

    def test_dim_must_be_positive(self):
        with pytest.raises(ValueError):
            TorchEmbedding(model=None, dim=0)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class TestEmbeddingModelProtocol:
    def test_feature_hash_conforms(self):
        # `runtime_checkable` Protocol — `isinstance` checks the method
        # surface. Useful as a smoke test that we didn't rename anything.
        emb = FeatureHashEmbedding(dim=8)
        assert isinstance(emb, EmbeddingModel)

    def test_torch_conforms(self):
        emb = TorchEmbedding(model=None, dim=8)
        assert isinstance(emb, EmbeddingModel)


# ---------------------------------------------------------------------------
# _l2_normalize
# ---------------------------------------------------------------------------


class TestL2Normalize:
    def test_known_vector_components_and_norm(self):
        # [3, 4] has L2 norm 5; normalized components are 0.6 and 0.8.
        result = _l2_normalize([3.0, 4.0])
        # (a) exact component values
        assert math.isclose(result[0], 0.6, abs_tol=1e-9)
        assert math.isclose(result[1], 0.8, abs_tol=1e-9)
        # (b) the output vector itself has unit L2 norm
        norm_sq = sum(x * x for x in result)
        assert math.isclose(norm_sq, 1.0, abs_tol=1e-9)
        # (c) zero vector is returned unchanged
        zero = _l2_normalize([0.0, 0.0])
        assert all(x == 0.0 for x in zero)
        assert isinstance(zero, tuple)
        # (d) return type is tuple, not list
        assert isinstance(result, tuple)
