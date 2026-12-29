"""Unit tests for the linear ML embedding index."""

from __future__ import annotations

from ragnar_analysis_framework.analyses.ml.embeddings import FunctionEmbedding
from ragnar_analysis_framework.analyses.ml.index.linear import LinearIndex
from ragnar_analysis_framework.registry import resolve


def _emb(binary: str, name: str, start: int, vector: tuple[float, ...]) -> FunctionEmbedding:
    return FunctionEmbedding(binary=binary, function_name=name, function_start=start, vector=vector)


def test_linear_index_query_matches_pipeline_semantics():
    idx = LinearIndex()
    target = _emb("/b", "target", 0x1000, (1.0, 0.0))
    self_copy = _emb("/b", "target-copy", 0x1000, (1.0, 0.0))
    near = _emb("/b", "near", 0x2000, (0.8, 0.6))
    far = _emb("/b", "far", 0x3000, (0.0, 1.0))
    stale_dim = _emb("/b", "stale", 0x4000, (1.0, 0.0, 0.0))
    tie_a = _emb("/a", "tie-a", 0x1000, (1.0, 0.0))
    tie_b = _emb("/b", "tie-b", 0x0500, (1.0, 0.0))

    for item in [target, self_copy, near, far, stale_dim, tie_b, tie_a]:
        idx.add(item)

    results = idx.query(target, k=10)

    assert [emb.function_name for emb, _ in results] == ["tie-a", "tie-b", "near", "far"]
    assert "target" not in {emb.function_name for emb, _ in results}
    assert "target-copy" not in {emb.function_name for emb, _ in results}
    assert "stale" not in {emb.function_name for emb, _ in results}


def test_linear_index_respects_k_and_empty():
    idx = LinearIndex()
    target = _emb("/b", "target", 1, (1.0,))
    assert idx.query(target, k=5) == []
    idx.add(target)
    idx.add(_emb("/b", "other", 2, (1.0,)))
    assert [emb.function_name for emb, _ in idx.query(target, k=1)] == ["other"]
    assert idx.query(target, k=0) == []


def test_linear_index_is_registered():
    assert resolve("index", "linear") is LinearIndex
