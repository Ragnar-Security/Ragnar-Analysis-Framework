"""Unit tests for `analyses.ml.pipelines`.

These tests run without `binaryninja` installed. Inputs are constructed
in-test as `FunctionFeatures` dataclasses; the BN-touching seam
(`extract_binary_features`) is monkeypatched where exercised so we can
verify per-binary error isolation in pure Python.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ragnar_analysis_framework.analyses.ml import pipelines as pipelines_module
from ragnar_analysis_framework.analyses.ml.embeddings import (
    FeatureHashEmbedding,
    FunctionEmbedding,
)
from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures, features_to_dict
from ragnar_analysis_framework.analyses.ml.pipelines import Pipeline


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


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
# process_features
# ---------------------------------------------------------------------------


class TestProcessFeatures:
    def test_returns_one_embedding_per_input(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=32))
        feats = [
            _make_features(function_name="f0", function_start=0x1000),
            _make_features(function_name="f1", function_start=0x2000),
            _make_features(function_name="f2", function_start=0x3000),
        ]
        out = p.process_features(feats)
        assert len(out) == 3
        assert all(isinstance(e, FunctionEmbedding) for e in out)
        # All produced embeddings are also appended to the index.
        assert len(p.index) == 3

    def test_grows_index_on_each_call(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=16))
        first = [_make_features(function_name="a", function_start=0x100)]
        second = [
            _make_features(function_name="b", function_start=0x200),
            _make_features(function_name="c", function_start=0x300),
        ]
        p.process_features(first)
        assert len(p.index) == 1
        p.process_features(second)
        assert len(p.index) == 3
        assert [e.function_name for e in p.index] == ["a", "b", "c"]

    def test_metadata_carries_over(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=32))
        [out] = p.process_features(
            [
                _make_features(
                    binary="/path/to/bin",
                    function_name="my_func",
                    function_start=0xDEADBEEF,
                    llil={"LLIL_ADD": 1},
                )
            ]
        )
        assert out.binary == "/path/to/bin"
        assert out.function_name == "my_func"
        assert out.function_start == 0xDEADBEEF
        assert len(out.vector) == 32

    def test_deterministic(self):
        """Same input twice -> same vectors (and same index contents).

        Determinism is a pipeline-level contract: nearest-neighbor
        rankings only stay reproducible across runs if the embedder
        feeds the same vector every time for the same `FunctionFeatures`.
        """
        feats = [
            _make_features(
                function_name="foo",
                llil={"LLIL_ADD": 3, "LLIL_CONST": 2},
                mlil={"MLIL_CALL": 1},
                cfg_nodes=5,
                cfg_edges=6,
            ),
            _make_features(
                function_name="bar",
                llil={"LLIL_RET": 1},
                cfg_nodes=2,
                cfg_edges=1,
            ),
        ]
        p1 = Pipeline(model=FeatureHashEmbedding(dim=64))
        p2 = Pipeline(model=FeatureHashEmbedding(dim=64))
        out1 = p1.process_features(feats)
        out2 = p2.process_features(feats)
        assert out1 == out2

    def test_consumes_generators(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=16))
        gen = (
            _make_features(function_name=f"f{i}", function_start=i)
            for i in range(4)
        )
        out = p.process_features(gen)
        assert [e.function_name for e in out] == ["f0", "f1", "f2", "f3"]

    def test_per_feature_embed_failure_is_isolated(self, monkeypatch):
        """One bad embedder call must not abort the whole sweep.

        Mirrors `test_features_isolation` for the embedding step: if
        `embed_one` raises on a single input, the loop should log and
        keep going so the surviving features still make it into the
        index.
        """
        p = Pipeline(model=FeatureHashEmbedding(dim=16))

        original = p.model.embed_one

        def maybe_explode(feat):
            if feat.function_name == "bad":
                raise RuntimeError("simulated embed failure")
            return original(feat)

        monkeypatch.setattr(p.model, "embed_one", maybe_explode)

        warnings: list[str] = []
        monkeypatch.setattr(
            pipelines_module, "_log_warn", lambda msg: warnings.append(msg)
        )

        feats = [
            _make_features(function_name="ok1", function_start=0x1000),
            _make_features(function_name="bad", function_start=0x2000),
            _make_features(function_name="ok2", function_start=0x3000),
        ]
        out = p.process_features(feats)
        assert [e.function_name for e in out] == ["ok1", "ok2"]
        assert len(p.index) == 2
        assert any("bad" in msg for msg in warnings)


# ---------------------------------------------------------------------------
# process_binary
# ---------------------------------------------------------------------------


class _FakeBinaryView:
    """Minimal `BinaryView` stand-in: just exposes `.functions`."""

    def __init__(self, functions):
        self.functions = list(functions)


def test_process_binary_isolates_per_function_failure(monkeypatch):
    """A bad function in `bv.functions` must not abort the bv-wide sweep.

    The `extract_binary_features` helper already isolates per-function
    extraction failures (see `tests/unit/test_features_isolation.py`);
    this test stitches the pipeline on top and confirms the surviving
    `FunctionFeatures` records still make it into the embedding pass.
    """
    good_feat = _make_features(function_name="ok", function_start=0x2000)

    # Replace `extract_binary_features` with a stub that simulates the
    # already-isolated behavior (one good record, one log-and-skip).
    monkeypatch.setattr(
        pipelines_module,
        "extract_binary_features",
        lambda bv: [good_feat],
    )

    p = Pipeline(model=FeatureHashEmbedding(dim=16))
    bv = _FakeBinaryView(functions=["bad", "ok"])
    out = p.process_binary(bv)
    assert len(out) == 1
    assert out[0].function_name == "ok"
    assert len(p.index) == 1


def test_process_binary_handles_extract_exception(monkeypatch):
    """A blow-up at the bv-wide level should log and return an empty list.

    `extract_binary_features` is supposed to catch per-function errors
    internally, but if something raises at a higher level (e.g. the
    `bv.functions` iterator itself), the pipeline must not propagate
    the exception out of `process_binary`.
    """

    def boom(bv):
        raise RuntimeError("simulated bv-level failure")

    monkeypatch.setattr(pipelines_module, "extract_binary_features", boom)

    warnings: list[str] = []
    monkeypatch.setattr(
        pipelines_module, "_log_warn", lambda msg: warnings.append(msg)
    )

    p = Pipeline(model=FeatureHashEmbedding(dim=16))
    out = p.process_binary(_FakeBinaryView([]))
    assert out == []
    assert p.index == []
    assert any("extract_binary_features" in msg for msg in warnings)


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


class TestQuery:
    def test_empty_index_returns_empty(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=8))
        # Synthesize a target that doesn't live in the index.
        target = FunctionEmbedding(
            binary="/x", function_name="t", function_start=0, vector=(1.0,) * 8
        )
        assert p.query(target, k=5) == []

    def test_returns_up_to_k_neighbors_sorted_desc(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=64))
        # Three very similar functions + one very different one.
        feats = [
            _make_features(
                function_name="t",
                function_start=0x1000,
                llil={"LLIL_ADD": 5, "LLIL_RET": 1},
                cfg_nodes=3,
                cfg_edges=2,
            ),
            _make_features(
                function_name="near1",
                function_start=0x2000,
                llil={"LLIL_ADD": 4, "LLIL_RET": 1},
                cfg_nodes=3,
                cfg_edges=2,
            ),
            _make_features(
                function_name="near2",
                function_start=0x3000,
                llil={"LLIL_ADD": 6, "LLIL_RET": 1},
                cfg_nodes=3,
                cfg_edges=2,
            ),
            _make_features(
                function_name="far",
                function_start=0x4000,
                llil={"LLIL_FSQRT": 3, "LLIL_FDIV": 2},
                cfg_nodes=8,
                cfg_edges=12,
            ),
        ]
        p.process_features(feats)
        target = p.index[0]  # the "t" embedding

        results = p.query(target, k=2)
        assert len(results) == 2
        # Sorted descending by similarity.
        assert results[0][1] >= results[1][1]
        # The two near* neighbors should win over `far`.
        names = {emb.function_name for emb, _ in results}
        assert "far" not in names

    def test_excludes_target_self(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=32))
        feats = [
            _make_features(function_name="a", function_start=0x100),
            _make_features(function_name="b", function_start=0x200),
        ]
        p.process_features(feats)
        target = p.index[0]
        results = p.query(target, k=10)
        # Even with k larger than the index, the target must be excluded.
        keys = {(e.binary, e.function_start) for e, _ in results}
        assert (target.binary, target.function_start) not in keys

    def test_excludes_target_self_even_if_duplicate_appended(self):
        """A re-embedded copy of the same function must still be excluded.

        Identity is `(binary, function_start)`, not Python `is` — adding
        the same function twice into the index (which is allowed; the
        index is not deduplicated) and then querying it should still
        produce no self matches.
        """
        p = Pipeline(model=FeatureHashEmbedding(dim=16))
        feat = _make_features(function_name="a", function_start=0x100)
        p.process_features([feat])
        p.process_features([feat])  # appended twice
        assert len(p.index) == 2
        results = p.query(p.index[0], k=5)
        # Both copies share the same (binary, function_start), so both
        # are excluded — no results.
        assert results == []

    def test_skips_manually_inserted_in_memory_row_of_wrong_dimension(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=8))
        p.process_features(
            [_make_features(function_name="a", function_start=0x100)]
        )
        # Direct list mutation bypasses artifact validation.
        stale = FunctionEmbedding(
            binary="/x",
            function_name="stale",
            function_start=0x500,
            vector=(1.0,) * 16,  # wrong dim
        )
        p.index.append(stale)
        target = p.index[0]
        results = p.query(target, k=5)
        names = {e.function_name for e, _ in results}
        assert "stale" not in names

    def test_k_zero_returns_empty(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=8))
        p.process_features(
            [_make_features(function_name="a", function_start=0x100)]
        )
        target = p.index[0]
        assert p.query(target, k=0) == []


# ---------------------------------------------------------------------------
# query_by_function
# ---------------------------------------------------------------------------


class TestQueryByFunction:
    def test_raises_keyerror_on_unknown(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=8))
        p.process_features(
            [_make_features(function_name="a", function_start=0x100)]
        )
        with pytest.raises(KeyError):
            p.query_by_function("/missing", 0xDEAD, k=3)

    def test_resolves_by_binary_and_start(self):
        p = Pipeline(model=FeatureHashEmbedding(dim=32))
        feats = [
            _make_features(
                binary="/bin/a",
                function_name="f1",
                function_start=0x1000,
                llil={"LLIL_ADD": 2},
            ),
            _make_features(
                binary="/bin/a",
                function_name="f2",
                function_start=0x2000,
                llil={"LLIL_ADD": 2},
            ),
            _make_features(
                binary="/bin/b",
                function_name="f1",
                function_start=0x1000,
                llil={"LLIL_FSQRT": 5},
            ),
        ]
        p.process_features(feats)
        # Two binaries share `(function_name="f1", function_start=0x1000)`
        # but the `binary` field is the disambiguator.
        results = p.query_by_function("/bin/b", 0x1000, k=3)
        names = {(e.binary, e.function_start) for e, _ in results}
        assert ("/bin/b", 0x1000) not in names  # target excluded
        assert ("/bin/a", 0x1000) in names or ("/bin/a", 0x2000) in names


# ---------------------------------------------------------------------------
# save_index / load_index round-trip
# ---------------------------------------------------------------------------


class TestSaveLoadIndex:
    def test_offline_feature_round_trip_preserves_relocated_identity(self, tmp_path):
        source = "1" * 64
        target = replace(_make_features(), binary_sha256=source, function_rva=0x210)
        # Identical paths, names and VAs do not identify functions across different files.
        other = replace(target, binary_sha256="2" * 64)
        p = Pipeline(dim=16)
        p.process_features(
            FunctionFeatures(**json.loads(json.dumps(features_to_dict(row))))
            for row in (target, other)
        )
        out = tmp_path / "index.jsonl"
        p.save_index(out)

        loaded = Pipeline(dim=16)
        loaded.load_index(out)
        relocated = replace(target, binary="/different/path", function_start=0x90210)
        [query] = Pipeline(dim=16).process_features([relocated])
        assert loaded.index[0].binary_sha256 == source
        assert loaded.index[0].function_rva == 0x210
        assert [(row.binary_sha256, score) for row, score in loaded.query(query)] == [
            ("2" * 64, pytest.approx(1.0)),
        ]

    def test_round_trip_preserves_index(self, tmp_path):
        p = Pipeline(model=FeatureHashEmbedding(dim=16))
        feats = [
            _make_features(function_name="a", function_start=0x100),
            _make_features(
                function_name="b",
                function_start=0x200,
                llil={"LLIL_ADD": 3},
            ),
            _make_features(
                function_name="c",
                function_start=0x300,
                mlil={"MLIL_CALL": 2},
            ),
        ]
        p.process_features(
            replace(feat, binary_sha256="a" * 64, function_rva=feat.function_start)
            for feat in feats
        )

        out = tmp_path / "index.jsonl"
        p.save_index(out)
        assert out.exists()

        loaded = Pipeline(model=FeatureHashEmbedding(dim=16))
        loaded.load_index(out)

        assert loaded.index == p.index

    def test_same_dimension_different_seed_is_rejected(self, tmp_path):
        origin = Pipeline(model=FeatureHashEmbedding(dim=8, seed=33))
        origin.process_features([
            replace(_make_features(), binary_sha256="b" * 64, function_rva=0x100)
        ])
        out = tmp_path / "index.jsonl"
        origin.save_index(out)

        p = Pipeline(model=FeatureHashEmbedding(dim=8, seed=34))
        with pytest.raises(ValueError, match="seed"):
            p.load_index(out)
        assert not p.index

    @pytest.mark.parametrize(
        "header",
        ["", '{"vector":[0,0]}', '{"format":"raf-embedding-index","version":2}', "{invalid"],
    )
    def test_invalid_or_legacy_header_is_rejected(self, tmp_path, header):
        out = tmp_path / "index.jsonl"
        out.write_text(header, encoding="utf-8")
        p = Pipeline(dim=2)
        with pytest.raises(ValueError, match="header"):
            p.load_index(out)

    @pytest.mark.parametrize(
        ("field", "bad"),
        [
            ("binary_sha256", "f" * 63),
            ("function_rva", None),
            ("function_rva", -1),
            ("function_rva", 0x2000),
            ("function_rva", True),
            ("vector", [0.0]),
            ("vector", [0.0, float("nan")]),
        ],
    )
    def test_invalid_row_does_not_replace_index(self, tmp_path, field, bad):
        p = Pipeline(dim=2)
        expected = p.process_features([
            replace(_make_features(), binary_sha256="c" * 64, function_rva=0x40)
        ])
        out = tmp_path / "index.jsonl"
        p.save_index(out)
        header, row_text = out.read_text(encoding="utf-8").splitlines()
        row = json.loads(row_text)
        row[field] = bad
        out.write_text(f"{header}\n{json.dumps(row)}\n", encoding="utf-8")

        with pytest.raises(ValueError, match="row"):
            p.load_index(out)
        assert p.index == expected

    def test_save_refuses_unidentified_function_without_overwriting_file(self, tmp_path):
        p = Pipeline(dim=8)
        p.process_features([_make_features(function_name="unidentified")])
        out = tmp_path / "index.jsonl"
        out.write_text("previous", encoding="utf-8")

        with pytest.raises(ValueError, match="unidentified.*source"):
            p.save_index(out)
        assert out.read_text(encoding="utf-8") == "previous"

    def test_empty_versioned_artifact_replaces_index(self, tmp_path):
        p = Pipeline(dim=8)
        p.process_features([_make_features()])
        out = tmp_path / "index.jsonl"
        Pipeline(dim=8).save_index(out)

        p.load_index(out)
        assert not p.index

    def test_model_mutation_cannot_mislabel_existing_rows(self, tmp_path):
        model = FeatureHashEmbedding(dim=8)
        p = Pipeline(model=model)
        p.process_features([
            replace(_make_features(), binary_sha256="d" * 64, function_rva=0x100)
        ])
        model.seed = 7
        with pytest.raises(ValueError, match="seed"):
            p.save_index(tmp_path / "index.jsonl")


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_pipeline_module_importable_without_binaryninja():
    # Smoke test: the module imports cleanly in a BN-less environment.
    # (We've been importing `pipelines_module` at the top of this file
    # already, so reaching this assertion means the import succeeded.)
    from ragnar_analysis_framework.analyses.ml import pipelines

    assert hasattr(pipelines, "Pipeline")




def test_pipeline_default_resolves_registry_model_and_threads_dim():
    p = Pipeline(dim=17)
    assert isinstance(p.model, FeatureHashEmbedding)
    assert p.model.dim == 17


def test_pipeline_query_delegates_to_linear_index():
    p = Pipeline(model=FeatureHashEmbedding(dim=2))
    target = FunctionEmbedding(binary="/x", function_name="t", function_start=1, vector=(1.0, 0.0))
    other = FunctionEmbedding(binary="/x", function_name="o", function_start=2, vector=(1.0, 0.0))
    p.index.extend([target, other])
    # No manual re-sync needed: p.index IS p._index_impl.items (same list).
    assert [emb.function_name for emb, _ in p.query(target, k=1)] == ["o"]

def test_default_model_is_feature_hash():
    p = Pipeline()
    assert isinstance(p.model, FeatureHashEmbedding)
    assert p.index == []


def test_pipeline_index_kwarg_seeds_index_and_query_sees_it():
    """Pipeline(index=[...]) must seed the index and have query see it.

    Regression test for the constructor kwarg that the property conversion
    dropped (documented in root.reference.public-api.md as
    Pipeline(model=..., index=[])).
    """
    seed = FunctionEmbedding(
        binary="/seed", function_name="seeded", function_start=0x1000,
        vector=(1.0, 0.0),
    )
    other = FunctionEmbedding(
        binary="/seed", function_name="other", function_start=0x2000,
        vector=(0.0, 1.0),
    )
    p = Pipeline(model=FeatureHashEmbedding(dim=2), index=[seed, other])

    # .index returns the seeded list, not an empty one.
    assert len(p.index) == 2
    assert p.index[0].function_name == "seeded"

    # query sees the seeded embeddings.
    results = p.query(seed, k=5)
    names = [e.function_name for e, _ in results]
    assert "other" in names
