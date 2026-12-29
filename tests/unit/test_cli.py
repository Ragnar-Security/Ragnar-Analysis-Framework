"""Unit tests for the headless CLI.

These run without `binaryninja` installed. The CLI's BN-touching seams
(`load_binary`, `extract_binary_features`) are monkeypatched so we
exercise argparse plumbing, glob expansion, and output routing in pure
Python.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace

import pytest

from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures
from ragnar_analysis_framework.headless import cli as cli_module


# ---------------------------------------------------------------------------
# Argparse surface
# ---------------------------------------------------------------------------


class TestArgparseSurface:
    def test_features_requires_at_least_one_path(self, capsys):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["features"])
        # argparse exits 2 on usage errors.
        assert ei.value.code == 2
        captured = capsys.readouterr()
        # The error message mentions the missing positional.
        assert "paths" in captured.err or "required" in captured.err

    def test_features_rejects_unknown_format(self):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["features", "/nonexistent", "--format", "xml"])
        assert ei.value.code == 2

    def test_features_accepts_jsonl_format(self, monkeypatch, capsys):
        # Stub the BN seams so we don't actually try to load anything.
        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", lambda path: []
        )
        # Even with no output, the path must be syntactically valid.
        rc = cli_module.main(
            ["features", "tests", "--format", "jsonl"]
        )
        # tests/ exists but resolves to a directory; _iter_features_for_path
        # is stubbed to return [], so we expect "no binary produced output".
        assert rc == 1

    def test_features_accepts_parquet_format(self, monkeypatch, tmp_path):
        # Parquet runs fast-fail on missing pyarrow before any iteration,
        # so this test needs pyarrow present to verify the argparse path
        # alone. If pyarrow isn't installed locally, skip — the fast-fail
        # behavior itself is covered by
        # `test_missing_pyarrow_fast_fails_before_iterating_binaries`.
        pytest.importorskip("pyarrow")
        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", lambda path: []
        )
        rc = cli_module.main(
            [
                "features",
                "tests",
                "--format",
                "parquet",
                "--output",
                str(tmp_path / "out.parquet"),
            ]
        )
        assert rc == 1

    def test_top_level_help_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["--help"])
        assert ei.value.code == 0
        out = capsys.readouterr().out
        assert "features" in out

    def test_features_help_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["features", "--help"])
        assert ei.value.code == 0
        out = capsys.readouterr().out
        assert "paths" in out
        assert "--format" in out




def test_resolve_model_defaults_to_feature_hash_and_threads_dim():
    model = cli_module._resolve_model(None, 23)
    assert model.name == "feature-hash"
    assert model.dim == 23


def test_resolve_model_accepts_explicit_name():
    model = cli_module._resolve_model("feature-hash", 31)
    assert model.name == "feature-hash"
    assert model.dim == 31

# ---------------------------------------------------------------------------
# Glob expansion
# ---------------------------------------------------------------------------


class TestExpandPaths:
    def test_literal_missing_file_warns_and_skips(self, capsys):
        result = cli_module._expand_paths(["/definitely/not/here.bin"])
        assert result == []
        err = capsys.readouterr().err
        # _log_warn falls through to stderr when BN isn't importable.
        assert "does not exist" in err

    def test_glob_with_no_matches_warns_and_skips(self, capsys):
        result = cli_module._expand_paths(["/tmp/*.nonexistent_ext_xyz"])
        assert result == []
        err = capsys.readouterr().err
        assert "matched no files" in err

    def test_literal_existing_files_pass_through(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"")
        b.write_bytes(b"")
        result = cli_module._expand_paths([str(a), str(b)])
        assert sorted(p.name for p in result) == ["a.bin", "b.bin"]

    def test_glob_with_matches(self, tmp_path):
        for name in ("one.bin", "two.bin", "skip.txt"):
            (tmp_path / name).write_bytes(b"")
        result = cli_module._expand_paths([str(tmp_path / "*.bin")])
        assert sorted(p.name for p in result) == ["one.bin", "two.bin"]

    def test_dedupes_overlapping_patterns(self, tmp_path):
        a = tmp_path / "a.bin"
        a.write_bytes(b"")
        result = cli_module._expand_paths(
            [str(a), str(tmp_path / "*.bin")]
        )
        # Same file matched by both a literal and a glob → reported once.
        assert len(result) == 1
        assert result[0].name == "a.bin"


# ---------------------------------------------------------------------------
# Output dispatch
# ---------------------------------------------------------------------------


def _fake_feature(name: str = "f", start: int = 0x1000) -> FunctionFeatures:
    return FunctionFeatures(
        binary="/tmp/example.bin",
        function_name=name,
        function_start=start,
        cfg_nodes=1,
        cfg_edges=0,
        cyclomatic_complexity=1,
        callee_count=0,
        string_ref_count=0,
        llil_op_histogram={"LLIL_RET": 1},
        mlil_op_histogram={},
        hlil_op_histogram={},
    )


class TestJsonlDispatch:
    def test_write_jsonl_emits_one_valid_json_per_line(self):
        rows = [
            {"a": 1, "b": [1, 2]},
            {"a": 2, "b": []},
        ]
        buf = io.StringIO()
        n = cli_module._write_jsonl(rows, buf)
        assert n == 2
        lines = buf.getvalue().splitlines()
        assert len(lines) == 2
        decoded = [json.loads(line) for line in lines]
        assert decoded[0]["a"] == 1
        assert decoded[1]["b"] == []

    def test_features_command_writes_jsonl_to_stdout(
        self, monkeypatch, tmp_path, capsys
    ):
        # Create one real file so _expand_paths returns something.
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")

        def fake_iter(path):
            assert path.name == "example.bin"
            return [_fake_feature("main"), _fake_feature("helper", 0x2000)]

        monkeypatch.setattr(cli_module, "_iter_features_for_path", fake_iter)

        rc = cli_module.main(["features", str(binpath)])
        assert rc == 0

        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if line.strip()]
        assert len(lines) == 2
        decoded = [json.loads(line) for line in lines]
        names = {row["function_name"] for row in decoded}
        assert names == {"main", "helper"}
        # Schema sanity: a histogram field round-trips as a dict.
        assert decoded[0]["llil_op_histogram"] == {"LLIL_RET": 1}

    def test_features_command_writes_jsonl_to_file(
        self, monkeypatch, tmp_path
    ):
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        out_path = tmp_path / "out.jsonl"

        monkeypatch.setattr(
            cli_module,
            "_iter_features_for_path",
            lambda path: [_fake_feature("only")],
        )

        rc = cli_module.main(
            ["features", str(binpath), "--output", str(out_path)]
        )
        assert rc == 0
        contents = out_path.read_text().splitlines()
        assert len(contents) == 1
        assert json.loads(contents[0])["function_name"] == "only"

    def test_features_command_returns_nonzero_when_no_output(
        self, monkeypatch, tmp_path, capsys
    ):
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", lambda path: []
        )
        rc = cli_module.main(["features", str(binpath)])
        assert rc == 1

    def test_per_binary_failure_does_not_abort_whole_run(
        self, monkeypatch, tmp_path, capsys
    ):
        bin_bad = tmp_path / "bad.bin"
        bin_good = tmp_path / "good.bin"
        bin_bad.write_bytes(b"")
        bin_good.write_bytes(b"")

        def fake_iter(path):
            if path.name == "bad.bin":
                return []  # simulate a load/extract failure
            return [_fake_feature("ok")]

        monkeypatch.setattr(cli_module, "_iter_features_for_path", fake_iter)
        rc = cli_module.main(["features", str(bin_bad), str(bin_good)])
        assert rc == 0
        out = capsys.readouterr().out
        decoded = [json.loads(line) for line in out.splitlines() if line.strip()]
        assert len(decoded) == 1
        assert decoded[0]["function_name"] == "ok"


# ---------------------------------------------------------------------------
# Parquet dispatch
# ---------------------------------------------------------------------------


class TestParquetDispatch:
    def test_missing_pyarrow_fast_fails_before_iterating_binaries(
        self, monkeypatch, tmp_path
    ):
        """Pyarrow-missing must abort BEFORE we start loading binaries.

        Discovering this mid-loop would silently discard features
        already extracted from earlier binaries . The check lives at the top of `_run_features`
        for the parquet format.
        """
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        out_path = tmp_path / "out.parquet"

        # Tripwire: if the CLI ever calls _iter_features_for_path on a
        # parquet run without pyarrow, this raises and fails the test.
        def tripwire(path):
            raise AssertionError(
                "must not iterate binaries when pyarrow is missing"
            )

        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", tripwire
        )

        # Use monkeypatch.setitem so cleanup is automatic on test exit
        # rather than a manual try/finally restoring sys.modules.
        import sys as _sys

        class _Boom:
            def __getattr__(self, name):
                raise ImportError("simulated missing pyarrow")

        monkeypatch.setitem(_sys.modules, "pyarrow", _Boom())
        monkeypatch.setitem(_sys.modules, "pyarrow.parquet", _Boom())

        with pytest.raises(SystemExit) as ei:
            cli_module.main(
                [
                    "features",
                    str(binpath),
                    "--format",
                    "parquet",
                    "--output",
                    str(out_path),
                ]
            )
        msg = str(ei.value)
        assert "ml" in msg and "parquet" in msg
        # Parquet output file should not exist — we bailed early.
        assert not out_path.exists()

    def test_parquet_write_failure_logs_and_exits_nonzero(
        self, monkeypatch, tmp_path, capsys
    ):
        """A schema-inference / write-time crash must not kill the CLI.

        We monkeypatch `pa.Table.from_pylist` to raise; the CLI should
        log via `_log_warn`, attempt a best-effort JSONL fallback, and
        exit with a non-zero code rather than letting the exception
        propagate out of `_write_parquet` and abort the whole run.
        """
        pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        out_path = tmp_path / "out.parquet"

        monkeypatch.setattr(
            cli_module,
            "_iter_features_for_path",
            lambda path: [_fake_feature("only")],
        )

        def boom(*args, **kwargs):
            raise RuntimeError("simulated schema-inference failure")

        # pyarrow's C-defined types reject attribute patching; targeting
        # the pure-Python `pq.write_table` is the easiest way to inject
        # a write-time failure.
        monkeypatch.setattr(pq, "write_table", boom)

        rc = cli_module.main(
            [
                "features",
                str(binpath),
                "--format",
                "parquet",
                "--output",
                str(out_path),
            ]
        )
        assert rc != 0
        err = capsys.readouterr().err
        # The failure path logs both the original error and the JSONL
        # fallback location through _log_warn (which falls through to
        # stderr in a non-BN environment).
        assert "parquet write failed" in err
        assert "simulated schema-inference failure" in err
        # Best-effort fallback: a JSONL sibling with the salvaged rows.
        fallback = tmp_path / "out.parquet.jsonl"
        assert fallback.exists()
        decoded = [
            json.loads(line)
            for line in fallback.read_text().splitlines()
            if line.strip()
        ]
        assert len(decoded) == 1
        assert decoded[0]["function_name"] == "only"


# ---------------------------------------------------------------------------
# `index` subcommand
# ---------------------------------------------------------------------------


class TestIndexSubcommand:
    """CLI surface for the `index` subcommand .

    These tests monkeypatch `_iter_features_for_path` so we never need
    `binaryninja` installed; we're exercising argparse plumbing + the
    `Pipeline` wiring, not the BN extraction path.
    """

    def test_index_help_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["index", "--help"])
        assert ei.value.code == 0
        out = capsys.readouterr().out
        assert "paths" in out
        assert "--save" in out

    def test_index_listed_in_top_level_help(self, capsys):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["--help"])
        assert ei.value.code == 0
        out = capsys.readouterr().out
        # Both subcommands should be visible at the top.
        assert "index" in out
        assert "features" in out

    def test_index_requires_at_least_one_path(self):
        with pytest.raises(SystemExit) as ei:
            cli_module.main(["index"])
        assert ei.value.code == 2

    def test_index_no_resolved_paths_returns_nonzero(self, capsys):
        rc = cli_module.main(["index", "/definitely/not/here.bin"])
        assert rc == 1
        err = capsys.readouterr().err
        assert "no input paths resolved" in err or "does not exist" in err

    def test_index_empty_features_returns_nonzero(self, monkeypatch, tmp_path):
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", lambda path: []
        )
        rc = cli_module.main(["index", str(binpath)])
        # Nothing was embedded -> nothing to save -> non-zero.
        assert rc == 1

    def test_index_save_writes_nonempty_jsonl(self, monkeypatch, tmp_path):
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        out_path = tmp_path / "index.jsonl"

        monkeypatch.setattr(
            cli_module,
            "_iter_features_for_path",
            lambda path: [
                replace(_fake_feature("alpha", 0x1000), binary_sha256="a" * 64, function_rva=0x10),
                replace(_fake_feature("beta", 0x2000), binary_sha256="a" * 64, function_rva=0x20),
            ],
        )

        rc = cli_module.main(
            ["index", str(binpath), "--save", str(out_path)]
        )
        assert rc == 0
        assert out_path.exists()

        lines = [
            line
            for line in out_path.read_text().splitlines()
            if line.strip()
        ]
        assert len(lines) == 3
        header = json.loads(lines[0])
        assert header["version"] == 1
        assert header["manifest"]["model"] == "feature-hash"
        assert header["manifest"]["seed"] == 0x42
        assert header["manifest"]["dim"] == 128
        for line, rva in zip(lines[1:], (0x10, 0x20)):
            row = json.loads(line)
            # Schema sanity: every saved row matches FunctionEmbedding's
            # serialized shape.
            assert set(row.keys()) == {
                "binary",
                "function_name",
                "function_start",
                "binary_sha256",
                "function_rva",
                "vector",
            }
            assert isinstance(row["vector"], list)
            # Default dim for the CLI is 128.
            assert len(row["vector"]) == 128
            assert row["binary_sha256"] == "a" * 64
            assert row["function_rva"] == rva

    def test_index_save_refuses_missing_source_identity(self, monkeypatch, tmp_path):
        binpath = tmp_path / "unknown.bin"
        binpath.write_bytes(b"")
        out = tmp_path / "index.jsonl"
        warnings = []
        monkeypatch.setattr(cli_module, "_log_warn", warnings.append)
        monkeypatch.setattr(
            cli_module, "_iter_features_for_path", lambda path: [_fake_feature("unknown", 0x1000)]
        )

        assert cli_module.main(["index", str(binpath), "--save", str(out)]) == 1
        assert not out.exists()
        assert any("source identity" in msg for msg in warnings)

    def test_index_without_save_still_iterates(self, monkeypatch, tmp_path):
        """Omitting `--save` should still build the in-memory index.

        The exit code is zero when at least one binary contributed; the
        index is just dropped on the floor at the end. This is the
        smoke-test mode.
        """
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")

        monkeypatch.setattr(
            cli_module,
            "_iter_features_for_path",
            lambda path: [_fake_feature("only", 0x1000)],
        )

        rc = cli_module.main(["index", str(binpath)])
        assert rc == 0

    def test_index_dim_flag_controls_vector_length(
        self, monkeypatch, tmp_path
    ):
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        out_path = tmp_path / "index.jsonl"

        monkeypatch.setattr(
            cli_module,
            "_iter_features_for_path",
            lambda path: [
                replace(_fake_feature("only", 0x1000), binary_sha256="b" * 64, function_rva=0x10),
            ],
        )

        rc = cli_module.main(
            [
                "index",
                str(binpath),
                "--dim",
                "32",
                "--save",
                str(out_path),
            ]
        )
        assert rc == 0
        header, row = map(json.loads, out_path.read_text().splitlines())
        assert header["manifest"]["dim"] == 32
        assert len(row["vector"]) == 32

    def test_registered_model_requires_provenance(self, monkeypatch, tmp_path):
        import ragnar_analysis_framework.registry as registry
        from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
        from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding

        class AnonymousModel(FeatureHashEmbedding):
            name = "unidentified"

        class CustomModel(FeatureHashEmbedding):
            name = "index-test-model"

            def artifact_manifest(self):
                return FeatureManifest(
                    feature_schema="function-features-v1",
                    representation="vector",
                    preprocessing="fixture-v1",
                    model=self.name,
                    model_version="2",
                    seed=self.seed,
                    dim=self.dim,
                )

        local = registry.Registry()
        local.register("model", CustomModel.name)(CustomModel)
        local.register("model", AnonymousModel.name)(AnonymousModel)
        monkeypatch.setattr(registry, "resolve", local.resolve)
        warnings = []
        monkeypatch.setattr(cli_module, "_log_warn", warnings.append)
        binary = tmp_path / "test.bin"
        binary.write_bytes(b"binary")
        feature = replace(
            _fake_feature("only", 0x1000),
            binary_sha256="a" * 64,
            function_rva=0x10,
        )
        monkeypatch.setattr(cli_module, "_iter_features_for_path", lambda path: [feature])
        out = tmp_path / "index.jsonl"
        args = ["index", str(binary), "--save", str(out), "--model"]

        assert cli_module.main([*args, AnonymousModel.name]) == 1
        assert any("artifact_manifest" in warning for warning in warnings)
        assert not out.exists()
        assert cli_module.main([*args, CustomModel.name]) == 0
        header = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        assert header["manifest"]["model"] == CustomModel.name
        assert header["manifest"]["model_version"] == "2"


# ---------------------------------------------------------------------------
# BN import failure / load_binary returning None → exit nonzero
# ---------------------------------------------------------------------------


class TestLoadBinaryNoneExitsNonzero:
    """Verify that every subcommand exits nonzero when load_binary returns None.

    Simulates the case where binaryninja is not importable (or BN refuses to
    load the file) by monkeypatching `_iter_features_for_path` (for features/
    index, which delegate to it) and `load_binary` (for emulate, which calls
    it directly). All tests are BN-less.
    """

    def test_features_exits_nonzero_when_load_binary_returns_none(
        self, monkeypatch, tmp_path
    ):
        """features subcommand must exit nonzero when load_binary returns None.

        Monkeypatch `_iter_features_for_path` to return [] (which is what
        happens when load_binary returns None inside it) and verify the exit
        code is nonzero.
        """
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        # Simulate load_binary returning None by making _iter_features_for_path
        # return empty (this is exactly what it does when load_binary is None).
        monkeypatch.setattr(cli_module, "_iter_features_for_path", lambda path: [])
        rc = cli_module.main(["features", str(binpath)])
        assert rc != 0, f"expected nonzero exit when binary fails to load, got {rc}"

    def test_index_exits_nonzero_when_load_binary_returns_none(
        self, monkeypatch, tmp_path
    ):
        """index subcommand must exit nonzero when load_binary returns None."""
        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        monkeypatch.setattr(cli_module, "_iter_features_for_path", lambda path: [])
        rc = cli_module.main(["index", str(binpath)])
        assert rc != 0, f"expected nonzero exit when binary fails to load, got {rc}"

    def test_emulate_exits_nonzero_when_load_binary_returns_none(
        self, monkeypatch, tmp_path
    ):
        """emulate subcommand must exit nonzero when load_binary returns None.

        Monkeypatches `ragnar_analysis_framework.headless.load_binary` so the
        test is BN-less. Uses a real file path so _expand_paths does not abort
        before reaching load_binary.
        """
        import ragnar_analysis_framework.headless as headless_pkg

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: None)
        rc = cli_module.main(["emulate", str(binpath)])
        assert rc != 0, f"expected nonzero exit when binary fails to load, got {rc}"


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_cli_module_importable_without_binaryninja():
    from ragnar_analysis_framework.headless import cli

    assert hasattr(cli, "main")


def test_headless_package_importable_without_binaryninja():
    from ragnar_analysis_framework import headless

    assert hasattr(headless, "load_binary")


def test_dunder_main_module_importable():
    # Importing the module must not actually invoke main() — the
    # `if __name__ == "__main__"` guard protects against that.
    import importlib

    mod = importlib.import_module("ragnar_analysis_framework.__main__")
    assert hasattr(mod, "main")


# ---------------------------------------------------------------------------
# Regression tests for the emulate subcommand
# ---------------------------------------------------------------------------
# All tests are BN-less: they monkeypatch load_binary to return a fake BV
# object that implements enough of the BN API to exercise the CLI.


def _make_fake_bv(
    *,
    functions_by_name=None,
    entry_point=0x4000,
    emulate_steps=1,
    truncated=False,
):
    """Return a context-manager-shaped fake BinaryView and a stubbed emulate pair.

    The returned bv object exposes:
    - ``get_functions_by_name(name)`` → the supplied list (default [])
    - ``entry_point`` → the supplied value (use ``None`` to simulate no entry)
    - ``__enter__`` / ``__exit__`` so ``with bv:`` works

    The stubbed analysis serializes the same shape as ``EmulatorResult``.
    """
    from types import SimpleNamespace

    functions_by_name = functions_by_name if functions_by_name is not None else {}

    class _FakeBV:
        def get_functions_by_name(self, name):
            return functions_by_name.get(name, [])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    bv = _FakeBV()
    # Allow setting entry_point as a plain attribute (None or int).
    bv.entry_point = entry_point  # type: ignore[attr-defined]

    evidence = {
        "type": "emulator",
        "schema_version": 1,
        "steps_executed": emulate_steps,
        "halted_at_step_budget": truncated,
        "halted_at_exit": False,
        "exit_code": None,
        "cancelled": False,
        "trace_truncated": False,
        "diagnostics": [],
        "trace": [],
        "final_registers": [],
    }
    fake_result = SimpleNamespace(to_dict=lambda: evidence)

    def _stub_emulate_function(*args, **kwargs):
        return fake_result

    def _stub_emulate_entry(*args, **kwargs):
        return fake_result

    return bv, _stub_emulate_function, _stub_emulate_entry


class TestEmulateSubcommandTruncationExitCode:
    """emulate subcommand must exit non-zero when step budget is hit.

    Before the fix, `_run_emulate` always returned 0 regardless of
    `result.halted_at_step_budget`.
    """

    def _run(self, monkeypatch, tmp_path, truncated: bool):
        import ragnar_analysis_framework.headless as headless_pkg
        import ragnar_analysis_framework.analyses.emulator as emulator_mod

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")

        fn_obj = object()  # opaque stand-in for a real Function
        bv, stub_fn, stub_entry = _make_fake_bv(
            functions_by_name={"main": [fn_obj]},
            truncated=truncated,
        )
        # Attach .name and .start so the progress print doesn't crash.
        from types import SimpleNamespace
        fn_ns = SimpleNamespace(name="main", start=0x1000)
        bv.get_functions_by_name = lambda name: [fn_ns] if name == "main" else []

        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: bv)
        monkeypatch.setattr(emulator_mod, "emulate_function", stub_fn)
        return cli_module.main(["emulate", str(binpath), "--function", "main"])

    def test_clean_return_exits_zero(self, monkeypatch, tmp_path):
        rc = self._run(monkeypatch, tmp_path, truncated=False)
        assert rc == 0, f"expected 0 on clean return, got {rc}"

    def test_truncated_run_exits_nonzero(self, monkeypatch, tmp_path, capsys):
        rc = self._run(monkeypatch, tmp_path, truncated=True)
        assert rc != 0, f"expected non-zero on truncated run, got {rc}"
        err = capsys.readouterr().err
        assert "halted_at_budget=True" in err


class TestEmulateSubcommandFunctionResolution:
    """Function-name resolution edge cases.

    (a) Zero matches: non-zero exit with clear error (was already handled;
        this test pins the behaviour as a regression guard).
    (b) Multiple matches: non-zero exit listing all candidates.
    """

    def test_zero_matches_exits_nonzero_with_message(
        self, monkeypatch, tmp_path, capsys
    ):
        import ragnar_analysis_framework.headless as headless_pkg

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        bv, _, _ = _make_fake_bv(functions_by_name={})  # no match
        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: bv)
        rc = cli_module.main(["emulate", str(binpath), "--function", "ghost"])
        assert rc != 0
        err = capsys.readouterr().err
        assert "ghost" in err

    def test_multiple_matches_exits_nonzero_and_lists_candidates(
        self, monkeypatch, tmp_path, capsys
    ):
        import ragnar_analysis_framework.headless as headless_pkg

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        # Two functions with the same name (overloads / multiple translation units).
        from types import SimpleNamespace
        fn_a = SimpleNamespace(name="foo", start=0x1000)
        fn_b = SimpleNamespace(name="foo", start=0x2000)
        bv, _, _ = _make_fake_bv(functions_by_name={"foo": [fn_a, fn_b]})
        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: bv)
        rc = cli_module.main(["emulate", str(binpath), "--function", "foo"])
        assert rc != 0
        err = capsys.readouterr().err
        # Both candidate addresses must appear in the error output.
        assert "0x1000" in err
        assert "0x2000" in err


class TestEmulateSubcommandEntryPointNone:
    """Crash from `bv.entry_point` dereference before None check.

    Before the fix, the format-string `f"entry_point=0x{bv.entry_point:x}"`
    was evaluated inline BEFORE any guard, so passing a BV with
    ``entry_point=None`` raised ``TypeError`` rather than producing a clean
    non-zero exit.
    """

    def test_none_entry_point_exits_nonzero_with_message(
        self, monkeypatch, tmp_path, capsys
    ):
        import ragnar_analysis_framework.headless as headless_pkg

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        bv, _, _ = _make_fake_bv(entry_point=None)
        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: bv)
        # Must NOT raise TypeError; must exit non-zero with a helpful message.
        rc = cli_module.main(["emulate", str(binpath)])
        assert rc != 0
        err = capsys.readouterr().err
        assert "entry point" in err or "entry_point" in err

    def test_none_entry_point_does_not_raise(self, monkeypatch, tmp_path):
        """Regression: must not propagate TypeError from the format string."""
        import ragnar_analysis_framework.headless as headless_pkg

        binpath = tmp_path / "example.bin"
        binpath.write_bytes(b"")
        bv, _, _ = _make_fake_bv(entry_point=None)
        monkeypatch.setattr(headless_pkg, "load_binary", lambda path: bv)
        # Any exception here (TypeError etc.) fails the test.
        rc = cli_module.main(["emulate", str(binpath)])
        assert isinstance(rc, int)
