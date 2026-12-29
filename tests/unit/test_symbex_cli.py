"""Headless dispatch contracts without a Binary Ninja runtime."""
import json
import signal
from contextlib import contextmanager

import pytest

from ragnar_analysis_framework.headless.cli import main
from ragnar_analysis_framework.symbex.run_types import (
    DiagnosticCode,
    ReplayOutcome,
    RunDiagnostic,
    RunProgress,
    SolvedInput,
    StopReason,
    SymbexFinding,
    SymbexRunResult,
)


@pytest.fixture
def case_file(tmp_path):
    path = tmp_path / "replay.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "request": {
            "binary_sha256": "a" * 64,
            "image_base": 0x400000,
            "bn_build": "123",
            "architecture": "x86_64",
            "abi": "sysv",
            "il": "llil",
            "function_address": 0x401000,
            "arguments": [{"kind": "scalar", "slot": 0, "name": "day", "bits": 8}],
            "find": [0x401020],
            "avoid": [],
            "budgets": {
                "max_steps": 16, "max_forks": 0, "max_loop_iters": 2, "max_depth": 0,
                "max_call_depth": 0, "max_solver_queries": 0, "solver_timeout_ms": 500,
            },
        },
        "inputs": {"day": 3},
    }), encoding="utf-8")
    return path


@pytest.fixture
def dispatch(monkeypatch):
    events = []

    @contextmanager
    def open_view():
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    view = open_view()
    monkeypatch.setattr("ragnar_analysis_framework.headless.load_binary", lambda _: view)
    monkeypatch.setattr("ragnar_analysis_framework.symbex.project.Project", lambda bv: bv)

    def install(run):
        def run_once(project, request, *, inputs, on_progress, is_cancelled):
            assert project is view
            events.append("run")
            return run(request, inputs, on_progress, is_cancelled)

        monkeypatch.setattr("ragnar_analysis_framework.symbex.runner.run_symbex", run_once)
        return events

    return install


def test_import_preserves_identity_inputs_and_emits_one_json(case_file, dispatch, capsys):
    def run(request, inputs, on_progress, is_cancelled):
        assert request.binary_sha256 == "a" * 64
        assert request.bn_build == "123"
        assert request.budgets.max_steps == 16
        assert inputs == (SolvedInput("day", 3),)
        assert not is_cancelled()
        progress = RunProgress(steps=3, found=1)
        on_progress(progress)
        finding = SymbexFinding(0, 0x401020, inputs, ReplayOutcome.MATCHED)
        return SymbexRunResult(
            request, StopReason.REPLAY_FINISHED, progress, findings=(finding,),
            replay_outcome=ReplayOutcome.MATCHED, replay_inputs=inputs,
        )

    events = dispatch(run)
    assert main(["symbex", "image", "--request", str(case_file), "--json"]) == 0
    assert events == ["open", "run", "close"]
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["schema_version"] == 1
    assert result["status"] == "FOUND"
    assert result["findings"][0]["target_address"] == 0x401020
    assert result["replay_inputs"] == {"day": 3}
    assert "steps=3" in captured.err


@pytest.mark.parametrize("override", [
    ["--find", "0x401020"], ["--avoid", "0x401020"], ["--arg", "0:int:3"],
    ["--max-steps", "16"], ["--max-loop-iters", "2"], ["--max-call-depth", "0"],
])
def test_import_rejects_direct_overrides_before_opening(case_file, override, monkeypatch, capsys):
    def unexpected_load(_):
        pytest.fail("An invalid argument combination opened a BinaryView")

    monkeypatch.setattr("ragnar_analysis_framework.headless.load_binary", unexpected_load)
    args = ["symbex", "image", "--request", str(case_file), "--json", *override]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert override[0] in captured.err and "--request" in captured.err


def test_malformed_import_names_file_without_opening_image(tmp_path, monkeypatch, capsys):
    path = tmp_path / "bad-case.json"
    path.write_text("invalid JSON", encoding="utf-8")

    def unexpected_load(_):
        pytest.fail("A malformed request opened a BinaryView")

    monkeypatch.setattr("ragnar_analysis_framework.headless.load_binary", unexpected_load)
    assert main(["symbex", "image", "--request", str(path), "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert path.name in captured.err


def test_sigint_polls_cancellation_and_restores_handler(case_file, dispatch, capsys):
    def run(request, inputs, on_progress, is_cancelled):
        assert not is_cancelled()
        signal.raise_signal(signal.SIGINT)
        assert is_cancelled()
        return SymbexRunResult(
            request, StopReason.CANCELLED, RunProgress(cancelled=1),
            replay_outcome=ReplayOutcome.NOT_RUN,
        )

    events = dispatch(run)
    previous = signal.getsignal(signal.SIGINT)
    assert main(["symbex", "image", "--request", str(case_file), "--json"]) == 4
    assert signal.getsignal(signal.SIGINT) == previous
    assert events == ["open", "run", "close"]
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "CANCELLED"
    assert result["replay_outcome"] == "NOT_RUN"


def test_runner_error_emits_structured_result_and_diagnostic(case_file, dispatch, capsys):
    def run(request, inputs, on_progress, is_cancelled):
        diagnostic = RunDiagnostic(DiagnosticCode.INVALID_REQUEST, "binary digest does not match")
        return SymbexRunResult(
            request, StopReason.ERROR, RunProgress(), diagnostics=(diagnostic,),
            replay_outcome=ReplayOutcome.NOT_RUN,
        )

    events = dispatch(run)
    assert main(["symbex", "image", "--request", str(case_file), "--json"]) == 2
    assert events == ["open", "run", "close"]
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "ERROR"
    assert "invalid_request" in captured.err and "binary digest does not match" in captured.err


def test_human_miss_describes_only_supplied_input(case_file, dispatch, capsys):
    def run(request, inputs, on_progress, is_cancelled):
        return SymbexRunResult(
            request, StopReason.REPLAY_FINISHED, RunProgress(deadended=1),
            replay_outcome=ReplayOutcome.MISMATCH, replay_inputs=inputs,
        )

    dispatch(run)
    assert main(["symbex", "image", "--request", str(case_file)]) == 3
    captured = capsys.readouterr()
    assert "supplied input" in captured.out
    assert "other inputs were not tried" in captured.out
    assert "unreachable" not in (captured.out + captured.err).lower()


def test_export_cannot_overwrite_binary_via_path_alias(case_file, dispatch, tmp_path, capsys):
    binary = tmp_path / "image"
    binary.write_bytes(b"input image")
    directory = tmp_path / "subdirectory"
    directory.mkdir()
    alias = directory / ".." / binary.name

    def run(request, inputs, on_progress, is_cancelled):
        return SymbexRunResult(request, StopReason.BUDGET_LIMIT, RunProgress(cutoff=1))

    dispatch(run)
    assert main([
        "symbex", str(binary), "--request", str(case_file),
        "--export-request", str(alias), "--json",
    ]) == 2
    assert binary.read_bytes() == b"input image"
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "INCOMPLETE"
    assert "cannot export request" in captured.err
