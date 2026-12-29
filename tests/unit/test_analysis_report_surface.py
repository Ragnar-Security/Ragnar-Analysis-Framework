"""Report surface contracts using a benign call and a BN-free UI boundary."""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ragnar_analysis_framework.analyses import emulator, taint
from ragnar_analysis_framework import headless
from ragnar_analysis_framework.headless import analysis_cli, cli

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from plugin import analysis_reports  # noqa: E402


_BASE = 0x400000
_CALLER = 0x401010
_CALL = 0x401019
_CALLEE = 0x401030
_SHA256 = "a" * 64


class View:
    image_base = _BASE
    entry_point = _CALLER
    function = SimpleNamespace(start=_CALLER, name="choose_calendar_label")

    def get_function_at(self, address):
        return self.function if address == _CALLER else None

    def get_functions_by_name(self, name):
        return [self.function] if name == self.function.name else []

    def get_functions_containing(self, address):
        return [self.function] if address == _CALL else []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _location():
    return {"instruction_index": 7, "caller_function_address": _CALLER, "machine_address": _CALL}


def _evidence(kind):
    data = {
        "type": kind,
        "schema_version": 1,
        "steps_executed": 8,
        "halted_at_step_budget": False,
        "halted_at_exit": False,
        "cancelled": False,
        "trace_truncated": False,
        "diagnostics": [],
        "trace": [{"step": 7, **_location()}],
    }
    if kind == "taint":
        data["hits"] = [{
            "sink": {"symbol": "record_label", "arg_registers": ["rdi"]},
            "callee_name": "record_label",
            "callee_start": _CALLEE,
            "tainted_args": [["rdi", ["day"]]],
            **_location(),
        }]
    else:
        data["exit_code"] = None
        data["final_registers"] = [
            {"frame": None, "register": "rax", "value": 0},
            {"frame": 2, "register": "var_8", "value": 7},
        ]
    return data


@pytest.fixture
def bv(monkeypatch):
    view = View()
    monkeypatch.setattr(analysis_cli, "binary_sha256", lambda view: _SHA256)
    monkeypatch.setattr(headless, "load_binary", lambda path: view)
    return view


def test_taint_cli_serializes_the_same_hit_and_trace_it_prints(bv, monkeypatch, tmp_path, capsys):
    evidence = _evidence("taint")

    def analyze(view, function, *, sources, sinks, trace, max_steps, is_cancelled):
        assert view is bv and function is bv.function
        assert sources == [taint.TaintSource("rdi", "day")]
        assert sinks == [taint.TaintSink("record_label", ("rdi",))]
        assert trace and max_steps == 50 and not is_cancelled()
        return SimpleNamespace(to_dict=lambda: evidence)

    monkeypatch.setattr(taint, "analyze_function", analyze)
    report = tmp_path / "taint.json"
    rc = cli.main([
        "taint", "calendar.elf", "--function", "0x401010", "--source", "rdi:day",
        "--sink", "record_label:rdi", "--max-steps", "50", "--report", str(report),
    ])

    assert rc == 0
    assert json.loads(report.read_text(encoding="utf-8")) == {
        "binary_sha256": _SHA256, "image_base": _BASE, "report": evidence,
    }
    lines = capsys.readouterr().err.splitlines()
    assert any("sink='record_label'" in line and "machine=0x401019" in line for line in lines)
    assert any("trace step=7" in line and "machine=0x401019" in line for line in lines)


@pytest.mark.parametrize("missing", ["--function", "--source", "--sink"])
def test_taint_requires_explicit_function_source_and_sink(missing):
    options = {"--function": "label", "--source": "rdi:day", "--sink": "record_label"}
    del options[missing]
    with pytest.raises(SystemExit) as exc:
        cli.main(["taint", "calendar.elf", *(item for pair in options.items() for item in pair)])
    assert exc.value.code == 2


def test_emulate_saves_cancelled_report_and_restores_sigint(bv, monkeypatch, tmp_path, capsys):
    evidence = _evidence("emulator")
    evidence["cancelled"] = True
    evidence["diagnostics"] = [{"code": "cancelled", "message": "Interrupted", **_location()}]

    def emulate(view, *, trace, is_cancelled, **kwargs):
        assert view is bv and trace
        assert not is_cancelled()
        signal.raise_signal(signal.SIGINT)
        assert is_cancelled()
        return SimpleNamespace(to_dict=lambda: evidence)

    monkeypatch.setattr(emulator, "emulate_entry", emulate)
    original_handler = signal.getsignal(signal.SIGINT)
    report = tmp_path / "emulate.json"
    rc = cli.main(["emulate", "calendar.elf", "--report", str(report), "--show-regs"])

    assert rc == 4
    assert signal.getsignal(signal.SIGINT) is original_handler
    assert json.loads(report.read_text(encoding="utf-8"))["report"] == evidence
    stderr = capsys.readouterr().err
    assert "trace step=7" in stderr and "cancelled" in stderr
    assert "rax = 0x0" in stderr and "var_8 (frame 2) = 0x7" in stderr


def _install_ui(monkeypatch, bn_module_doubles, report_path, bv):
    log = []
    selections = []
    navigations = []
    interface = SimpleNamespace(getData=lambda: bv)
    frame = SimpleNamespace(
        getCurrentViewInterface=lambda: interface,
        getCurrentView=lambda: "Linear:ELF",
        navigate=lambda kind, address: navigations.append((kind, address)) or True,
    )
    monkeypatch.setattr(analysis_reports, "_current_frame", lambda: frame)

    def choose(prompt, title, choices):
        selections.append(choices)
        return 0

    bn = ModuleType("binaryninja")
    bn.log_info = bn.log_warn = bn.log_error = log.append
    interaction = ModuleType("binaryninja.interaction")
    interaction.get_open_filename_input = lambda prompt, ext: str(report_path)
    interaction.get_large_choice_input = choose
    bn_module_doubles["binaryninja"] = bn
    bn_module_doubles["binaryninja.interaction"] = interaction
    return log, selections, navigations, interface


@pytest.mark.parametrize("change", [None, "digest", "base", "location", "callee", "view"])
def test_saved_report_navigates_only_to_its_captured_caller(
    change, bv, monkeypatch, bn_module_doubles, tmp_path,
):
    evidence = _evidence("taint")
    report_path = tmp_path / "taint.json"
    document = {"binary_sha256": _SHA256, "image_base": _BASE, "report": evidence}
    if change == "digest":
        document["binary_sha256"] = "b" * 64
    elif change == "base":
        document["image_base"] += 0x1000
    elif change == "location":
        evidence["hits"][0]["machine_address"] = None
    elif change == "callee":
        evidence["hits"][0]["machine_address"] = _CALLEE
    report_path.write_text(json.dumps(document), encoding="utf-8")
    log, selections, navigations, interface = _install_ui(monkeypatch, bn_module_doubles, report_path, bv)
    if change == "view":
        interaction = bn_module_doubles["binaryninja.interaction"]
        choose = interaction.get_large_choice_input

        def switch_view(*args):
            interface.getData = View
            return choose(*args)

        interaction.get_large_choice_input = switch_view

    analysis_reports.open_saved_report(bv)

    if change is None:
        assert navigations == [("Linear:ELF", _CALL)]
        assert len(selections) == 1
        assert any("sink='record_label'" in row for row in selections[0])
        assert any("trace step=7" in row for row in selections[0])
    else:
        assert navigations == []
        assert any("refused" in row.lower() for row in log)


def test_background_task_cancellation_is_reported_on_ui_thread(bv, monkeypatch, bn_module_doubles):
    log, selections, navigations, _ = _install_ui(monkeypatch, bn_module_doubles, None, bv)
    pending = []
    bn = bn_module_doubles["binaryninja"]

    class BackgroundTask:
        def __init__(self, description, *, can_cancel):
            assert can_cancel
            self.cancelled = False

        def start(self):
            pending.append(self)

    bn.BackgroundTaskThread = BackgroundTask
    bn.execute_on_main_thread = pending.append
    evidence = _evidence("taint")

    def analyze(is_cancelled):
        evidence["cancelled"] = is_cancelled()
        return SimpleNamespace(to_dict=lambda: evidence)

    analysis_reports.start_report(bv, "Tracing calendar label", analyze)
    task = pending.pop()
    task.cancelled = True
    task.run()

    assert log == [] and selections == [] and navigations == []
    pending.pop()()
    assert any("cancelled=True" in line for line in log)
    assert navigations == [("Linear:ELF", _CALL)]
