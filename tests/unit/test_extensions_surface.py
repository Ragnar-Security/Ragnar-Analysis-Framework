"""Registered CLI and GUI command contracts with an in-memory BN boundary."""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework import headless
from ragnar_analysis_framework.headless import cli
from ragnar_analysis_framework.headless.analysis_cli import ReportRow, report_rows

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import plugin  # noqa: E402
from plugin import analysis_reports  # noqa: E402


class View:
    image_base = 0x400000

    def __init__(self):
        self.closed = False
        self.function = SimpleNamespace(
            name="calendar_day",
            start=0x401000,
            basic_blocks=[SimpleNamespace(start=0x401000, end=0x401008)],
        )

    def get_function_at(self, address):
        return self.function if self.function.start == address else None

    def get_functions_by_name(self, name):
        return [self.function] if self.function.name == name else []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


def test_list_formats_discovered_names_without_loading_binary(monkeypatch, capsys):
    def unexpected_load(path):
        pytest.fail(f"analysis list loaded {path}")

    monkeypatch.setattr(headless, "load_binary", unexpected_load)
    assert cli.main(["analysis", "list", "--json"]) == 0
    output = capsys.readouterr()
    names = json.loads(output.out)
    assert "block-count" in names
    assert output.err == ""

    assert cli.main(["analysis", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == names


@pytest.mark.parametrize("selector", ["calendar_day", "0x401000"])
def test_cli_runs_registered_analysis_and_closes_owned_view(selector, monkeypatch, capsys):
    bv = View()
    monkeypatch.setattr(headless, "load_binary", lambda path: bv)
    assert (
        cli.main(["analysis", "run", "block-count", "calendar", "--function", selector, "--json"])
        == 0
    )
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["type"] == "extension"
    assert report["schema_version"] == 1
    assert report["analysis"] == "block-count"
    assert report["cancelled"] is False
    assert report["summary"] == "Basic blocks: 1"
    assert report["rows"] == [
        {
            "text": "Basic blocks: 1",
            "caller_function_address": 0x401000,
            "machine_address": 0x401000,
        },
    ]
    assert output.err == ""
    assert bv.closed


def test_cli_text_result_shares_registered_report_rendering(monkeypatch, capsys):
    monkeypatch.setattr(headless, "load_binary", lambda path: View())
    args = ["analysis", "run", "block-count", "calendar", "--function", "calendar_day"]
    assert cli.main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)

    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "block-count" in text and report["summary"] in text
    for row in report["rows"]:
        assert row["text"] in text


def test_cli_cancellation_preserves_json_and_restores_sigint(monkeypatch, capsys):
    bv = View()
    previous = signal.getsignal(signal.SIGINT)
    resolve = bv.get_functions_by_name

    def resolve_and_cancel(name):
        signal.raise_signal(signal.SIGINT)
        return resolve(name)

    monkeypatch.setattr(bv, "get_functions_by_name", resolve_and_cancel)
    monkeypatch.setattr(headless, "load_binary", lambda path: bv)
    assert (
        cli.main(
            [
                "analysis",
                "run",
                "block-count",
                "calendar",
                "--function",
                "calendar_day",
                "--json",
            ]
        )
        == 4
    )
    report = json.loads(capsys.readouterr().out)
    assert report["cancelled"] is True and report["rows"] == []
    assert signal.getsignal(signal.SIGINT) is previous
    assert bv.closed


@pytest.mark.parametrize(
    ("name", "selector", "message"),
    [
        ("unknown-registered-analysis", "calendar_day", "unknown-registered-analysis"),
        ("block-count", "missing_function", "missing_function"),
    ],
)
def test_cli_run_failure_does_not_emit_json(name, selector, message, monkeypatch, capsys):
    bv = View()
    monkeypatch.setattr(headless, "load_binary", lambda path: bv)
    assert cli.main(["analysis", "run", name, "calendar", "--function", selector, "--json"]) == 1
    output = capsys.readouterr()
    assert message in output.err
    assert output.out == ""
    assert bv.closed


def test_cli_run_requires_function_selector():
    with pytest.raises(SystemExit) as exc:
        cli.main(["analysis", "run", "block-count", "calendar"])
    assert exc.value.code == 2


def test_extension_rows_keep_their_own_machine_and_caller_addresses():
    report = {
        "type": "extension",
        "schema_version": 1,
        "analysis": "calendar-count",
        "summary": "one day",
        "cancelled": False,
        "rows": [
            {"text": "one day", "caller_function_address": 0x401000, "machine_address": 0x401004},
            {"text": "note", "caller_function_address": None, "machine_address": None},
        ],
    }
    summary, *rows = report_rows(report)
    assert "calendar-count" in summary.text and "one day" in summary.text
    assert summary.machine_address is None
    assert rows == [ReportRow("one day", 0x401000, 0x401004), ReportRow("note")]


@pytest.mark.parametrize("cancelled", [False, True])
def test_gui_picker_schedules_registered_analysis_and_delivers_its_report(cancelled):
    bv = View()
    pending = []
    delivered = []

    analysis_reports.run_registered_analysis(
        bv,
        bv.function,
        choose=lambda names: names.index("block-count"),
        schedule=lambda description, work: pending.append(work),
        deliver=lambda *delivery: delivered.append(delivery),
    )
    assert delivered == []
    pending.pop()(lambda: cancelled)
    [(reported_view, report, image_base)] = delivered
    assert reported_view is bv
    assert image_base == 0x400000
    assert report["analysis"] == "block-count"
    assert report["cancelled"] is cancelled
    assert bool(report["rows"]) is not cancelled
    assert not bv.closed


def test_gui_dismissed_picker_does_not_schedule_work():
    bv = View()

    def unexpected_schedule(description, work):
        pytest.fail("dismissing the picker scheduled an analysis")

    analysis_reports.run_registered_analysis(
        bv,
        bv.function,
        choose=lambda names: None,
        schedule=unexpected_schedule,
    )


def test_registered_analysis_has_one_function_context_command(bn_module_doubles):
    globals_ = {}
    functions = {}
    bn_module_doubles["binaryninja"] = SimpleNamespace(
        core_version=lambda: "6.0.10601",
        core_ui_enabled=lambda: False,
        PluginCommand=SimpleNamespace(
            register=lambda name, help_, run: globals_.update({name: run}),
            register_for_function=lambda name, help_, run: functions.update({name: run}),
        ),
    )
    plugin.register_commands()
    assert r"Ragnar Analysis Framework\Run Registered Analysis" not in globals_
    assert functions[r"Ragnar Analysis Framework\Run Registered Analysis"] is (
        analysis_reports.run_registered_analysis
    )
