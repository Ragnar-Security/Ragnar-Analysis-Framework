"""BN-free tests for the symbolic sidebar's registration and evidence boundaries."""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex.replay_case import ReplayCase
from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg,
    DiagnosticCode,
    ReplayOutcome,
    RunBudgets,
    RunDiagnostic,
    RunProgress,
    SolvedInput,
    StopReason,
    SymbexFinding,
    SymbolicBuffer,
    SymbolicScalar,
    SymbexRunRequest,
    SymbexRunResult,
)

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from plugin import _register_sidebar  # noqa: E402
from plugin.widgets import symbolic_analysis as sidebar  # noqa: E402


def _request() -> SymbexRunRequest:
    return SymbexRunRequest(
        binary_sha256="a" * 64, image_base=0x400000, bn_build="6.0.10905",
        architecture="x86_64", abi="sysv", il=ILLevel.LLIL, function_address=0x401000,
        arguments=(), find=(0x401010,), avoid=(), budgets=RunBudgets(20, 2, 3, 4, 5, 6, 7),
    )


def test_command_registration_does_not_touch_sidebar_in_headless_mode(monkeypatch):
    def unexpected():
        pytest.fail("headless registration must not try loading the UI")

    monkeypatch.setattr(sidebar, "register_sidebar", unexpected)
    _register_sidebar(SimpleNamespace(core_ui_enabled=lambda: False))


def test_sidebar_type_registers_once_against_bns_registry(monkeypatch, bn_module_doubles):
    registered = []
    fake_sidebar = SimpleNamespace(
        isTypeRegistered=lambda name: any(type_.name == name for type_ in registered),
        addSidebarWidgetType=registered.append,
    )
    bn_module_doubles["binaryninjaui"] = SimpleNamespace(Sidebar=fake_sidebar)
    monkeypatch.setattr(sidebar, "_make_sidebar_type", lambda: SimpleNamespace(
        name="Symbolic Analysis",
    ))
    _register_sidebar(SimpleNamespace(core_ui_enabled=lambda: True))
    _register_sidebar(SimpleNamespace(core_ui_enabled=lambda: True))
    assert [type_.name for type_ in registered] == ["Symbolic Analysis"]


def test_result_links_machine_addresses_not_il_indices_or_function_entries():
    diagnostic = RunDiagnostic(
        DiagnosticCode.SUMMARY_APPROXIMATION, "unsupported <operand>", path_id=0,
        function_address=0x401000, il_index=23, machine_address=0x401008,
    )
    result = SymbexRunResult(
        _request(), StopReason.REPLAY_FINISHED, RunProgress(steps=3, found=1, cutoff=1),
        findings=(SymbexFinding(0, 0x401010, (), ReplayOutcome.MATCHED, (diagnostic,)),),
        diagnostics=(diagnostic,), replay_outcome=ReplayOutcome.MATCHED,
        replay_inputs=(SolvedInput("bytes", b"\x00\xe3"),),
    )

    html = sidebar._result_html(result, 7)

    assert 'href="raf-address://run-7/401010"' in html
    assert 'href="raf-address://run-7/401008"' in html
    assert '/401000"' not in html and '/17"' not in html
    assert "IL index 23" in html
    assert "unsupported &lt;operand&gt;" in html
    assert "APPROXIMATE" in html and "MATCHED" in html
    assert "search_complete=false" in html and "cutoff: 1" in html
    assert "00e3" in html


def test_import_populates_editable_cli_argument_syntax():
    request = replace(_request(), arguments=(
        SymbolicBuffer(2, "tag", 2, 0x600000),
        ConcreteArg(0, 42),
        SymbolicScalar(1, "day", 8),
    ))
    case = ReplayCase(request, (SolvedInput("tag", b"\x00\xe3"), SolvedInput("day", 3)))

    assert sidebar._argument_lines(case).splitlines() == [
        "0:int:42", "1:scalar:day:8:3", "2:buffer:tag:0x600000:00e3",
    ]


@dataclass(frozen=True)
class _ViewHandle:
    native_id: int


def test_navigation_requires_same_native_view_and_uses_machine_address():
    navigation = []
    current = SimpleNamespace(data=_ViewHandle(1))

    def navigate(view, address):
        navigation.append((view, address))
        return True

    frame = SimpleNamespace(
        getCurrentViewInterface=lambda: SimpleNamespace(getData=lambda: current.data),
        getCurrentView=lambda: "Graph:ELF",
        navigate=navigate,
    )
    origin = _ViewHandle(1)
    assert sidebar._navigate_machine_address(frame, origin, 0x401008)
    current.data = _ViewHandle(2)
    assert not sidebar._navigate_machine_address(frame, origin, 0x401008)
    assert navigation == [("Graph:ELF", 0x401008)]


@pytest.mark.parametrize("changes", [
    {"binary_sha256": "b" * 64}, {"image_base": 0x600000}, {"bn_build": "6.1.0"},
])
def test_edits_cannot_rebind_an_imported_request(changes):
    original = _request()
    with pytest.raises(ValueError, match="Imported case"):
        sidebar._check_import_binding(original, replace(original, **changes))


def test_import_binding_accepts_edits_under_the_original_identity():
    original = _request()
    sidebar._check_import_binding(original, replace(original, find=(0x401020,)))
