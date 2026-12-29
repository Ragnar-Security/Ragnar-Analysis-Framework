from __future__ import annotations

import json
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework import registry
from ragnar_analysis_framework.analyses.extensions import (
    ExtensionResult,
    ExtensionRow,
    list_analyses,
    run_analysis,
)


@pytest.fixture
def diamond_cfg():
    # Binary Ninja Function and BasicBlock doubles. No native analysis is run by this test.
    return SimpleNamespace(
        start=0x401000,
        basic_blocks=[
            SimpleNamespace(outgoing_edges=(object(), object())),
            SimpleNamespace(outgoing_edges=(object(),)),
            SimpleNamespace(outgoing_edges=(object(),)),
            SimpleNamespace(outgoing_edges=()),
        ],
    )


@pytest.fixture
def fake_discovery(monkeypatch):
    # Reset discovery so tests cannot inherit entry points from the running interpreter.
    default = registry._DEFAULT
    monkeypatch.setattr(default, "_items", {c: {} for c in registry.VALID_CATEGORIES})
    monkeypatch.setattr(default, "_discovered", False)
    points: list[EntryPoint] = []
    monkeypatch.setattr(
        registry.metadata, "entry_points", lambda *, group: [p for p in points if p.group == group]
    )
    return points


def test_builtin_reports_block_count_as_json(fake_discovery, diamond_cfg):
    assert list_analyses() == ["block-count"]
    result = run_analysis("block-count", object(), diamond_cfg)

    assert json.loads(json.dumps(result.to_dict())) == {
        "type": "extension",
        "schema_version": 1,
        "analysis": "block-count",
        "summary": "Basic blocks: 4",
        "rows": [
            {
                "text": "Basic blocks: 4",
                "caller_function_address": 0x401000,
                "machine_address": 0x401000,
            }
        ],
        "cancelled": False,
    }


def test_bad_entry_points_do_not_hide_working_analyses(
    fake_discovery, monkeypatch, tmp_path, diamond_cfg
):
    sample_src = Path(__file__).resolve().parents[2] / "examples" / "complexity_extension" / "src"
    monkeypatch.syspath_prepend(str(sample_src))
    (tmp_path / "exiting_extension.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fake_discovery.extend(
        [
            EntryPoint("missing-module", "no_such_binja_extension:run", "raf.analysis"),
            EntryPoint("exiting", "exiting_extension:run", "raf.analysis"),
            EntryPoint("non-callable", "builtins:None", "raf.analysis"),
            EntryPoint("block-count", "builtins:sum", "raf.analysis"),
            EntryPoint("cyclomatic-complexity", "builtins:None", "raf.analysis"),
            EntryPoint(
                "cyclomatic-complexity", "raf_complexity_extension:run", "raf.analysis"
            ),
        ]
    )

    # An unrelated category can trigger the registry's one-time discovery first.
    registry.list_category("model")
    assert list_analyses() == ["block-count", "cyclomatic-complexity"]
    assert run_analysis("block-count", object(), diamond_cfg).summary == "Basic blocks: 4"
    result = run_analysis("cyclomatic-complexity", object(), diamond_cfg)
    assert result.summary == "Cyclomatic complexity: 2"
    assert result.rows == (ExtensionRow("Cyclomatic complexity: 2", 0x401000, 0x401000),)

    straight_line = SimpleNamespace(start=0x402000, basic_blocks=diamond_cfg.basic_blocks[2:])
    assert run_analysis("cyclomatic-complexity", object(), straight_line).summary == (
        "Cyclomatic complexity: 1"
    )
    empty = SimpleNamespace(start=0x403000, basic_blocks=[])
    assert run_analysis("cyclomatic-complexity", object(), empty).summary == (
        "Cyclomatic complexity: 0"
    )

    # A short-lived cancellation signal can be observed only inside the handler.
    polls = iter((False, True, False))
    cancelled = run_analysis(
        "cyclomatic-complexity", object(), diamond_cfg, is_cancelled=lambda: next(polls)
    )
    assert cancelled.cancelled
    assert cancelled.rows == ()


def test_unknown_analysis_fails_clearly(fake_discovery, diamond_cfg):
    with pytest.raises(registry.RegistryError, match="no analysis registered.*unknown"):
        run_analysis("unknown", object(), diamond_cfg)


def test_cancelled_analysis_does_not_access_the_function(fake_discovery):
    result = run_analysis("block-count", object(), object(), is_cancelled=lambda: True)

    assert result.cancelled
    assert result.rows == ()


def test_cancellation_during_analysis_discards_rows(fake_discovery, diamond_cfg):
    def handler(bv, function, *, is_cancelled):
        assert bv is diamond_cfg
        assert function is diamond_cfg
        assert is_cancelled()
        return ExtensionResult("cooperative", "Partial", (ExtensionRow("Partial"),))

    registry.register("analysis", "cooperative")(handler)
    polls = iter((False, True, True))
    result = run_analysis("cooperative", diamond_cfg, diamond_cfg, is_cancelled=lambda: next(polls))

    assert result.cancelled
    assert result.rows == ()


def test_wrong_result_type_is_rejected(fake_discovery, diamond_cfg):
    def handler(bv, function, *, is_cancelled):
        return {"rows": []}

    registry.register("analysis", "bad-result")(handler)

    with pytest.raises(TypeError, match="ExtensionResult"):
        run_analysis("bad-result", object(), diamond_cfg)


def test_result_name_must_match_the_registered_analysis(fake_discovery, diamond_cfg):
    def handler(bv, function, *, is_cancelled):
        return ExtensionResult("other-analysis", "Report")

    registry.register("analysis", "wrong-name")(handler)

    with pytest.raises(ValueError, match="wrong-name.*other-analysis"):
        run_analysis("wrong-name", object(), diamond_cfg)


@pytest.mark.parametrize("address", [True, -1, "0x401000"])
def test_invalid_row_addresses_are_rejected(address):
    with pytest.raises(ValueError, match="machine_address"):
        ExtensionRow("Metric", machine_address=address)
