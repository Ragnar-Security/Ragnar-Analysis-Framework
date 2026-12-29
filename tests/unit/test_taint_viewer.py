"""Unit tests for `plugin.widgets.taint_viewer.display_report`.

The Qt path is not exercised here — PySide is not guaranteed to be
available in CI, and instantiating a `QApplication` would be an
expensive way to verify a populated table widget. Instead we focus on:

* `display_report` produces sensible log output for an empty report
  (the user still gets a "0 hits" summary, not silence).
* `display_report` logs one line per `TaintHit` with the sink symbol,
  callee name, IL index, and the taint labels — all the load-bearing
  fields a user reading the BN log would need.
* Headless fallback: when `binaryninja` isn't importable, log lines go
  to stderr via the module's `_log_info` shim, where `capsys` can pick
  them up.

We construct `TaintHit` instances directly rather than going through
`analyze_function` — the goal is to test the display path, not re-run
the analysis.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add the repo root to sys.path so `import plugin.widgets.taint_viewer`
# works (the `plugin/` dir is loaded by BN, not pip-installed).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugin.widgets.taint_viewer import (  # noqa: E402
    TABLE_COLUMNS,
    display_report,
)

from ragnar_analysis_framework.analyses.taint import (  # noqa: E402
    TaintHit,
    TaintReport,
    TaintSink,
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _hit(
    symbol: str,
    callee_name: str,
    arg_labels: dict[str, set[str]],
    *,
    callee_start: int = 0x4000,
    index: int = 7,
    machine_address: int | None = None,
) -> TaintHit:
    """Build a `TaintHit` with the given sink symbol + tainted args."""
    sink = TaintSink(
        symbol=symbol, arg_registers=tuple(arg_labels.keys())
    )
    return TaintHit(
        sink=sink,
        callee_name=callee_name,
        callee_start=callee_start,
        tainted_args=tuple(
            (reg, frozenset(labels)) for reg, labels in arg_labels.items()
        ),
        at_instruction_index=index,
        caller_function_address=0x401000,
        machine_address=machine_address,
    )


# ----------------------------------------------------------------------
# Tests for `display_report`
# ----------------------------------------------------------------------
class TestDisplayReportEmpty:
    """Empty reports should still emit a 'completed; 0 hits' summary."""

    def test_empty_report_emits_summary_only(self, capsys):
        """Zero-hit report logs the summary line and nothing else."""
        report = TaintReport(
            hits=[], steps_executed=42, halted_at_step_budget=False
        )
        display_report(report)
        out = capsys.readouterr()
        # `_log_info` falls through to stderr when `binaryninja` isn't
        # importable. We're definitely in that mode in CI.
        text = out.err
        assert "0 hit(s)" in text
        assert "steps=42" in text
        assert "halted_at_budget=False" in text


class TestDisplayReportWithHits:
    """Reports with hits should log one line per hit plus the summary."""

    def test_two_hits_each_logged(self, capsys):
        """Two `TaintHit` entries should produce two per-hit log lines.

        Also checks the summary line still appears (the existence of
        hits doesn't suppress it) and includes the right hit count.
        """
        hits = [
            _hit("record_day", "_record_day", {"x0": {"day"}}, index=12, machine_address=0x40101A),
            _hit(
                "record_label",
                "_record_label",
                {"x0": {"day", "month"}, "x1": set()},
                index=20,
            ),
        ]
        report = TaintReport(
            hits=hits, steps_executed=100, halted_at_step_budget=False
        )
        display_report(report)
        out = capsys.readouterr()
        text = out.err

        # Summary line
        assert "2 hit(s)" in text
        assert "steps=100" in text

        # First hit
        assert "sink='record_day'" in text
        assert "callee='_record_day'" in text
        assert "idx=12" in text
        assert "machine=0x40101a" in text
        assert "x0=day" in text

        # Second hit — clean x1 should be filtered out of the args
        # cell, but the dirty x0 should show both labels.
        assert "sink='record_label'" in text
        assert "callee='_record_label'" in text
        assert "idx=20" in text
        # Labels are sorted alphabetically inside a single slot.
        assert "machine=unavailable" in text
        assert "x0=day,month" in text
        assert "x1=" not in text

    def test_step_budget_exhaustion_surfaced(self, capsys):
        """`halted_at_step_budget=True` should appear in the summary so
        the user knows the report may be incomplete."""
        report = TaintReport(
            hits=[_hit("record_day", "record_day", {"rdi": {"day"}})],
            steps_executed=10,
            halted_at_step_budget=True,
        )
        display_report(report)
        text = capsys.readouterr().err
        assert "halted_at_budget=True" in text


def test_table_columns_match_expected_layout():
    """The Qt pane (and the docs) expect this exact column ordering."""
    assert TABLE_COLUMNS == ("Sink", "Callee", "Caller Instruction", "Tainted Args")
