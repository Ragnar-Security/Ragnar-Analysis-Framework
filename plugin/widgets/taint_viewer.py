"""Optional taint table and log renderer for explicitly hosted reports.

Both render from the same serialized evidence as the shipped report UI.
The address column is the captured caller's machine instruction, never an
IL index or the callee entry point.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from ragnar_analysis_framework.headless.analysis_cli import report_rows, tainted_args

from ._qt import try_import_qt_widgets

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.analyses.taint import TaintReport


def _log_info(msg: str) -> None:
    """Route info logs through BN's logger if available, else stderr."""
    try:
        from binaryninja import log_info  # type: ignore[import-not-found]

        log_info(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        print(msg, file=sys.stderr)


TABLE_COLUMNS = ("Sink", "Callee", "Caller Instruction", "Tainted Args")


def display_report(report: "TaintReport") -> None:
    """Log the shared report's summary, findings, diagnostics, and trace."""
    for row in report_rows(report.to_dict()):
        _log_info(row.text)


# ----------------------------------------------------------------------
# Qt widget — only used when PySide is importable.
# ----------------------------------------------------------------------
class TaintViewerWidget:
    """Thin wrapper around a `QTableWidget` populated from a `TaintReport`.

    Not a `QWidget` subclass: we don't want this module's import to
    crash when PySide is missing. Instead the class is a pure-Python
    container that owns a Qt widget once `from_report` is called.

    Use `TaintViewerWidget.from_report(report).widget` to retrieve the
    underlying `QWidget` for docking into Binary Ninja.
    """

    def __init__(self, widget: Any) -> None:
        self.widget = widget

    @classmethod
    def from_report(cls, report: "TaintReport") -> "TaintViewerWidget":
        """Build a populated Qt widget. Raises if PySide is unavailable.

        Callers must be prepared for `ImportError` — the lazy import
        below is the whole point: this module stays importable even
        when PySide isn't.
        """
        (
            QWidget,
            QVBoxLayout,
            QLabel,
            QTableWidget,
            QTableWidgetItem,
            QAbstractItemView,
        ) = try_import_qt_widgets(  # noqa: N806
            (
                "QWidget",
                "QVBoxLayout",
                "QLabel",
                "QTableWidget",
                "QTableWidgetItem",
                "QAbstractItemView",
            )
        )

        data = report.to_dict()
        hits = data["hits"]
        widget = QWidget()
        layout = QVBoxLayout(widget)
        widget.setWindowTitle("Taint Analysis")

        header = QLabel(
            f"Taint Analysis — {len(hits)} hit(s); "
            f"steps={data['steps_executed']} "
            f"halted_at_budget={data['halted_at_step_budget']} cancelled={data['cancelled']}"
        )
        layout.addWidget(header)

        table = QTableWidget(len(hits), len(TABLE_COLUMNS))
        table.setHorizontalHeaderLabels(list(TABLE_COLUMNS))
        # See similar_functions.py for why this is class access, not instance:
        # PySide6 removed `table.NoEditTriggers`; the class-level form works
        # on both PySide6 and PySide2.
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for row, hit in enumerate(hits):
            address = hit["machine_address"]
            table.setItem(row, 0, QTableWidgetItem(hit["sink"]["symbol"]))
            table.setItem(row, 1, QTableWidgetItem(hit["callee_name"]))
            table.setItem(
                row, 2, QTableWidgetItem("unavailable" if address is None else f"{address:#x}")
            )
            table.setItem(row, 3, QTableWidgetItem(tainted_args(hit)))
        layout.addWidget(table)

        return cls(widget)


__all__ = [
    "TaintViewerWidget",
    "display_report",
    "TABLE_COLUMNS",
]
