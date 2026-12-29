"""Log similarity results and provide an optional Qt table for callers that host one.

The shipped command uses `display_results` so every result row is visible in the log.

Layout decisions
----------------

The table has four columns:

* **Function** — the matched neighbor's `function_name`.
* **Binary** — the neighbor's `binary` (path / filename as stored in
  the index). Useful when the index spans multiple binaries.
* **Address** — the neighbor's `function_start`, formatted as hex.
* **Similarity** — cosine similarity to the query target, formatted
  to three decimal places. The pipeline guarantees this is in
  `[-1, 1]` so a fixed-width format is enough.

The widget is read-only by design (no edit, no sort, no
selection-driven navigation). A right-click "navigate to function" action
through `binaryninjaui` could be added once there is a reliable way to jump
between binaries inside BN.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Sequence

from ._qt import try_import_qt_widgets

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.analyses.ml.embeddings import (
        FunctionEmbedding,
    )


# Type alias for one (neighbor, similarity) result row produced by
# `Pipeline.query`. Aliased here so the widget signatures are readable
# and the test file can construct fakes without re-deriving the shape.
ResultRow = "tuple[FunctionEmbedding, float]"


# ----------------------------------------------------------------------
# Logging shims — same pattern as `plugin/widgets/taint_viewer.py`.
# Duplicated locally so this module stays importable without
# `binaryninja` installed.
# ----------------------------------------------------------------------
def _log_info(msg: str) -> None:
    """Route info logs through BN's logger if available, else stderr."""
    try:
        from binaryninja import log_info  # type: ignore[import-not-found]

        log_info(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        print(msg, file=sys.stderr)

# ----------------------------------------------------------------------
# Public surface
# ----------------------------------------------------------------------
TABLE_COLUMNS: tuple[str, ...] = ("Function", "Binary", "Address", "Similarity")


def _format_target(target: "FunctionEmbedding") -> str:
    """Render the query function as `name @ 0xstart (binary)`.

    Used in the summary line of the Qt header and the log fallback so
    the user can confirm which function the results are for.
    """
    return (
        f"{target.function_name} @ {target.function_start:#x} "
        f"({target.binary})"
    )


def display_results(
    query_target: "FunctionEmbedding",
    results: Sequence[ResultRow],
) -> None:
    """Default result-display strategy: log each neighbor via BN logger.

    Used as fallback when the Qt pane can't be constructed (standalone
    mode, missing PySide). Keeps headless callers behaving sanely.

    Always emits a single summary line so the user knows the query
    completed — silence would be ambiguous when no neighbors are
    returned (which can happen with an index that contains only the
    query target, or with `k=0`).
    """
    count = len(results)
    target_str = _format_target(query_target)
    if count == 0:
        _log_info(
            f"Ragnar Analysis Framework similar: no similar functions found "
            f"for {target_str}"
        )
        return

    _log_info(
        f"Ragnar Analysis Framework similar: {count} similar function(s) for {target_str}"
    )
    for neighbor, similarity in results:
        _log_info(
            f"  {neighbor.function_name} @ {neighbor.function_start:#x} "
            f"({neighbor.binary}) similarity={similarity:.3f}"
        )



# ----------------------------------------------------------------------
# Qt widget — only used when PySide is importable.
# ----------------------------------------------------------------------
class SimilarFunctionsWidget:
    """Thin wrapper around a `QTableWidget` populated from query results.

    Not a `QWidget` subclass: we don't want this module's import to
    crash when PySide is missing. Instead the class is a pure-Python
    container that owns a Qt widget once `from_results` is called.

    Use `SimilarFunctionsWidget.from_results(target, results).widget`
    to retrieve the underlying `QWidget` for docking into Binary Ninja.
    """

    def __init__(self, widget: Any) -> None:
        self.widget = widget

    @classmethod
    def from_results(
        cls,
        query_target: "FunctionEmbedding",
        results: Sequence[ResultRow],
    ) -> "SimilarFunctionsWidget":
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

        widget = QWidget()
        layout = QVBoxLayout(widget)
        widget.setWindowTitle("Similar Functions")

        header = QLabel(
            f"Similar Functions — {len(results)} result(s) for "
            f"{_format_target(query_target)}"
        )
        layout.addWidget(header)

        table = QTableWidget(len(results), len(TABLE_COLUMNS))
        table.setHorizontalHeaderLabels(list(TABLE_COLUMNS))
        # NoEditTriggers must be accessed via the class in PySide6 — the
        # PySide2-era `table.NoEditTriggers` instance access was removed.
        # QAbstractItemView.NoEditTriggers works on both PySide6 and PySide2.
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for row, (neighbor, similarity) in enumerate(results):
            table.setItem(row, 0, QTableWidgetItem(neighbor.function_name))
            table.setItem(row, 1, QTableWidgetItem(neighbor.binary))
            table.setItem(
                row, 2, QTableWidgetItem(f"{neighbor.function_start:#x}")
            )
            table.setItem(row, 3, QTableWidgetItem(f"{similarity:.3f}"))
        layout.addWidget(table)

        return cls(widget)


__all__ = [
    "SimilarFunctionsWidget",
    "TABLE_COLUMNS",
    "display_results",
]
