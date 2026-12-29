"""Unit tests for `plugin.widgets.similar_functions`.

Mirrors the structure of `tests/unit/test_taint_viewer.py`: focuses on
the log-fallback path because PySide is not guaranteed in CI, and
instantiating a `QApplication` would be expensive for what's
effectively a table-population check.

What's covered here:

* `display_results(target, [])` emits a single "no similar functions"
  summary line so the user knows the query completed cleanly even
  when zero neighbors came back.
* `display_results(target, [...])` logs one line per neighbor with the
  name, address (hex), binary, and 3-decimal similarity score — all
  the load-bearing fields a user reading the BN log would need.
* The Qt widget path is guarded by `pytest.importorskip("PySide6")`
  so it only runs when PySide is available; CI environments without
  Qt skip the construction test rather than failing.

We construct `FunctionEmbedding` instances directly rather than going
through `Pipeline.query` — the goal is to test the display path, not
re-run the embedding logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add the repo root to sys.path so `import plugin.widgets.similar_functions`
# works (the `plugin/` dir is loaded by BN, not pip-installed).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugin.widgets.similar_functions import (  # noqa: E402
    TABLE_COLUMNS,
    SimilarFunctionsWidget,
    _format_target,
    display_results,
)

from ragnar_analysis_framework.analyses.ml.embeddings import (  # noqa: E402
    FunctionEmbedding,
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _embedding(
    *,
    binary: str = "/tmp/example.bin",
    function_name: str = "main",
    function_start: int = 0x1000,
    dim: int = 4,
) -> FunctionEmbedding:
    """Build a minimal `FunctionEmbedding` with a deterministic vector."""
    return FunctionEmbedding(
        binary=binary,
        function_name=function_name,
        function_start=function_start,
        vector=tuple(float(i) for i in range(dim)),
    )


# ----------------------------------------------------------------------
# Tests for `display_results`
# ----------------------------------------------------------------------
class TestDisplayResultsEmpty:
    """An empty result set still emits a 'no similar functions' summary."""

    def test_empty_results_logs_no_similar_message(self, capsys):
        target = _embedding(function_name="query_fn", function_start=0x1234)
        display_results(target, [])
        text = capsys.readouterr().err
        # `_log_info` falls through to stderr when `binaryninja` isn't
        # importable. We're definitely in that mode in CI.
        assert "no similar functions found" in text
        # The summary should also name the query function so the user
        # can confirm which lookup just completed.
        assert "query_fn" in text
        assert "0x1234" in text

    def test_empty_results_does_not_log_per_neighbor_lines(self, capsys):
        """Beyond the summary line, an empty report should be silent."""
        target = _embedding()
        display_results(target, [])
        # Exactly one log line (the summary). Use line count rather than
        # exact text match so future cosmetic edits to the summary
        # don't break this test.
        lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
        assert len(lines) == 1


class TestDisplayResultsWithNeighbors:
    """Non-empty result sets log the summary plus one line per neighbor."""

    def test_two_neighbors_each_logged_with_similarity(self, capsys):
        """Two `(neighbor, similarity)` tuples produce two per-line entries.

        This uses `(neighbor, 0.95)` and `(neighbor2, 0.82)`
        as the canonical example — both similarities should show up in
        the output with 3-decimal formatting.
        """
        target = _embedding(function_name="query_fn", function_start=0x1234)
        neighbor1 = _embedding(
            function_name="similar1", function_start=0xAAAA
        )
        neighbor2 = _embedding(
            function_name="similar2",
            function_start=0xBBBB,
            binary="/other/path.bin",
        )
        results = [(neighbor1, 0.95), (neighbor2, 0.82)]

        display_results(target, results)
        text = capsys.readouterr().err

        # Summary line names the query function and the count.
        assert "2 similar function(s)" in text
        assert "query_fn" in text

        # First neighbor: name, hex address, binary, formatted similarity.
        assert "similar1" in text
        assert "0xaaaa" in text
        assert "0.950" in text

        # Second neighbor: distinct binary path should also show up.
        assert "similar2" in text
        assert "0xbbbb" in text
        assert "0.820" in text
        assert "/other/path.bin" in text

    def test_similarity_formatted_to_three_decimals(self, capsys):
        """Cosine sim values must round to 3dp, not full repr (`0.9499999...`)."""
        target = _embedding()
        neighbor = _embedding(function_name="ugly_float", function_start=0x5555)
        # Pick a value that has a long float repr to make the test
        # meaningful — `1/3` is 0.3333... at full precision.
        display_results(target, [(neighbor, 1.0 / 3.0)])
        text = capsys.readouterr().err
        assert "0.333" in text
        assert "0.3333" not in text  # 4-decimal output would mean we forgot the format

    def test_negative_similarity_renders_with_sign(self, capsys):
        """Cosine sim can dip below 0 — make sure the sign survives formatting."""
        target = _embedding()
        neighbor = _embedding(function_name="antiparallel", function_start=0x1)
        display_results(target, [(neighbor, -0.5)])
        text = capsys.readouterr().err
        assert "-0.500" in text


# ----------------------------------------------------------------------
# Tests for `_format_target`
# ----------------------------------------------------------------------
class TestFormatTarget:
    """The summary-string helper used by both display paths."""

    def test_renders_name_address_and_binary(self):
        target = _embedding(
            function_name="foo",
            function_start=0xDEADBEEF,
            binary="/path/to/bin",
        )
        assert _format_target(target) == "foo @ 0xdeadbeef (/path/to/bin)"


# ----------------------------------------------------------------------
# Sanity: module-level constants
# ----------------------------------------------------------------------
def test_table_columns_match_expected_layout():
    """The Qt pane (and the docs) expect this exact column ordering."""
    assert TABLE_COLUMNS == ("Function", "Binary", "Address", "Similarity")


# ----------------------------------------------------------------------
# Qt widget construction (skipped if PySide unavailable)
# ----------------------------------------------------------------------
def test_qt_widget_construction():
    """`SimilarFunctionsWidget.from_results` builds a populated QWidget.

    Skipped when PySide6 isn't importable — we don't want CI to fail
    on machines without Qt installed. The BN integration test process
    will eventually cover the Qt path end-to-end.
    """
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")

    # Construct a QApplication if one isn't already running — required
    # for QWidget construction even in headless test environments.
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    target = _embedding(function_name="query_fn", function_start=0x1234)
    neighbor = _embedding(function_name="similar1", function_start=0xAAAA)
    results = [(neighbor, 0.95)]

    widget = SimilarFunctionsWidget.from_results(target, results)
    assert widget.widget is not None
    # The wrapper exposes the underlying QWidget at `.widget` —
    # downstream BN docking code uses that attribute.
    assert isinstance(widget.widget, QtWidgets.QWidget)
