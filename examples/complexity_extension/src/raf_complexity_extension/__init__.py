"""Cyclomatic complexity entry point for the Ragnar Analysis Framework."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ragnar_analysis_framework.analyses.extensions import ExtensionResult, ExtensionRow

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function


_ANALYSIS = "cyclomatic-complexity"


def run(bv: BinaryView, function: Function, *, is_cancelled: Callable[[], bool]) -> ExtensionResult:
    """Report McCabe complexity (E - N + 2) for a function's native CFG."""
    blocks = function.basic_blocks
    edges = 0
    for block in blocks:
        if is_cancelled():
            return ExtensionResult(_ANALYSIS, "Cancelled", cancelled=True)
        edges += len(block.outgoing_edges)

    # The standard per-function formula assumes one connected component.
    complexity = edges - len(blocks) + 2 if blocks else 0
    summary = f"Cyclomatic complexity: {complexity}"
    row = ExtensionRow(summary, function.start, function.start)
    return ExtensionResult(_ANALYSIS, summary, (row,))
