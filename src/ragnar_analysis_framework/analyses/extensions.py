"""Run trusted, per-function analysis extensions without importing the Binary Ninja UI.

Installed extensions use the ``raf.analysis`` entry point group. Entry
point targets are callables taking ``(bv, function, *, is_cancelled)`` and
returning an ``ExtensionResult`` whose analysis name matches the entry point.
Entry points run arbitrary Python with the host's privileges; this is not a
sandbox. Discovery is cached for the lifetime of the registry. Start a fresh
Python process (or restart Binary Ninja) after installing or uninstalling one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ragnar_analysis_framework.registry import list_category, resolve

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function


@dataclass(frozen=True)
class ExtensionRow:
    """Display text with optional caller-function and machine-instruction addresses."""

    text: str
    caller_function_address: int | None = None
    machine_address: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("extension row text must be a string")
        for name, address in (
            ("caller_function_address", self.caller_function_address),
            ("machine_address", self.machine_address),
        ):
            if address is not None and (type(address) is not int or address < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")


@dataclass(frozen=True)
class ExtensionResult:
    """An extension report shared by the headless and UI consumers."""

    analysis: str
    summary: str
    rows: tuple[ExtensionRow, ...] = ()
    cancelled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.analysis, str) or not isinstance(self.summary, str):
            raise TypeError("extension analysis and summary must be strings")
        if not isinstance(self.rows, tuple) or not all(
            isinstance(row, ExtensionRow) for row in self.rows
        ):
            raise TypeError("extension rows must be a tuple of ExtensionRow objects")
        if not isinstance(self.cancelled, bool):
            raise TypeError("extension cancelled must be a bool")

    def to_dict(self) -> dict[str, object]:
        """Serialize the report as a versioned, JSON-compatible payload."""
        return {
            "type": "extension",
            "schema_version": 1,
            "analysis": self.analysis,
            "summary": self.summary,
            "rows": [
                {
                    "text": row.text,
                    "caller_function_address": row.caller_function_address,
                    "machine_address": row.machine_address,
                }
                for row in self.rows
            ],
            "cancelled": self.cancelled,
        }


def list_analyses() -> list[str]:
    """List built-in and successfully loaded installed analysis names in sorted order."""
    return list_category("analysis")


def _never_cancelled() -> bool:
    return False


def _cancelled_result(name: str) -> ExtensionResult:
    return ExtensionResult(name, "Cancelled", cancelled=True)


def run_analysis(
    name: str,
    bv: BinaryView,
    function: Function,
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExtensionResult:
    """Run a named analysis; unknown names raise ``RegistryError``.

    The handler always receives a callable cancellation poll. The dispatcher
    checks it before and after the handler and discards rows on cancellation.
    A long-running handler should also poll during its work and return a result
    with ``cancelled=True`` if it stops early. Handler exceptions propagate to
    the caller. Cancellation cannot interrupt arbitrary Python code.
    """
    handler = resolve("analysis", name)
    poll = _never_cancelled if is_cancelled is None else is_cancelled
    if poll():
        return _cancelled_result(name)

    result = handler(bv, function, is_cancelled=poll)
    if poll():
        return _cancelled_result(name)
    if not isinstance(result, ExtensionResult):
        raise TypeError(f"analysis {name!r} must return an ExtensionResult")
    if result.analysis != name:
        raise ValueError(f"analysis {name!r} returned a result for {result.analysis!r}")
    if result.cancelled:
        return _cancelled_result(name)
    return result


def _block_count(
    bv: BinaryView, function: Function, *, is_cancelled: Callable[[], bool]
) -> ExtensionResult:
    """Count the native basic blocks of one function."""
    summary = f"Basic blocks: {len(function.basic_blocks)}"
    row = ExtensionRow(summary, function.start, function.start)
    return ExtensionResult("block-count", summary, (row,))
