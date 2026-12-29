"""Per-function feature extraction for ML pipelines.

Walks Binary Ninja's `Function` / `BasicBlock` / IL structures directly to
produce a stable, JSON-serializable feature record per function:

* CFG node and edge counts, plus McCabe cyclomatic complexity.
* Per-IL-level opcode histograms (LLIL/MLIL/HLIL), keyed by the stable
  opcode `name` (e.g. `"LLIL_ADD"`) so buckets survive BN releases that
  renumber the underlying enum values.
* Distinct callee count (call-graph fan-out).
* Distinct string-reference count.

No engine, no torch/numpy/pyarrow — this module is pure Python over BN
structures. Heavier downstream consumers (embedding, vectorization, on-disk
tables) live in sibling modules (`pipelines.py`, `embeddings.py`).

Import-time policy: `binaryninja` is not on PyPI, so we guard BN imports
behind `TYPE_CHECKING`. The module is importable in environments without
BN (CI, unit tests of pure helpers); the extraction functions naturally
require a live BN environment at call time.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Iterable

from ragnar_analysis_framework.core.il_adapter.base import (
    ILLevel,
    il_function_for,
    operation_name,
)
from ragnar_analysis_framework.core.identity import binary_sha256

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function


# ---------------------------------------------------------------------------
# Pure helpers (no BN dependency — unit-testable in CI without binaryninja)
# ---------------------------------------------------------------------------


def _cyclomatic_complexity(nodes: int, edges: int) -> int:
    """Return McCabe cyclomatic complexity `E - N + 2` for a single CFG.

    Clamped at a floor of 1 because a function with at least one basic block
    always has at least one linearly independent path. Empty CFGs (no
    blocks, no edges) return 0 by convention so callers can distinguish
    "no body" from "straight-line body".
    """
    if nodes <= 0:
        return 0
    return max(1, edges - nodes + 2)


def _histogram_from_names(names: Iterable[str]) -> dict[str, int]:
    """Bucket an iterable of opcode-name strings into a `{name: count}` dict.

    Returned dict is sorted by key so equal inputs produce identical dicts
    regardless of iteration order — important for deterministic hashing /
    snapshot tests downstream.
    """
    counts = Counter(names)
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionFeatures:
    """Numeric / categorical feature record for a single BN `Function`."""

    binary: str
    function_name: str
    function_start: int
    cfg_nodes: int
    cfg_edges: int
    cyclomatic_complexity: int
    callee_count: int
    string_ref_count: int
    llil_op_histogram: dict[str, int] = field(default_factory=dict)
    mlil_op_histogram: dict[str, int] = field(default_factory=dict)
    hlil_op_histogram: dict[str, int] = field(default_factory=dict)

    # Synthetic or in-memory features need not have a source identity.
    binary_sha256: str | None = None
    function_rva: int | None = None


def features_to_dict(feat: FunctionFeatures) -> dict:
    """Return a JSON-serializable dict for `feat`."""
    return asdict(feat)


# ---------------------------------------------------------------------------
# BN-dependent extractors (require a live binaryninja module at call time)
# ---------------------------------------------------------------------------


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Production logging should go through
    `binaryninja.log_warn`. We import lazily so this module remains
    importable in CI without BN.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _cfg_node_and_edge_counts(function: "Function") -> tuple[int, int]:
    """Return `(nodes, edges)` for `function`'s CFG.

    Edges are summed across each block's `outgoing_edges` so all branch
    successors (true/false, switch targets, unresolved indirects with
    resolved targets) contribute. This matches the standard McCabe count.
    """
    blocks = list(function.basic_blocks)
    nodes = len(blocks)
    edges = sum(len(bb.outgoing_edges) for bb in blocks)
    return nodes, edges


def _callee_count(function: "Function") -> int:
    """Count distinct non-None call targets reachable from `function`."""
    try:
        callees = function.callees
    except Exception as exc:  # pragma: no cover - BN edge cases
        _log_warn(f"features: function.callees raised for {function!r}: {exc}")
        return 0
    distinct: set[int] = set()
    for callee in callees or ():
        if callee is None:
            continue
        # `callees` may return Function objects or addresses depending on BN
        # build; key by start address when available, else by identity hash.
        start = getattr(callee, "start", None)
        distinct.add(start if start is not None else id(callee))
    return len(distinct)


def _string_ref_count(bv: "BinaryView", function: "Function") -> int:
    """Count distinct strings referenced by constants in `function`'s instructions.

    Walk this function's instructions and inspect the constants each
    instruction references via `function.get_constants_referenced_by(addr)`.
    For each constant whose `value` resolves to a string via
    `bv.get_string_at(value)`, dedupe by the string's start address.

    Cost: O(instructions_in_function * constants_per_instruction). This is
    the inverted form of the naive whole-binary walk (which is
    O(strings_in_bv * code_refs_per_string) per function); the win is
    significant on large binaries with many functions referencing few strings.

    Returns 0 if the function has no string-referencing constants, or on a
    BN-API exception (logged via `_log_warn`).

    NOTE: an earlier attempt used `function.get_code_refs_from()` — that
    method does not exist on BN's `Function` class (it's a `BinaryView`
    method that takes an address) and the AttributeError was caught
    silently, making every function report 0.
    """
    seen: set[int] = set()
    try:
        instructions = list(function.instructions)
    except Exception as exc:  # pragma: no cover - BN edge cases
        _log_warn(
            f"features: function.instructions raised for {function!r}: {exc}"
        )
        return 0

    for _insn_tokens, addr in instructions:
        try:
            consts = function.get_constants_referenced_by(addr)
        except Exception:
            # Per-address lookup failures are silently skipped; only a
            # full-iteration failure is worth a warning.
            continue
        for c in consts or ():
            val = getattr(c, "value", None)
            if not isinstance(val, int):
                continue
            try:
                s = bv.get_string_at(val)
            except Exception:
                continue
            if s is None:
                continue
            s_start = getattr(s, "start", None)
            if s_start is None:
                continue
            seen.add(s_start)

    return len(seen)


def _il_op_histogram(function: "Function", level: ILLevel) -> dict[str, int]:
    """Return `{opcode_name: count}` for one IL level of `function`.

    Returns an empty dict if the IL level is unavailable (e.g. some
    functions have no HLIL) or if walking the IL raises — a single
    pathological function shouldn't abort a whole-binary sweep.
    """
    try:
        il_func = il_function_for(function, level)
    except Exception as exc:
        _log_warn(
            f"features: il_function_for({function!r}, {level.value}) raised: {exc}"
        )
        return {}
    if il_func is None:
        return {}

    names: list[str] = []
    try:
        for block in il_func:
            for instr in block:
                names.append(operation_name(instr))
    except Exception as exc:
        _log_warn(
            f"features: walking {level.value} for {function!r} raised: {exc}"
        )
        return _histogram_from_names(names)

    return _histogram_from_names(names)


def _source_for_view(bv: "BinaryView | None") -> tuple[str, int] | None:
    if bv is None:
        return None
    try:
        base = bv.image_base
        if type(base) is not int or base < 0:
            raise ValueError("invalid image base")
        return binary_sha256(bv), base
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        # Features can still be used in memory; artifact writers require identity.
        _log_warn(f"features: source identity unavailable: {exc}")
        return None


def extract_function_features(
    function: "Function",
    *,
    source: tuple[str, int] | None = None,
) -> FunctionFeatures:
    """Extract one function; `source` can supply a precomputed (SHA-256, image base)."""
    bv = function.view
    if source is None:
        source = _source_for_view(bv)
    return _extract_function_features(function, bv, source)


def _extract_function_features(
    function: "Function",
    bv: "BinaryView | None",
    source: tuple[str, int] | None,
) -> FunctionFeatures:
    nodes, edges = _cfg_node_and_edge_counts(function)
    cyclomatic = _cyclomatic_complexity(nodes, edges)
    callees = _callee_count(function)
    string_refs = _string_ref_count(bv, function) if bv is not None else 0

    llil_hist = _il_op_histogram(function, ILLevel.LLIL)
    mlil_hist = _il_op_histogram(function, ILLevel.MLIL)
    hlil_hist = _il_op_histogram(function, ILLevel.HLIL)

    binary_name = ""
    if bv is not None:
        try:
            binary_name = bv.file.filename or ""
        except Exception:
            binary_name = ""

    start = function.start
    digest, rva = (None, None) if source is None else (source[0], start - source[1])
    return FunctionFeatures(
        binary=binary_name,
        function_name=function.name,
        function_start=start,
        cfg_nodes=nodes,
        cfg_edges=edges,
        cyclomatic_complexity=cyclomatic,
        callee_count=callees,
        string_ref_count=string_refs,
        llil_op_histogram=llil_hist,
        mlil_op_histogram=mlil_hist,
        hlil_op_histogram=hlil_hist,
        binary_sha256=digest,
        function_rva=rva,
    )


def extract_binary_features(
    bv: "BinaryView",
    *,
    source: tuple[str, int] | None = None,
) -> list[FunctionFeatures]:
    """Extract every function in `bv`, computing its raw image identity once.

    Per-function exceptions are caught and logged so one malformed function
    doesn't kill a binary-wide sweep.
    `source` can supply an already-computed (SHA-256, image base).
    """
    if source is None:
        source = _source_for_view(bv)
    results: list[FunctionFeatures] = []
    for function in bv.functions:
        try:
            results.append(_extract_function_features(function, function.view, source))
        except Exception as exc:
            _log_warn(
                f"features: extract_function_features failed for "
                f"{getattr(function, 'name', '<unknown>')}: {exc}"
            )
    return results


__all__ = [
    "FunctionFeatures",
    "extract_function_features",
    "extract_binary_features",
    "features_to_dict",
]
