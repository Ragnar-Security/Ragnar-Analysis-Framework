"""Taint value domain — `(concrete_value, taint_set)` lattice.

A `TaintedValue` pairs a concrete integer (semantics identical to
`ConcreteDomain`) with a `frozenset[str]` of taint *labels* that
identify which sources flowed into it. Every binary operation
propagates the union of its operands' label sets; unary operations and
width conversions propagate the operand's label set unchanged.

The concrete arithmetic itself is delegated to a `ConcreteDomain`
instance — taint is a thin label-tracking wrapper, *not* a re-derivation
of width-correct integer semantics. That keeps the two domains in
lockstep: if `ConcreteDomain` gets a bug fix, `TaintDomain` inherits it.

Joins
-----

`join` is the actual lattice operation: at a CFG merge, labels are
unioned. If the concrete values agree the result is unambiguous; if
they disagree we pick `a.value` (mirroring `ConcreteDomain.join`'s
"keep moving" stance) and log a debug — the *labels* still merge
losslessly, which is the whole point of using this domain.

Memory caveat
-------------

This Domain's byte-level interface (`value_to_bytes` / `bytes_to_value`)
is label-lossy *by itself*: it serializes a `TaintedValue` to plain
bytes and rebuilds one with an empty label set, so labels cannot ride
through the raw byte interface alone. The taint *analysis*
(`analyses/taint.py`) compensates by composing this Domain with a
`TaintedMemory` backend (`core/memory/tainted.py`), which carries a
**per-byte shadow label set** alongside the concrete bytes — so a
tainted value spilled to a stack slot / buffer and reloaded keeps its
labels. On top of that, the libc copy summaries
(`strcpy` / `strncpy` / `strcat` / `memcpy` in `core/procedures.py`)
copy through the domain value path over that same `TaintedMemory`, so
taint flows src->dst across a summarised copy. The one
remaining gap is sprintf/snprintf variadic-data taint (format
expansion), which needs format-string parsing.

Sources
-------

Seed source registers with `tainted(value, *labels)`; everything that
flows from there picks up the labels automatically. `untainted(value)`
is the obvious dual for plain constants you want to inject explicitly.
All logging goes through `binaryninja.log_*`
when BN is available, falling back to stderr in CI / unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ragnar_analysis_framework.core.domain.base import Domain
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain, _mask


def _log_debug(msg: str) -> None:
    """Route debug messages through BN's logger if available, else stderr.

    Mirrors the lazy-import pattern used by `ConcreteDomain` so this
    module stays importable in CI without `binaryninja`.
    """
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


@dataclass(frozen=True)
class TaintedValue:
    """Concrete value plus an attached set of taint labels.

    Frozen so it's hashable and safe to use as a dict value or memo
    key. `value` is masked to whatever width the producing op declared
    (the wrapper doesn't re-mask — `ConcreteDomain` already did).
    """

    value: int
    labels: frozenset[str] = field(default_factory=frozenset)


# Type aliases for the small helper signatures below — keeps the public
# `TaintDomain` body readable when we wire up two dozen ops in series.
_BinOp = Callable[[int, int, int], int]
_UnOp = Callable[[int, int], int]
_ExtOp = Callable[[int, int, int], int]
_CmpOp = Callable[[int, int, int], bool]


class TaintDomain(Domain[TaintedValue]):
    """`Domain[TaintedValue]` — concrete arithmetic with label tracking.

    Composes a `ConcreteDomain` for value semantics and wraps each op
    to union operand labels onto the result. See the module docstring
    for the join semantics and memory caveat.
    """

    def __init__(self, concrete: Optional[ConcreteDomain] = None) -> None:
        # Allow callers (and tests) to share a `ConcreteDomain` instance
        # if they want; defaulting to a fresh one means `TaintDomain()`
        # works with no arguments, matching `ConcreteDomain()`'s ergonomics.
        self._concrete = concrete if concrete is not None else ConcreteDomain()

    # ------------------------------------------------------------------
    # Internal wrappers — DRY the value-delegation + label-union pattern.
    # ------------------------------------------------------------------
    def _wrap_binary(
        self, op: _BinOp, a: TaintedValue, b: TaintedValue, size: int
    ) -> TaintedValue:
        return TaintedValue(value=op(a.value, b.value, size), labels=a.labels | b.labels)

    def _wrap_unary(self, op: _UnOp, a: TaintedValue, size: int) -> TaintedValue:
        return TaintedValue(value=op(a.value, size), labels=a.labels)

    def _wrap_ext(
        self, op: _ExtOp, a: TaintedValue, from_size: int, to_size: int
    ) -> TaintedValue:
        return TaintedValue(value=op(a.value, from_size, to_size), labels=a.labels)

    def _wrap_cmp(
        self, op: _CmpOp, a: TaintedValue, b: TaintedValue, size: int
    ) -> TaintedValue:
        # Comparisons collapse to a 0/1 in `value` but still carry the
        # taint of both operands — useful for taint-on-branch analyses.
        return TaintedValue(
            value=1 if op(a.value, b.value, size) else 0,
            labels=a.labels | b.labels,
        )

    # ------------------------------------------------------------------
    # Constants & lifting — no labels by default.
    # ------------------------------------------------------------------
    def const(self, value: int, size: int) -> TaintedValue:
        return TaintedValue(value=self._concrete.const(value, size), labels=frozenset())

    def const_ptr(self, value: int, size: int) -> TaintedValue:
        return TaintedValue(value=self._concrete.const_ptr(value, size), labels=frozenset())

    def undef(self, size: int) -> TaintedValue:
        return TaintedValue(value=self._concrete.undef(size), labels=frozenset())

    # ------------------------------------------------------------------
    # Arithmetic / bitwise.
    # ------------------------------------------------------------------
    def add(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.add, a, b, size)

    def sub(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.sub, a, b, size)

    def and_(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.and_, a, b, size)

    def or_(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.or_, a, b, size)

    def xor(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.xor, a, b, size)

    def shl(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.shl, a, b, size)

    def lshr(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.lshr, a, b, size)

    def ashr(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.ashr, a, b, size)

    def mul(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.mul, a, b, size)

    def divu(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.divu, a, b, size)

    def divs(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.divs, a, b, size)

    def modu(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.modu, a, b, size)

    def mods(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_binary(self._concrete.mods, a, b, size)

    # Unary.
    def neg(self, a: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_unary(self._concrete.neg, a, size)

    def not_(self, a: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_unary(self._concrete.not_, a, size)

    # Width conversions.
    def sext(self, a: TaintedValue, from_size: int, to_size: int) -> TaintedValue:
        return self._wrap_ext(self._concrete.sext, a, from_size, to_size)

    def zext(self, a: TaintedValue, from_size: int, to_size: int) -> TaintedValue:
        return self._wrap_ext(self._concrete.zext, a, from_size, to_size)

    # ------------------------------------------------------------------
    # Memory byte conversions — see module docstring "Memory caveat".
    # Bytes loaded from `State.memory` carry no labels; storing strips
    # the label set down to the raw value-bytes only.
    # ------------------------------------------------------------------
    def bytes_to_value(self, data: bytes, size: int) -> TaintedValue:
        return TaintedValue(
            value=self._concrete.bytes_to_value(data, size),
            labels=frozenset(),
        )

    def value_to_bytes(self, value: TaintedValue, size: int) -> bytes:
        # Mask explicitly here too rather than trusting the upstream
        # producer — defends against a caller that hand-built a
        # `TaintedValue(value=oversized_int, ...)`.
        return (value.value & _mask(size)).to_bytes(size, "little")

    # ------------------------------------------------------------------
    # Comparisons — labels union; value is 0/1.
    # ------------------------------------------------------------------
    def cmp_eq(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_eq, a, b, size)

    def cmp_ne(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_ne, a, b, size)

    def cmp_slt(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_slt, a, b, size)

    def cmp_sle(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_sle, a, b, size)

    def cmp_sgt(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_sgt, a, b, size)

    def cmp_sge(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_sge, a, b, size)

    def cmp_ult(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_ult, a, b, size)

    def cmp_ule(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_ule, a, b, size)

    def cmp_ugt(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_ugt, a, b, size)

    def cmp_uge(self, a: TaintedValue, b: TaintedValue, size: int) -> TaintedValue:
        return self._wrap_cmp(self._concrete.cmp_uge, a, b, size)

    # ------------------------------------------------------------------
    # Address concretization — the concrete component is always present,
    # so a taint-domain address always resolves. Labels are irrelevant
    # to *where* the access lands (only the byte model can't carry them).
    # ------------------------------------------------------------------
    def try_concretize(self, value: TaintedValue) -> Optional[int]:
        # Mask to the unsigned pointer-width form before returning so a
        # raw-negative concrete component (e.g. -1) indexes `State.memory`
        # at the same key as its unsigned form. `TaintedValue` carries no
        # per-value width, so assume a 64-bit pointer (matching
        # `ConcreteDomain.try_concretize`).
        return int(value.value) & ((1 << 64) - 1)

    # ------------------------------------------------------------------
    # Control-flow predicate — value is always concrete here, so
    # `is_true` is always decidable. Labels don't influence the branch.
    # ------------------------------------------------------------------
    def is_true(self, v: TaintedValue) -> Optional[bool]:
        return bool(v.value)

    # ------------------------------------------------------------------
    # Lattice join — the real reason this domain exists.
    # ------------------------------------------------------------------
    def join(self, a: TaintedValue, b: TaintedValue) -> TaintedValue:
        merged_labels = a.labels | b.labels
        if a.value == b.value:
            return TaintedValue(value=a.value, labels=merged_labels)
        # Concrete values diverge — pick `a.value` (mirrors
        # ConcreteDomain.join's "keep moving") and log; labels still
        # merge losslessly, which is the point of the taint lattice.
        _log_debug(
            f"TaintDomain.join: lossy concrete merge a.value={a.value!r} "
            f"b.value={b.value!r}; labels unioned to {sorted(merged_labels)!r}"
        )
        return TaintedValue(value=a.value, labels=merged_labels)


# ----------------------------------------------------------------------
# Public helpers — used by taint analysis to seed source regs.
# ----------------------------------------------------------------------
def tainted(value: int, *labels: str) -> TaintedValue:
    """Construct a `TaintedValue` with explicit labels — typically for sources.

    Example: `state.regs["arg0"] = tainted(argv_addr, "argv")` before
    calling `engine.run()` to mark `argv` as a taint source.
    """
    return TaintedValue(value=value, labels=frozenset(labels))


def untainted(value: int) -> TaintedValue:
    """Construct a clean `TaintedValue` — convenience dual of `tainted`."""
    return TaintedValue(value=value, labels=frozenset())


__all__ = ["TaintDomain", "TaintedValue", "tainted", "untainted"]
