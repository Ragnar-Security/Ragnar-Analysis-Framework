"""Concolic value domain — concrete + optional symbolic shadow.

Concolic execution mixes concrete and symbolic semantics: every value
flows concretely (so arithmetic stays fast and `is_true` is always
decidable), and *additionally* carries an optional z3 BitVec "shadow"
expression that tracks how the value depends on tainted inputs. The
concrete component drives control flow; the symbolic shadow drives the
path condition the iterative-deepening loop solves to discover
alternative paths.

This module implements `Domain[ConcolicValue]`. It composes
`ConcreteDomain` (for the concrete arithmetic — the masking and signed
compare rules are non-trivial and already correct there) with the same
lazy z3 helper `SymbolicDomain` uses (`_z3`). The result:

* `ConcreteDomain` handles the int math.
* z3 BitVec ops handle the symbolic math, but only when at least one
  operand has a symbolic shadow.
* Purely-concrete operations (both operands' `symbolic is None`)
  short-circuit the shadow to `None` — no solver involvement, no
  shadow build-up for code that doesn't touch tainted inputs.

Where the symbolic shadow gets dropped
--------------------------------------

* `value_to_bytes`. Byte-addressed memory (`State.memory: dict[int,
  int]`) can't carry a z3 expression. We always serialise the concrete
  component and warn (debug log) so callers know info was lost on the
  store. Loads via `bytes_to_value` come back purely concrete; this is
  the same caveat `SymbolicDomain` documents and ultimately blocks
  symbolic memory writes.
* `join`. A real concolic merge needs the path condition of each
  incoming arm, which only the driver has. We return `a` with a warn
  (mirrors `SymbolicDomain.join`). The concolic driver pursues paths
  separately rather than merging, so in practice this never fires.
* Procedure summaries. Summaries run against the concrete state today
  (taint marks the result as `untainted`); the analogous behaviour for
  concolic would be to also strip the symbolic shadow on summary
  results. We don't intercept that here — the driver is responsible
  for whatever post-summary policy it wants.

Why a tuple-shaped value (concrete, symbolic) rather than two parallel
states
----------------------------------------------------------------------

We considered running two `State`s side-by-side (one concrete, one
symbolic) and copying the concrete answer to drive control flow. The
single-State design wins because:

* The engine and adapters already take a single `State[V]`; reusing
  them with `V = ConcolicValue` requires zero changes downstream.
* Forking on a branch only has to clone one State (the concolic one),
  not two; the symbolic shadow rides along for free.
* Memory loads/stores stay simple — one `State.memory`, one
  `bytes_to_value`/`value_to_bytes` per load/store.

The cost: the value type is slightly fatter (dataclass with three
fields rather than a bare int or z3 expr). This is the right trade.

All logging goes through `binaryninja.log_*`
when BN is available, falling back to stderr in CI / unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ragnar_analysis_framework.core.domain.base import Domain
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.symbex.domain.symbolic import _z3, resize_expr


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the lazy-import pattern from `concrete.py` / `symbolic.py`
    so this module stays importable in CI without `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _log_debug(msg: str) -> None:
    """Route debug logs through BN's logger if available, else drop.

    The concolic domain drops symbolic shadows in a couple of places
    that aren't outright errors (memory writes, join). Using debug
    rather than warn so a chatty memory-heavy run doesn't flood the log
    pane, while still being inspectable when needed.
    """
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        return


@dataclass(frozen=True)
class ConcolicValue:
    """A value carrying a concrete int and an optional z3 BitVec shadow.

    Attributes:
        concrete: The Python int that flows through arithmetic and
            decides every `is_true`. Masked per-op to the declared
            width by `ConcreteDomain`.
        symbolic: The z3 `BitVecRef` expression that mirrors the same
            computation in symbolic form, OR `None` when this value
            has no symbolic component (purely concrete). Typed as `Any`
            so the module imports cleanly without z3 installed.
        size: Width in BYTES (matches the rest of the Domain protocol).
            Comparisons collapse to size=1 (a one-byte 0-or-1) as in
            `SymbolicDomain`, so a comparison result can plug straight
            into `cmp_eq(r, const(0))` without a type switch.

    Frozen / hashable: this value can be safely used as dict / set
    keys. z3 expressions are themselves hashable.

    The pair-shape mirrors `TaintedValue` (concrete + label). Both
    keep the concrete component as the "ground truth" the engine reads
    via `is_true`; the side-channel (label / shadow) propagates without
    affecting control flow.
    """

    concrete: int
    symbolic: Any  # Optional[z3.BitVecRef]; Any to keep the module z3-import-free.
    size: int


def _lift_symbolic(v: ConcolicValue) -> Any:
    """Return a z3 BitVec for `v`'s symbolic component.

    If `v.symbolic` is set, return it. Otherwise lift `v.concrete` into
    a fresh `BitVecVal(v.concrete, v.size*8)` so the caller can build a
    z3 expression mixing concrete and symbolic operands. This is what
    keeps the "either side symbolic ⇒ result symbolic" rule simple.
    """
    z3 = _z3()
    if v.symbolic is not None:
        return v.symbolic
    return z3.BitVecVal(v.concrete, v.size * 8)


def _has_any_symbolic(*values: ConcolicValue) -> bool:
    """True if any of `values` carries a symbolic shadow."""
    return any(v.symbolic is not None for v in values)


class ConcolicDomain(Domain[ConcolicValue]):
    """`Domain[ConcolicValue]` — concrete int + optional z3 BitVec shadow.

    Concrete arithmetic always runs (cheap; `ConcreteDomain` already
    handles masking and signed semantics). Symbolic arithmetic only
    runs when at least one operand has a shadow — this keeps the
    shadow free of pure-concrete sub-expressions, which would balloon
    the z3 term size and bog down solver checks for no benefit.

    Comparison results follow `SymbolicDomain`'s convention: result is
    size=1 carrying `0` or `1` concretely, with the symbolic shadow
    wrapped as `If(cond, BitVecVal(1, 8), BitVecVal(0, 8))` when
    either input was symbolic. This means a chain like
    `cmp_eq(a, b) ^ 1` still has a meaningful symbolic shadow.

    `is_true(v)` returns `bool(v.concrete)` UNCONDITIONALLY — that's
    the concolic essence: the concrete value drives execution. The
    symbolic shadow is purely a side-channel for the driver to build
    path conditions; it has no say in which branch the engine takes.

    Memory: `value_to_bytes` serialises the concrete component (always
    defined) and drops any symbolic shadow with a debug log. Loaded
    bytes come back via `bytes_to_value` with `symbolic = None`.
    This matches `State.memory`'s byte-dict shape; a real symbolic
    memory model would need to replace `State.memory` outright.
    """

    def __init__(self) -> None:
        # Compose: defer the concrete arithmetic to ConcreteDomain so
        # masking / signed-compare semantics are shared with the rest
        # of the stack. Per-instance for symmetry with SymbolicDomain.
        self._concrete = ConcreteDomain()
        # Monotonic counter for `undef` naming, same shape as
        # SymbolicDomain. Per-instance so two domains can coexist
        # without colliding on names.
        self._undef_counter = 0

    # ------------------------------------------------------------------
    # Constants & lifting — concrete only; no symbolic shadow.
    # ------------------------------------------------------------------
    def const(self, value: int, size: int) -> ConcolicValue:
        return ConcolicValue(
            concrete=self._concrete.const(value, size),
            symbolic=None,
            size=size,
        )

    def const_ptr(self, value: int, size: int) -> ConcolicValue:
        return ConcolicValue(
            concrete=self._concrete.const_ptr(value, size),
            symbolic=None,
            size=size,
        )

    def undef(self, size: int) -> ConcolicValue:
        # Uninitialized concolic reads come back as `(0, None, size)`,
        # matching the concrete domain's "treat undef as 0" stance.
        # Callers that want a truly free symbolic input must pre-seed
        # the register via the driver's `ConcolicSeed` API; `undef`
        # is the engine-internal default for unread state.
        self._undef_counter += 1
        return ConcolicValue(
            concrete=self._concrete.undef(size),
            symbolic=None,
            size=size,
        )

    # ------------------------------------------------------------------
    # Internal helpers for combining the concrete + symbolic paths.
    # ------------------------------------------------------------------
    def _binop_symbolic(
        self,
        a: ConcolicValue,
        b: ConcolicValue,
        z3_op: Any,
    ) -> Any:
        """Build the symbolic side of a binary op via a z3 callable.

        `z3_op(ae, be)` is the z3-level binary op (e.g. `lambda x, y: x + y`,
        or `z3.UDiv`). We lift each operand via `_lift_symbolic` so a
        purely-concrete operand becomes a `BitVecVal`, then apply
        `z3_op`. The result is a `BitVecRef` of width `a.size * 8`
        (assumed matching b.size; the Domain protocol guarantees this).

        Width-mismatch coercion is intentionally NOT done here — the
        Domain protocol promises matching widths, and the concrete-side
        compute will independently mask via `_concrete.<op>`. If a
        downstream user does feed mismatched widths, z3 will raise from
        the operator and the analysis fails fast; this is the same
        contract `SymbolicDomain` uses (it does coerce, but only as a
        defensive belt-and-braces).
        """
        ae = _lift_symbolic(a)
        be = _lift_symbolic(b)
        return z3_op(ae, be)

    def _shift_symbolic(
        self, a: ConcolicValue, b: ConcolicValue, z3_op: Any, *, signed: bool = False
    ) -> Any:
        """Build a shift whose count may have a different width from its value.

        z3 needs equal widths.  Shifting at the wider of the two keeps a large
        count exact, and the result is cut back to the width of the value.
        """
        value, count = _lift_symbolic(a), _lift_symbolic(b)
        value_size, count_size = value.size() // 8, count.size() // 8
        width = max(value_size, count_size)
        shifted = z3_op(
            resize_expr(value, value_size, width, signed=signed),
            resize_expr(count, count_size, width, signed=False),
        )
        return resize_expr(shifted, width, value_size, signed=False)

    # ------------------------------------------------------------------
    # Arithmetic / bitwise. Concrete always runs via _concrete; symbolic
    # runs only when either operand has a shadow.
    # ------------------------------------------------------------------
    def add(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.add(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x + y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def sub(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.sub(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x - y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def and_(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.and_(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x & y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def or_(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.or_(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x | y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def xor(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.xor(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x ^ y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    # Shifts. z3 BitVec `<<` is logical-left; `>>` is **arithmetic**
    # (sign-extending) — same caveats as SymbolicDomain.
    def shl(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.shl(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._shift_symbolic(a, b, lambda x, y: x << y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def lshr(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.lshr(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            z3 = _z3()
            sym = self._shift_symbolic(a, b, z3.LShR)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def ashr(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.ashr(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            # z3 BitVec `>>` is arithmetic — what we want.
            sym = self._shift_symbolic(a, b, lambda x, y: x >> y, signed=True)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    # Multiplicative.
    def mul(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.mul(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            sym = self._binop_symbolic(a, b, lambda x, y: x * y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def divu(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.divu(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            z3 = _z3()
            sym = self._binop_symbolic(a, b, z3.UDiv)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def divs(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.divs(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            # z3 BitVec `/` is signed truncated — matches divs.
            sym = self._binop_symbolic(a, b, lambda x, y: x / y)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def modu(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.modu(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            z3 = _z3()
            sym = self._binop_symbolic(a, b, z3.URem)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def mods(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.mods(a.concrete, b.concrete, size)
        if _has_any_symbolic(a, b):
            # C99 signed remainder: sign of DIVIDEND (SRem).
            # z3 BitVec `%` is SMod (sign of DIVISOR) — wrong for C.
            # Use z3.SRem so the symbolic shadow agrees with ConcreteDomain.mods.
            z3 = _z3()
            sym = self._binop_symbolic(a, b, z3.SRem)
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    # Unary.
    def neg(self, a: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.neg(a.concrete, size)
        if a.symbolic is not None:
            sym = -a.symbolic
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    def not_(self, a: ConcolicValue, size: int) -> ConcolicValue:
        c = self._concrete.not_(a.concrete, size)
        if a.symbolic is not None:
            sym = ~a.symbolic
        else:
            sym = None
        return ConcolicValue(c, sym, size)

    # Width conversions.
    def sext(
        self, a: ConcolicValue, from_size: int, to_size: int
    ) -> ConcolicValue:
        c = self._concrete.sext(a.concrete, from_size, to_size)
        if a.symbolic is not None:
            sym = resize_expr(a.symbolic, from_size, to_size, signed=True)
        else:
            sym = None
        return ConcolicValue(c, sym, to_size)

    def zext(
        self, a: ConcolicValue, from_size: int, to_size: int
    ) -> ConcolicValue:
        c = self._concrete.zext(a.concrete, from_size, to_size)
        if a.symbolic is not None:
            sym = resize_expr(a.symbolic, from_size, to_size, signed=False)
        else:
            sym = None
        return ConcolicValue(c, sym, to_size)

    # ------------------------------------------------------------------
    # Memory byte conversions.
    #
    # Loaded bytes come back purely concrete — symbolic memory writes
    # are out of scope (same caveat as SymbolicDomain).
    # `value_to_bytes` ALWAYS succeeds because the concrete component is
    # always present; the symbolic shadow is dropped with a debug log
    # when it was non-None, so a downstream analysis that reads the
    # cell back via `bytes_to_value` won't see a stale symbolic shadow.
    # ------------------------------------------------------------------
    def bytes_to_value(self, data: bytes, size: int) -> ConcolicValue:
        return ConcolicValue(
            concrete=self._concrete.bytes_to_value(data, size),
            symbolic=None,
            size=size,
        )

    def value_to_bytes(self, value: ConcolicValue, size: int) -> bytes:
        if value.symbolic is not None:
            _log_debug(
                "ConcolicDomain.value_to_bytes: dropping symbolic shadow on "
                "store (byte-addressed memory cannot carry z3 expressions)"
            )
        return self._concrete.value_to_bytes(value.concrete, size)

    # ------------------------------------------------------------------
    # Comparisons. Concrete is `1` or `0` (from `_concrete.cmp_*`);
    # symbolic shadow uses z3.If when either input was symbolic.
    # ------------------------------------------------------------------
    def _wrap_bool(
        self,
        a: ConcolicValue,
        b: ConcolicValue,
        concrete_bool: bool,
        z3_pred_op: Any,
    ) -> ConcolicValue:
        """Build a 1-byte concolic compare result.

        `concrete_bool` is the boolean answer from `_concrete.cmp_*`.
        We force it to int 0/1 here so the concrete side stays inside
        the BitVec-of-width-1 convention.

        `z3_pred_op(ae, be)` returns a z3 BoolRef. We wrap it back into
        an 8-bit BitVec via `z3.If(cond, BitVecVal(1, 8), BitVecVal(0, 8))`,
        matching SymbolicDomain's convention so a concolic compare can
        feed straight into another compare op.
        """
        concrete_int = 1 if concrete_bool else 0
        if _has_any_symbolic(a, b):
            z3 = _z3()
            ae = _lift_symbolic(a)
            be = _lift_symbolic(b)
            cond = z3_pred_op(ae, be)
            sym = z3.If(cond, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8))
        else:
            sym = None
        return ConcolicValue(concrete_int, sym, 1)

    def cmp_eq(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        return self._wrap_bool(
            a, b, self._concrete.cmp_eq(a.concrete, b.concrete, size),
            lambda x, y: x == y,
        )

    def cmp_ne(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        return self._wrap_bool(
            a, b, self._concrete.cmp_ne(a.concrete, b.concrete, size),
            lambda x, y: x != y,
        )

    def cmp_slt(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        # z3 BitVec `<` is signed — matches ConcreteDomain.cmp_slt.
        return self._wrap_bool(
            a, b, self._concrete.cmp_slt(a.concrete, b.concrete, size),
            lambda x, y: x < y,
        )

    def cmp_sle(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        return self._wrap_bool(
            a, b, self._concrete.cmp_sle(a.concrete, b.concrete, size),
            lambda x, y: x <= y,
        )

    def cmp_sgt(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        return self._wrap_bool(
            a, b, self._concrete.cmp_sgt(a.concrete, b.concrete, size),
            lambda x, y: x > y,
        )

    def cmp_sge(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        return self._wrap_bool(
            a, b, self._concrete.cmp_sge(a.concrete, b.concrete, size),
            lambda x, y: x >= y,
        )

    def cmp_ult(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        def _pred(x: Any, y: Any) -> Any:
            z3 = _z3()
            return z3.ULT(x, y)
        return self._wrap_bool(
            a, b, self._concrete.cmp_ult(a.concrete, b.concrete, size), _pred,
        )

    def cmp_ule(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        def _pred(x: Any, y: Any) -> Any:
            z3 = _z3()
            return z3.ULE(x, y)
        return self._wrap_bool(
            a, b, self._concrete.cmp_ule(a.concrete, b.concrete, size), _pred,
        )

    def cmp_ugt(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        def _pred(x: Any, y: Any) -> Any:
            z3 = _z3()
            return z3.UGT(x, y)
        return self._wrap_bool(
            a, b, self._concrete.cmp_ugt(a.concrete, b.concrete, size), _pred,
        )

    def cmp_uge(self, a: ConcolicValue, b: ConcolicValue, size: int) -> ConcolicValue:
        def _pred(x: Any, y: Any) -> Any:
            z3 = _z3()
            return z3.UGE(x, y)
        return self._wrap_bool(
            a, b, self._concrete.cmp_uge(a.concrete, b.concrete, size), _pred,
        )

    # ------------------------------------------------------------------
    # Address concretization — the concrete component always drives the
    # access, exactly like `is_true`. The symbolic shadow is a side
    # channel for path conditions; it never decides *where* memory is
    # touched. So a concolic address always resolves to its concrete int.
    # ------------------------------------------------------------------
    def try_concretize(self, value: ConcolicValue) -> Optional[int]:
        # Mask to the unsigned representation at this value's own width
        # before returning so a raw-negative concrete component indexes
        # `State.memory` at the same key as its unsigned form.
        # `ConcolicValue` carries `size`, so mask to exactly that width.
        bits = value.size * 8
        return int(value.concrete) & ((1 << bits) - 1) if bits > 0 else 0

    # ------------------------------------------------------------------
    # Control-flow predicate — always decided by the concrete component.
    #
    # This is THE concolic essence. Even if `v.symbolic` is a complex
    # z3 expression, `is_true(v)` returns the concrete bool. The driver
    # then accumulates the *symbolic* shadow into the path condition so
    # iterative deepening can later flip the branch by solving for new
    # inputs.
    # ------------------------------------------------------------------
    def is_true(self, v: ConcolicValue) -> Optional[bool]:
        return bool(v.concrete)

    # ------------------------------------------------------------------
    # Lattice join — placeholder, same caveat as SymbolicDomain.
    # A real concolic merge needs the path condition of each incoming
    # arm. The driver explores paths separately rather than merging,
    # so `join` is only invoked if some future analysis layers
    # CFG-merge semantics on top — at which point this returns `a`
    # and logs a warning to keep things moving. Don't break the engine
    # by raising; do shout loud enough that callers know it happened.
    # ------------------------------------------------------------------
    def join(
        self,
        a: ConcolicValue,
        b: ConcolicValue,
        guard: Optional[Any] = None,
    ) -> ConcolicValue:
        """Merge two ``ConcolicValue``s into one.

        Parameters
        ----------
        a, b : ConcolicValue
            The two operands to merge.
        guard : z3 ``BoolRef`` | None
            A path-discrimination guard (see ``SymbolicDomain.join``).

            * With a guard: the symbolic shadow is merged as
              ``If(guard, a.symbolic, b.symbolic)``; the concrete
              component takes ``a.concrete`` (the concrete path followed
              was the one that produced ``a``).
            * Without a guard: falls back to returning ``a`` with a
              warning.

        Notes
        -----
        The concolic iterative-deepening driver does NOT call ``join``:
        it runs paths separately and synthesises new inputs via the
        symbolic shadow.  The guard-based ``join`` here is for callers
        that explicitly merge concolic states (e.g. the simgr merge).

        **Concrete component is NOT branch-consistent.** The merged value's
        *symbolic shadow* is an exact ``If(guard, a, b)``, but its *concrete*
        component collapses to ``a.concrete`` (the guard-True branch).  Because
        concolic control flow (``is_true``, address concretization) reads only
        the concrete track, a state resumed under CONCRETE execution after a
        merge follows A's path only; B's concrete path is recoverable solely
        through the symbolic shadow / solver.  The flat-int concrete model
        cannot express a guard-dependent concrete value, so true concrete
        branch-consistency post-merge would require a richer concrete
        model.  A differing ``b.concrete`` is dropped — a warning
        is emitted below so the lossy case is observable.
        """
        if guard is not None:
            z3 = _z3()
            if a.concrete != b.concrete:
                _log_warn(
                    "ConcolicDomain.join: discarding b.concrete="
                    f"{b.concrete!r} (keeping a.concrete={a.concrete!r}); the "
                    "symbolic shadow is an exact If(guard, a, b) but the "
                    "concrete track follows A only.  Concrete-driven execution "
                    "after this merge takes A's branch; use the symbolic shadow "
                    "to recover B."
                )
            # Merge the symbolic shadows with If(guard, ...).
            sym_a = a.symbolic if a.symbolic is not None else z3.BitVecVal(a.concrete, a.size * 8)
            sym_b = b.symbolic if b.symbolic is not None else z3.BitVecVal(b.concrete, b.size * 8)
            # Coerce to matching widths.
            bits_a = sym_a.size()
            bits_b = sym_b.size()
            if bits_a != bits_b:
                if bits_a < bits_b:
                    sym_a = z3.ZeroExt(bits_b - bits_a, sym_a)
                else:
                    sym_b = z3.ZeroExt(bits_a - bits_b, sym_b)
            merged_sym = z3.If(guard, sym_a, sym_b)
            merged_size = max(a.size, b.size)
            return ConcolicValue(concrete=a.concrete, symbolic=merged_sym, size=merged_size)
        _log_warn(
            "ConcolicDomain.join: no guard supplied — lossy merge; "
            "returning a. Iterative-deepening drivers should not call join. "
            "Pass guard=<z3.Bool> from the merge driver for an exact join."
        )
        return a


__all__ = ["ConcolicDomain", "ConcolicValue"]
