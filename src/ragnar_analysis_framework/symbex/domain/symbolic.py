"""Symbolic value domain — z3 BitVec expressions for symbolic execution.

Every Domain op produces a z3 expression
instead of a concrete int, so the same `Engine` + IL adapter combination
that drives `ConcreteDomain` (the emulator) and `TaintDomain`
can also run symbolic execution.

The value type is `SymbolicValue`, a frozen dataclass that pairs a z3
`BitVecRef` with its declared byte-width. Width travels with the value
so width-sensitive ops (compares, sext/zext, the memory marshallers)
don't have to re-derive it from the z3 expression.

Engine integration
------------------

`is_true(v)` returns `None` *unconditionally* in this domain — z3
expressions are symbolic by construction; the concrete answer requires
a solver call, which the symbex driver handles. The plain
`Engine` treats `is_true is None` as "take the True branch and log a
warning"; under the symbex driver the state is forked instead. Forking is
intentionally not in this module: the domain stays pure, the driver forks.

z3 install
----------

`z3-solver` is an *optional* extra (see `pyproject.toml`'s
`[project.optional-dependencies] symbex`). The module imports cleanly
without z3; the import is deferred into `_z3()` so any method call
raises a clear ImportError with the install hint. Construction
(`SymbolicDomain()`) does NOT require z3 — only method invocation does.
Install with::

    uv sync --extra symbex

What this domain does not do
----------------------------

* **Path conditions / fork support.** `is_true` returning `None` is
  necessary but not sufficient: the engine has to fork the state and
  add the predicate to one branch's path condition. The symbex driver does this.
* **Symbolic memory writes.** `value_to_bytes` only works on concrete
  `BitVecVal` expressions. A truly symbolic store needs either a
  per-byte symbolic memory model (``PagedSymbolicMemory``).
* **Lattice join.** Concrete-style merge isn't right for symbolic
  states; a proper join needs the incoming path conditions. Today
  `join(a, b)` returns `a` with a warning (mirroring
  `ConcreteDomain.join`), unless a merge guard is supplied.
* **Concolic mixing.** Combining concrete values for known inputs with
  symbolic for unknowns belongs to ``ConcolicDomain``.

All logging goes through `binaryninja.log_*`
when BN is available, falling back to stderr in CI / unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ragnar_analysis_framework.core.domain.base import Domain


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the lazy-import pattern from `concrete.py` / `taint.py` so
    this module stays importable in CI without `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _z3() -> Any:
    """Lazy z3 import. Raises ImportError with a clear install hint.

    Centralising the import here keeps the module top-level free of any
    z3 dependency, so `from ... import SymbolicDomain` succeeds in
    environments that haven't opted into the symbex extra. The first
    call into any value-producing method triggers the real import.
    """
    try:
        import z3  # type: ignore[import-not-found]

        return z3
    except ImportError as exc:
        raise ImportError(
            "SymbolicDomain requires z3-solver. Install with: "
            "`uv sync --extra symbex`"
        ) from exc


@dataclass(frozen=True)
class SymbolicValue:
    """A z3 BitVec expression paired with its declared byte-width.

    `expr` — the underlying z3 expression (`BitVecRef`). Typed as `Any`
    so this module imports cleanly without z3 installed; callers that
    have z3 in scope can narrow as needed.
    `size` — width in BYTES (matches the rest of the Domain protocol).
    Comparisons collapse to a 1-byte BitVec (`size == 1`) carrying 0 or
    1, so the engine's `is_true` round-trip stays inside the BitVec
    world; see the class docstring on cmp_* below.

    Frozen so it's hashable and safe to drop into memo keys / dict
    values. The wrapped z3 expression is itself hashable.
    """

    expr: Any
    size: int


def resize_expr(expr: Any, from_size: int, to_size: int, *, signed: bool) -> Any:
    """Convert a z3 BitVec from ``from_size`` to ``to_size`` bytes.

    The wrapped expression can be wider or narrower than its declared size
    elsewhere in this package, so it is first fitted to exactly ``from_size``.
    Narrowing keeps the low bytes.
    """
    z3 = _z3()
    extend = z3.SignExt if signed else z3.ZeroExt
    for bits in (from_size * 8, to_size * 8):
        if expr.size() > bits:
            expr = z3.Extract(bits - 1, 0, expr)
        elif expr.size() < bits:
            expr = extend(bits - expr.size(), expr)
    return expr


class SymbolicDomain(Domain[SymbolicValue]):
    """`Domain[SymbolicValue]` — z3 BitVec arithmetic.

    Every op delegates to a z3 BitVec operator at exactly the width that the
    caller gives (see `_fit`), so a result always has the width that it
    declares.  Arithmetic, bitwise operations, and unsigned or equality
    compares zero-extend a narrow operand.  Signed compares sign-extend it, so
    a negative narrow operand does not become a large positive number.

    Comparison results are *wrapped back into a 1-byte BitVec* via
    `z3.If(bool, BitVecVal(1, 8), BitVecVal(0, 8))`. That keeps the
    return type uniform (always SymbolicValue, never a z3 BoolRef), so
    a caller can plug a compare result straight into `cmp_eq(r,
    const(0))` or `is_true(r)` without a type-switch. The size=1 is the
    canonical IL boolean width.

    Signed vs unsigned: z3py's `<`, `<=`, `>`, `>=` operators on BitVec
    are **signed** by default — there's no module-level `z3.SLT` to
    pair with `z3.ULT`. So signed compares use the Python operators
    (`ae < be`) and unsigned compares use the explicit `z3.ULT/ULE/
    UGT/UGE` family. We comment the choice at each callsite to keep
    the asymmetry obvious to readers.

    Division/remainder: z3 BitVec `/` is **signed truncated toward zero**
    (matches C99 `divs`); we use it for `divs`. z3 BitVec `%` is SMod
    (sign of DIVISOR) — NOT C semantics; we use `z3.SRem` (sign of
    dividend) for `mods` so it matches `ConcreteDomain.mods` and C99.
    `divu`/`modu` use `z3.UDiv`/`URem`. z3 has well-defined semantics
    for divide-by-zero on BitVec, but they may not match C — we propagate
    the expression and let the solver answer rather than short-circuiting
    on a concrete zero.
    """

    def __init__(self) -> None:
        # Monotonic counter so each `undef` call produces a fresh
        # variable name. Per-instance (not class-level) so two domains
        # under the same engine don't collide; tests use fresh
        # instances and so should each path of a forked symbex run.
        self._undef_counter = 0

    # ------------------------------------------------------------------
    # Constants & lifting
    # ------------------------------------------------------------------
    def const(self, value: int, size: int) -> SymbolicValue:
        z3 = _z3()
        return SymbolicValue(expr=z3.BitVecVal(value, size * 8), size=size)

    def const_ptr(self, value: int, size: int) -> SymbolicValue:
        # Same shape as const; symbolic memory models that care about
        # pointer provenance can switch on `.size` and the producing op
        # context if needed. Today: identical.
        z3 = _z3()
        return SymbolicValue(expr=z3.BitVecVal(value, size * 8), size=size)

    def undef(self, size: int) -> SymbolicValue:
        # Each call produces a fresh fully-symbolic BitVec. Naming is
        # `undef_<counter>` so debug output / SMT-LIB dumps stay
        # readable; the counter advance is what guarantees freshness.
        z3 = _z3()
        name = f"undef_{self._undef_counter}"
        self._undef_counter += 1
        return SymbolicValue(expr=z3.BitVec(name, size * 8), size=size)

    # ------------------------------------------------------------------
    # Internal width-coercion helper.
    # ------------------------------------------------------------------
    @staticmethod
    def _fit(value: SymbolicValue, size: int, *, signed: bool = False) -> Any:
        """Return the z3 expression of ``value`` at exactly ``size`` bytes.

        IL mixes operand widths, for example ``0x1000 << 0x10`` with a 2-byte
        constant and a 4-byte result.  Every operation therefore works at the
        width that the caller gives, as `ConcreteDomain` does.  The fit uses the
        width of the z3 expression, not ``value.size``.  A narrow operand is
        zero-extended, or sign-extended when ``signed`` is set.
        """
        expr = value.expr
        bits = max(size, 1) * 8
        width = expr.size()
        if width == bits:
            return expr
        z3 = _z3()
        if width > bits:
            return z3.Extract(bits - 1, 0, expr)
        return (z3.SignExt if signed else z3.ZeroExt)(bits - width, expr)

    def _pair(
        self, a: SymbolicValue, b: SymbolicValue, size: int, *, signed: bool = False
    ) -> tuple[Any, Any]:
        return self._fit(a, size, signed=signed), self._fit(b, size, signed=signed)

    def _shift_pair(self, a: SymbolicValue, b: SymbolicValue, size: int) -> tuple[Any, Any]:
        """Fit a shift.  A count that needs more bits than the value stays too large."""
        bits = max(size, 1) * 8
        count = self._fit(b, size)
        if b.expr.size() > bits:
            z3 = _z3()
            count = z3.If(z3.ULT(b.expr, bits), count, z3.BitVecVal(bits, bits))
        return self._fit(a, size), count

    # ------------------------------------------------------------------
    # Arithmetic / bitwise — direct delegation to z3 BitVec operators.
    # z3 already enforces fixed-width wrap-around; no extra masking.
    # ------------------------------------------------------------------
    def add(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae + be, size=size)

    def sub(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae - be, size=size)

    def and_(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae & be, size=size)

    def or_(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae | be, size=size)

    def xor(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae ^ be, size=size)

    # Shifts. z3 BitVec `<<` is logical-left; `>>` is **arithmetic**
    # (sign-extending). Use `z3.LShR` for the logical (zero-fill)
    # right shift.
    def shl(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._shift_pair(a, b, size)
        return SymbolicValue(expr=ae << be, size=size)

    def lshr(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._shift_pair(a, b, size)
        return SymbolicValue(expr=z3.LShR(ae, be), size=size)

    def ashr(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        # z3 BitVec `>>` is arithmetic — exactly what we want here.
        ae, be = self._shift_pair(a, b, size)
        return SymbolicValue(expr=ae >> be, size=size)

    # Multiplicative.
    def mul(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae * be, size=size)

    def divu(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=z3.UDiv(ae, be), size=size)

    def divs(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        # z3 BitVec `/` is signed truncated — matches divs semantics.
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=ae / be, size=size)

    def modu(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=z3.URem(ae, be), size=size)

    def mods(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        # C99 signed remainder: result takes the sign of the DIVIDEND (SRem).
        # z3 BitVec `%` is SMod (sign of the DIVISOR) — the wrong semantics
        # for C, and would diverge from ConcreteDomain.mods. Use z3.SRem.
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return SymbolicValue(expr=z3.SRem(ae, be), size=size)

    # Unary.
    def neg(self, a: SymbolicValue, size: int) -> SymbolicValue:
        return SymbolicValue(expr=-self._fit(a, size), size=size)

    def not_(self, a: SymbolicValue, size: int) -> SymbolicValue:
        return SymbolicValue(expr=~self._fit(a, size), size=size)

    # Width conversions.
    def sext(self, a: SymbolicValue, from_size: int, to_size: int) -> SymbolicValue:
        return SymbolicValue(resize_expr(a.expr, from_size, to_size, signed=True), to_size)

    def zext(self, a: SymbolicValue, from_size: int, to_size: int) -> SymbolicValue:
        return SymbolicValue(resize_expr(a.expr, from_size, to_size, signed=False), to_size)

    # ------------------------------------------------------------------
    # Memory byte conversions.
    #
    # `bytes_to_value` lifts a concrete byte buffer into a concrete
    # `BitVecVal` — useful when the engine reads pre-seeded memory
    # (e.g. a string literal). `value_to_bytes` is the harder case: a
    # symbolic write through `State.memory` (a `dict[int, int]`) can
    # only succeed when the value is *concretely* known. We detect
    # that via z3.simplify + is_bv_value and raise otherwise so the
    # symbex driver sees a clear signal that it needs a real
    # symbolic memory model. (The taint domain has a similar caveat,
    # documented at `core/domain/taint.py::TaintDomain`.)
    # ------------------------------------------------------------------
    def bytes_to_value(self, data: bytes, size: int) -> SymbolicValue:
        z3 = _z3()
        return SymbolicValue(
            expr=z3.BitVecVal(int.from_bytes(data, "little"), size * 8),
            size=size,
        )

    def value_to_bytes(self, value: SymbolicValue, size: int) -> bytes:
        z3 = _z3()
        simplified = z3.simplify(value.expr)
        if z3.is_bv_value(simplified):
            concrete = simplified.as_long() & ((1 << (size * 8)) - 1)
            return concrete.to_bytes(size, "little")
        raise NotImplementedError(
            f"value_to_bytes for symbolic expression {value.expr!r}; "
            "use PagedSymbolicMemory to store symbolic values"
        )

    # ------------------------------------------------------------------
    # Comparisons.
    #
    # All compare results are wrapped into a 1-byte BitVec via
    # `z3.If(bool, BitVecVal(1, 8), BitVecVal(0, 8))`. The reasons:
    #
    #   * Uniform return type across the domain — every method returns
    #     SymbolicValue, never z3.BoolRef.
    #   * `cmp_eq(result, const(0))` etc. stay valid without a type
    #     switch — useful in IL patterns like `if (a == b) ...` where
    #     the comparison feeds another comparison.
    #   * size=1 (one byte) matches the IL's canonical boolean width
    #     and keeps `is_true(<BitVec>)` semantics meaningful if we
    #     ever extend `is_true` to constant-fold trivially.
    # ------------------------------------------------------------------
    def _wrap_bool(self, cond: Any) -> SymbolicValue:
        z3 = _z3()
        return SymbolicValue(
            expr=z3.If(cond, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)),
            size=1,
        )

    def cmp_eq(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(ae == be)

    def cmp_ne(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(ae != be)

    def cmp_slt(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        # z3 BitVec `<` is signed — exactly what we want. Sign-extend the
        # narrower operand on a width mismatch so a negative narrow value
        # keeps its sign (ZeroExt would flip it to large-positive).
        ae, be = self._pair(a, b, size, signed=True)
        return self._wrap_bool(ae < be)

    def cmp_sle(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size, signed=True)
        return self._wrap_bool(ae <= be)

    def cmp_sgt(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size, signed=True)
        return self._wrap_bool(ae > be)

    def cmp_sge(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        ae, be = self._pair(a, b, size, signed=True)
        return self._wrap_bool(ae >= be)

    def cmp_ult(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(z3.ULT(ae, be))

    def cmp_ule(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(z3.ULE(ae, be))

    def cmp_ugt(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(z3.UGT(ae, be))

    def cmp_uge(self, a: SymbolicValue, b: SymbolicValue, size: int) -> SymbolicValue:
        z3 = _z3()
        ae, be = self._pair(a, b, size)
        return self._wrap_bool(z3.UGE(ae, be))

    # ------------------------------------------------------------------
    # Address concretization.
    #
    # The store/load path needs an `int` to index `State.memory`. A
    # symbolic address is often *concretely known* — e.g. a seeded
    # concrete stack pointer (`rsp`) minus a constant offset folds to a
    # `BitVecVal` under `z3.simplify`. We detect that case and return
    # the numeral; a genuinely-symbolic address (`table[symbolic_idx]`)
    # returns `None` so the visitor degrades gracefully instead of
    # crashing. This is distinct from `value_to_bytes`, which concretizes
    # the stored *value*; here we concretize the *address*.
    # ------------------------------------------------------------------
    def try_concretize(self, value: SymbolicValue) -> Optional[int]:
        z3 = _z3()
        simplified = z3.simplify(value.expr)
        if z3.is_bv_value(simplified):
            return simplified.as_long()
        return None

    # ------------------------------------------------------------------
    # Control-flow predicate.
    #
    # Always `None` — a symbolic expression isn't a concrete bool until
    # a solver decides it. Today's engine, on `None`, takes the True
    # branch and logs a warning; the symbex driver instead forks
    # the state and add the predicate to one path's condition. Either
    # way, the domain's job is purely to signal "undecidable here".
    # ------------------------------------------------------------------
    def is_true(self, v: SymbolicValue) -> Optional[bool]:
        return None

    # ------------------------------------------------------------------
    # Lattice join — path-conditioned ITE merge.
    #
    # When a merge guard is supplied by the caller (the simgr merge
    # driver), `join(a, b, guard=g)` produces `If(g, a.expr, b.expr)`
    # — an exact, sound merge where `g=True` recovers `a`'s value and
    # `g=False` recovers `b`'s value.
    #
    # Without a guard the join falls back to the lossy behaviour:
    # return `a` with a warning. The no-guard path is only reached by
    # callers that don't have access to a path-condition guard (e.g.
    # the engine driving a generic IL walk without the simgr layer).
    # The simgr's `_merge_two` uses `join` with an explicit guard via
    # the direct ITE construction in the merge helper; the `join(a, b,
    # guard=g)` API is available for external callers (tests, HLIL) that
    # want a guarded join without going through `_merge_two`.
    # ------------------------------------------------------------------
    def join(
        self,
        a: SymbolicValue,
        b: SymbolicValue,
        guard: Optional[Any] = None,
    ) -> SymbolicValue:
        """Merge two ``SymbolicValue``s into one.

        Parameters
        ----------
        a, b : SymbolicValue
            The two operands to merge.  ``a`` corresponds to the path
            taken when ``guard=True``; ``b`` when ``guard=False``.
        guard : z3 ``BoolRef`` | None
            A path-discrimination guard (typically the Boolean
            ``merge_guard_N`` created by ``SimulationManager.merge()``).

            * With a guard: returns ``SymbolicValue(If(guard, a.expr, b.expr), …)``.
              This is an **exact** merge: the resulting expression encodes
              both paths without over-approximation.
            * Without a guard: falls back to returning ``a`` with a
              warning — the lossy behaviour for callers that do
              not have a guard available.
        """
        if guard is not None:
            z3 = _z3()
            # Coerce to matching widths before If.
            merged_size = max(a.size, b.size)
            ae, be = self._pair(a, b, merged_size)
            merged_expr = z3.If(guard, ae, be)
            return SymbolicValue(expr=merged_expr, size=merged_size)
        _log_warn(
            "SymbolicDomain.join: no guard supplied — lossy merge; "
            "returning a. Pass guard=<z3.Bool> from the merge driver "
            "for an exact path-conditioned join."
        )
        return a


__all__ = ["SymbolicDomain", "SymbolicValue", "resize_expr"]
