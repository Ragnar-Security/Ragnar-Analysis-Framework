"""Pluggable value-domain Protocol for the analysis engine.

The Engine is an IL-agnostic worklist driver that walks instructions and
calls into a `Domain` to do *all* value-producing work. Swapping the
domain changes what "running" the program means:

* `ConcreteDomain` (in [concrete.py](concrete.py)) — Python ints with
  fixed-width wrap-around, modelling today's straight LLIL interpreter.
* A future `TaintDomain` — `(concrete_value, taint_label)` pairs that
  propagate taint through arithmetic.
* A future `SymbolicDomain` — Z3 BitVec expressions for symbolic
  execution.

This module declares only the *interface* (a `typing.Protocol`), so
domain implementations don't need to subclass anything and the Engine
stays decoupled from any particular value representation. The op-set
covers the operations the existing emulator already needs plus the
control-flow predicate (`is_true`) and lattice `join` that taint and
symbolic domains will rely on.

Import-time policy: this module must remain importable without
`binaryninja`. All BN types are kept behind `TYPE_CHECKING` elsewhere;
here we don't need any.
"""

from __future__ import annotations

from typing import Optional, Protocol, TypeVar, runtime_checkable

V = TypeVar("V")
"""Type variable for a domain's value representation.

For `ConcreteDomain` this is `int`; for a future `TaintDomain` it would
be a `(int, TaintLabel)` pair; for a symbolic domain it would be a Z3
BitVec expression. The Engine treats `V` as opaque — only the Domain
knows how to operate on its own values.
"""


@runtime_checkable
class Domain(Protocol[V]):
    """Neutral op-set the Engine invokes on every instruction.

    Sizes are in **bytes** (matching BN IL `size` fields). Implementations
    are responsible for masking / sign-extending / lifting to whatever
    internal representation they use.
    """

    # ------------------------------------------------------------------
    # Constants & lifting
    # ------------------------------------------------------------------
    def const(self, value: int, size: int) -> V:
        """Lift a concrete integer constant into the domain."""
        ...

    def const_ptr(self, value: int, size: int) -> V:
        """Lift a concrete pointer-typed constant into the domain.

        Distinct from `const` so domains that care about pointer-vs-int
        provenance (e.g. taint, symbolic) can track it; concrete domains
        typically treat the two identically.
        """
        ...

    def undef(self, size: int) -> V:
        """Return an "unknown" value of the given byte-width.

        Used when the engine reads an uninitialized register or
        unmapped memory cell, or when an opcode is unsupported.
        """
        ...

    # ------------------------------------------------------------------
    # Arithmetic / bitwise
    # ------------------------------------------------------------------
    def add(self, a: V, b: V, size: int) -> V: ...
    def sub(self, a: V, b: V, size: int) -> V: ...
    def and_(self, a: V, b: V, size: int) -> V: ...
    def or_(self, a: V, b: V, size: int) -> V: ...
    def xor(self, a: V, b: V, size: int) -> V: ...

    # Shifts.
    def shl(self, a: V, b: V, size: int) -> V:
        """Logical left shift `a` by `b` bits, masked to `size`."""
        ...

    def lshr(self, a: V, b: V, size: int) -> V:
        """Logical right shift (zero-fill)."""
        ...

    def ashr(self, a: V, b: V, size: int) -> V:
        """Arithmetic right shift (sign-extending) at `size`-byte width."""
        ...

    # Multiplicative.
    def mul(self, a: V, b: V, size: int) -> V: ...

    def divu(self, a: V, b: V, size: int) -> V:
        """Unsigned division. `b == 0` yields `undef(size)`."""
        ...

    def divs(self, a: V, b: V, size: int) -> V:
        """Signed truncated division (C99, toward zero). `b==0` -> undef."""
        ...

    def modu(self, a: V, b: V, size: int) -> V:
        """Unsigned remainder. `b == 0` yields `undef(size)`."""
        ...

    def mods(self, a: V, b: V, size: int) -> V:
        """Signed remainder, C99 semantics (sign of dividend). `b==0` -> undef."""
        ...

    # Unary.
    def neg(self, a: V, size: int) -> V:
        """Two's-complement negation: `(-a) & mask(size)`."""
        ...

    def not_(self, a: V, size: int) -> V:
        """Bitwise NOT, masked to `size`."""
        ...

    # Width conversions.
    def sext(self, a: V, from_size: int, to_size: int) -> V:
        """Sign-extend `a` from `from_size` bytes to `to_size` bytes."""
        ...

    def zext(self, a: V, from_size: int, to_size: int) -> V:
        """Zero-extend `a` from `from_size` bytes to `to_size` bytes."""
        ...

    # ------------------------------------------------------------------
    # Memory byte conversions
    # ------------------------------------------------------------------
    def bytes_to_value(self, data: bytes, size: int) -> V:
        """Lift a `size`-byte little-endian buffer into a domain value.

        Called by `State.load` after assembling raw bytes from its
        byte-addressed memory map.
        """
        ...

    def value_to_bytes(self, value: V, size: int) -> bytes:
        """Serialise a domain value down to `size` little-endian bytes.

        Called by `State.store` to split a multi-byte write across its
        byte-addressed memory map.
        """
        ...

    # ------------------------------------------------------------------
    # Comparisons — return a domain "boolean" (Python bool for concrete,
    # symbolic BoolRef for symbolic, etc.). The engine never inspects
    # these directly; it asks `is_true` to collapse them to a decidable
    # tri-state for control flow.
    #
    # `size` is the byte-width of *both* operands (IL guarantees both
    # sides of a compare share a width). Signed compares use it for the
    # sign-extension reinterpretation; unsigned compares use it to mask
    # operands to the canonical unsigned representation.
    # ------------------------------------------------------------------
    def cmp_eq(self, a: V, b: V, size: int) -> V: ...
    def cmp_ne(self, a: V, b: V, size: int) -> V: ...
    def cmp_slt(self, a: V, b: V, size: int) -> V: ...
    def cmp_sle(self, a: V, b: V, size: int) -> V: ...
    def cmp_sgt(self, a: V, b: V, size: int) -> V: ...
    def cmp_sge(self, a: V, b: V, size: int) -> V: ...
    def cmp_ult(self, a: V, b: V, size: int) -> V: ...
    def cmp_ule(self, a: V, b: V, size: int) -> V: ...
    def cmp_ugt(self, a: V, b: V, size: int) -> V: ...
    def cmp_uge(self, a: V, b: V, size: int) -> V: ...

    # ------------------------------------------------------------------
    # Address concretization
    # ------------------------------------------------------------------
    def try_concretize(self, value: V) -> Optional[int]:
        """Collapse a domain value to a concrete `int` address, or `None`.

        Used by the memory store/load path: `State.memory` is a byte
        dict keyed by plain `int`, so an address value `V` has to be
        reduced to an `int` before it can index memory. Each domain
        decides whether its value is concretely known:

        * `ConcreteDomain` — `V` is already an `int`; return it.
        * `SymbolicDomain` — z3-`simplify` the expression; if it folds
          to a concrete `BitVecVal` numeral, return `.as_long()`,
          otherwise `None` (a genuinely symbolic address).
        * `TaintDomain` / `ConcolicDomain` — return the concrete
          component (these always carry one).

        Returning `None` signals a genuinely-symbolic address; the
        store/load visitors degrade gracefully (no-op store, `undef`
        load) rather than crashing. The default returns `None` so any
        domain that doesn't override it fails safe.
        """
        return None

    # ------------------------------------------------------------------
    # Control-flow predicate
    # ------------------------------------------------------------------
    def is_true(self, v: V) -> Optional[bool]:
        """Collapse a domain boolean into a decidable tri-state.

        * `True`  — branch definitely taken.
        * `False` — branch definitely not taken.
        * `None`  — engine cannot decide (e.g. symbolic value that
          depends on input); a symbolic-execution engine would fork
          here, a concrete engine would treat this as an error.
        """
        ...

    # ------------------------------------------------------------------
    # Lattice join — used at control-flow merges.
    # ------------------------------------------------------------------
    def join(self, a: V, b: V) -> V:
        """Merge two domain values at a CFG join.

        Concrete domains usually have no meaningful merge (two diverging
        concrete states are typically explored separately); taint joins
        by union; symbolic joins by `If(path_cond, a, b)`. See concrete
        domain docstring for the choice made there.
        """
        ...


__all__ = ["Domain", "V"]
