"""Register-width propagation — centralised across all register writes.

Writing a physical register must mirror the value across its overlapping
sub-registers (writing ``rax`` updates ``eax``/``ax``/``al``; on x86-64 /
aarch64 writing a 32-bit sub-register zero-extends the full-width register).
The overlap layout is derived from BN's own ``RegisterInfo.full_width_reg`` /
``offset`` / ``size`` metadata at runtime — no hardcoded per-arch tables — so
this works on any architecture BN supports.

These helpers used to live in ``il_adapter/llil.py`` and were bolted onto
individual write sites (the LLIL ``SET_REG`` visitor, the return-value write in
``procedures.py``, ...).  They were moved here so ``core/state.py`` can call
them from ``State.set_reg`` — making EVERY register write (visitor,
return-value, calling-convention argument setup) propagate uniformly through a
single seam.  ``llil.py`` re-exports ``_propagate_register_write`` for any code
that still imports it from there.

CRITICAL — no recursion: propagation writes sub-registers via DIRECT
``state.regs[name] = …`` dict assignments, NEVER via ``state.set_reg``.  That is
what lets ``State.set_reg`` call ``_propagate_register_write`` unconditionally
without re-entering itself.

Domain safety:

* The concrete-``int`` path does Python bitwise math (byte-identical to the
  original routine).
* A ``SymbolicValue`` value is propagated through the z3-expression path
  (``_propagate_register_write_symbolic``) so a 32-bit sub-register write
  (``edi = …``) reaches the 64-bit full reg (``rdi``).
* Any *other* value (tainted, concolic) is propagated with the operations of
  its own domain, so labels and shadows reach the overlapping registers too.

Import-time policy: this module must remain importable without ``binaryninja``.
All BN types are behind ``TYPE_CHECKING``; ``SymbolicValue`` is imported lazily
so the z3 extra is only pulled in on a genuine symbolic run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _as_int,
    _mask,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Register width propagation (concrete-int path)
# ----------------------------------------------------------------------
def _propagate_register_write(
    state: "State[Any]", reg_name: str, value: Any, size: int
) -> None:
    """Mirror a write to `reg_name` across overlapping sub-registers.

    Derives the overlap layout from BN's `RegisterInfo.full_width_reg`/
    `offset`/`size` metadata at runtime rather than hardcoded per-arch
    tables, so this works on any architecture BN supports.

    Conventions:

    * Writing the full-width register updates every sub-register at
      that sub-register's `offset` byte / `size` byte slice of `value`.
    * Writing a sub-register recomputes the full-width by masking out
      the affected bit range and OR-ing in the new value (and updates
      every *other* sub-register from the new full-width value).
    * Special case: writing a 32-bit sub-register on a 64-bit
      full-width register zero-extends — the upper 32 bits of the
      full-width are cleared (x86-64 / aarch64 quirk). BN states this
      in `RegisterInfo.extend`; see `_zero_extends`.

    If `state.bv.arch.regs` is missing or doesn't know `reg_name`,
    propagation is a no-op (the fallback is
    "do nothing on unknown arch").  This early-return on an
    unknown name is also what makes the helper safe to call
    unconditionally from ``State.set_reg`` for MLIL/HLIL named
    variables (``var_14``, ``rax_1``, ...), which are never in
    ``arch.regs`` — they get a plain write with no propagation.

    Domain safety: the concrete-`int` path does Python bitwise math
    (byte-identical to the original routine). A ``SymbolicValue`` value is
    propagated through the z3-expression path
    (``_propagate_register_write_symbolic``) so a 32-bit sub-register write
    (``edi = …``) reaches the 64-bit full reg (``rdi``) — required for
    real-binary symbex, where ABI args pass via sub-registers and
    ``SimProcedure.arg(i)`` reads the full reg. Any *other* value goes through
    ``_propagate_with_domain``.
    """
    if not isinstance(value, int):
        symbolic = _maybe_symbolic_value(value)
        if symbolic is not None:
            _propagate_register_write_symbolic(state, reg_name, symbolic, size)
            return
        _propagate_with_domain(state, reg_name, value, size)
        return
    layout = _register_layout(state, reg_name)
    if layout is None:
        return
    full_width, full_size, offset_bits, zero_extends, overlapping = layout

    # The value the caller just stored, masked to the write width.
    write_value = _as_int(value) & _mask(size)

    if reg_name == full_width or (zero_extends and size < full_size):
        # A full-width write, or one that clears the bits above it.
        new_full = write_value
    else:
        # Sub-register write: rebuild full-width by clearing the
        # affected slice and OR-ing in the new value.
        slot_mask = _mask(size) << offset_bits
        current_full = _as_int(_full_value(state, full_width, full_size, overlapping, reg_name))
        new_full = (current_full & ~slot_mask) | (write_value << offset_bits)

    # Write the (possibly updated) full-width register without
    # recursing back through this propagation routine.
    state.regs[full_width] = new_full & _mask(full_size)

    # Now refresh every sub-register from the new full-width value.
    for other_name, other_offset_bits, other_size in overlapping:
        state.regs[other_name] = (new_full >> other_offset_bits) & _mask(other_size)


# full-width register, its size, bit offset of the written register, whether a
# write clears the bits above it, and `(name, bit offset, size)` of every other
# register that overlaps it.
_Layout = tuple[str, int, int, bool, tuple[tuple[str, int, int], ...]]


def _register_layout(state: "State[Any]", reg_name: str) -> Optional[_Layout]:
    """Describe the registers that overlap ``reg_name``, or ``None`` if unknown.

    Searching all registers on every write is slow, because some architectures
    have more than a thousand, so the result is kept on the architecture object.
    """
    arch = getattr(state.bv, "arch", None)
    regs = getattr(arch, "regs", None)
    if arch is None or regs is None:
        return None
    layouts = getattr(arch, "_register_layouts", None)
    if layouts is None:
        layouts = {}
        arch._register_layouts = layouts
    try:
        return layouts[reg_name]
    except KeyError:
        layout = layouts[reg_name] = _find_layout(regs, reg_name)
        return layout


def _find_layout(regs: Any, reg_name: str) -> Optional[_Layout]:
    try:
        info = regs[reg_name]
        full_width = info.full_width_reg
        full_size = int(regs[full_width].size)
    except (AttributeError, KeyError, TypeError):
        return None
    if full_size <= 0:
        return None
    overlapping = tuple(
        (name, int(getattr(other, "offset", 0) or 0) * 8, int(other.size))
        for name, other in regs.items()
        if name not in (reg_name, full_width)
        and getattr(other, "full_width_reg", None) == full_width
        and int(getattr(other, "size", 0) or 0) > 0
    )
    offset_bits = int(getattr(info, "offset", 0) or 0) * 8
    return full_width, full_size, offset_bits, _zero_extends(info, full_size), overlapping


def _zero_extends(info: Any, full_size: int) -> bool:
    """True if a write to this sub-register clears the bits above it.

    BN says so in ``RegisterInfo.extend``.  Without that field, assume the rule
    that x86-64 and aarch64 share: only 32-bit writes to a 64-bit register do.
    """
    if int(getattr(info, "offset", 0) or 0) != 0:
        return False
    extend = getattr(info, "extend", None)
    if extend is not None:
        return getattr(extend, "name", None) == "ZeroExtendToFullWidth"
    return int(info.size) == 4 and full_size == 8


def _full_value(
    state: "State[Any]", full_name: str, full_size: int,
    overlapping: tuple[tuple[str, int, int], ...], written: Optional[str] = None,
) -> Any:
    """Value of a full-width register, built from its known parts if it is unset.

    Bits that no part covers are unknown.  ``written`` is a register that is
    being written, so its value is not an old one.
    """
    value = state.regs.get(full_name)
    if value is not None:
        return value
    domain = state.domain
    value = domain.undef(full_size)
    parts = [part for part in overlapping if part[0] in state.regs and part[0] != written]
    # Insert small parts last: they are at least as precise as the ones around them.
    for name, shift, size in sorted(parts, key=lambda part: -part[2]):
        hole = _mask(full_size) ^ (_mask(size) << shift)
        part_value = domain.zext(state.regs[name], size, full_size)
        value = domain.or_(
            domain.and_(value, domain.const(hole, full_size), full_size),
            domain.shl(part_value, domain.const(shift, full_size), full_size),
            full_size,
        )
    return value


def read_missing_register(state: "State[Any]", name: str) -> Any:
    """Value of a register that is not set, or ``None`` if its layout is unknown.

    The value comes from the registers that overlap it.  It is kept together
    with the full-width register, so later reads agree.
    """
    layout = _register_layout(state, name)
    if layout is None:
        return None
    full_name, full_size, shift, _, overlapping = layout
    domain, regs = state.domain, state.regs
    full = _full_value(state, full_name, full_size, overlapping)
    concrete = isinstance(full, int)
    if not concrete:
        regs[full_name] = full
    if name == full_name:
        return full
    size = int(state.bv.arch.regs[name].size)
    part = domain.lshr(full, domain.const(shift, full_size), full_size)
    value = domain.zext(part, full_size, size)
    if not concrete:
        regs[name] = value
    return value


# ----------------------------------------------------------------------
# Register-width propagation for the other domains
# ----------------------------------------------------------------------
def _propagate_with_domain(
    state: "State[Any]", reg_name: str, value: Any, size: int
) -> None:
    """Mirror a write across overlapping registers with the domain's operations."""
    layout = _register_layout(state, reg_name)
    if layout is None:
        return
    full_name, full_size, shift, zero_extends, overlapping = layout
    if not overlapping and reg_name == full_name:
        return
    domain = state.domain
    old = full = domain.zext(value, size, full_size)
    if reg_name != full_name and not zero_extends:
        hole = _mask(full_size) ^ (_mask(size) << shift)
        old = _full_value(state, full_name, full_size, overlapping, reg_name)
        full = domain.or_(
            domain.and_(old, domain.const(hole, full_size), full_size),
            domain.shl(full, domain.const(shift, full_size), full_size),
            full_size,
        )
    state.regs[full_name] = full
    for name, other_shift, other_size in overlapping:
        # A part that the write does not touch keeps its own labels: writing
        # `ah` does not taint `al`.
        apart = other_shift >= shift + size * 8 or other_shift + other_size * 8 <= shift
        source = old if apart else full
        part = domain.lshr(source, domain.const(other_shift, full_size), full_size)
        state.regs[name] = domain.zext(part, full_size, other_size)


# ----------------------------------------------------------------------
# Symbolic register-width propagation (z3 path)
# ----------------------------------------------------------------------
def _maybe_symbolic_value(value: Any) -> Optional[Any]:
    """Return ``value`` if it is a ``SymbolicValue``, else ``None``.

    Imported lazily so this module stays importable without the ``symbex``
    extra: a state under ``ConcreteDomain`` / ``TaintDomain`` never reaches
    this (its values are ``int`` / ``TaintedValue``), so the z3 import only
    fires on a genuine symbolic run.
    """
    try:
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
    except ImportError:  # pragma: no cover - symbex extra absent
        return None
    return value if isinstance(value, SymbolicValue) else None


def _propagate_register_write_symbolic(
    state: "State[Any]", reg_name: str, value: Any, size: int
) -> None:
    """Mirror a symbolic write to ``reg_name`` across overlapping sub-registers.

    The z3 analogue of the concrete-int path above: the full-width register
    becomes a single z3 ``BitVecRef``, and every other sub-register is
    refreshed as an ``Extract`` slice of it.  This is what lets a 32-bit
    sub-register write (``edi = BVS``) reach the 64-bit full register
    (``rdi``) so a downstream ``SimProcedure.arg(0)`` (which reads the full
    reg) sees the symbolic value instead of ``undef``.

    Layout is derived from BN's ``RegisterInfo`` metadata exactly like the
    concrete path; the same x86-64 / aarch64 zero-extend quirk (writing a
    32-bit sub-register at offset 0 zeroes the upper bits of the 64-bit
    full-width) is honoured.  Results are ``z3.simplify``-d to keep the
    expression graph small.  A no-op (silent return) on an unknown arch /
    register mirrors the concrete path's fallback.
    """
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue, _z3

    layout = _register_layout(state, reg_name)
    if layout is None:
        return
    full_width, full_size, offset_bits, zero_extends, overlapping = layout

    z3 = _z3()
    full_bits = full_size * 8
    size_bits = size * 8

    # Normalise the written expression to exactly the write width.
    vexpr = value.expr
    if vexpr.size() > size_bits:
        vexpr = z3.Extract(size_bits - 1, 0, vexpr)
    elif vexpr.size() < size_bits:
        vexpr = z3.ZeroExt(size_bits - vexpr.size(), vexpr)

    # Defensive clamp: if vexpr is already wider than the full register
    # (over-wide value vs. the arch's full-width reg), truncate it before any
    # ZeroExt/Concat — a negative ZeroExt amount would raise Z3Exception.
    # Also update size_bits so the full-width branch uses the right width.
    if vexpr.size() > full_bits:
        vexpr = z3.Extract(full_bits - 1, 0, vexpr)
        size_bits = full_bits  # re-sync after truncation

    if reg_name == full_width:
        new_full = (
            vexpr if size_bits == full_bits
            else z3.ZeroExt(full_bits - size_bits, vexpr)
        )
    else:
        if zero_extends:
            # 32→64 zero-extend quirk: clear the upper bits.
            new_full = z3.ZeroExt(full_bits - size_bits, vexpr)
        else:
            # Clear the affected slot in the current full-width value and
            # OR in the new bits.  The current full-width may be symbolic
            # (another BVS) or concrete (a plain int) — coerce either to a
            # full-width z3 expression first.
            cur = _full_value(state, full_width, full_size, overlapping, reg_name)
            if isinstance(cur, SymbolicValue):
                cur_e = cur.expr
                if cur_e.size() < full_bits:
                    cur_e = z3.ZeroExt(full_bits - cur_e.size(), cur_e)
                elif cur_e.size() > full_bits:
                    cur_e = z3.Extract(full_bits - 1, 0, cur_e)
            else:
                cur_e = z3.BitVecVal(_as_int(cur) & _mask(full_size), full_bits)
            slot_mask = z3.BitVecVal(
                (((1 << size_bits) - 1) << offset_bits) & _mask(full_size),
                full_bits,
            )
            val_ext = z3.ZeroExt(full_bits - size_bits, vexpr)
            if offset_bits:
                val_ext = val_ext << offset_bits
            new_full = (cur_e & ~slot_mask) | val_ext

    new_full = z3.simplify(new_full)
    state.regs[full_width] = SymbolicValue(expr=new_full, size=full_size)

    # Refresh every other sub-register as an Extract slice of the new full.
    for other_name, other_offset_bits, other_size in overlapping:
        sub = z3.simplify(
            z3.Extract(
                other_offset_bits + other_size * 8 - 1, other_offset_bits, new_full
            )
        )
        state.regs[other_name] = SymbolicValue(expr=sub, size=other_size)


__all__ = [
    "_propagate_register_write",
    "_propagate_register_write_symbolic",
    "_maybe_symbolic_value",
]
