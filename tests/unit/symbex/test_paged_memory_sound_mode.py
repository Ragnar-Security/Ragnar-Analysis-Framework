"""sound_mode flips the read strategy from eval (unsound) to any (pinned)."""
from __future__ import annotations

import pytest

from ragnar_analysis_framework.symbex.memory.concretization import (
    AnyStrategy,
    EvalStrategy,
)
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory


def test_default_read_strategy_is_eval():
    mem = PagedSymbolicMemory()
    assert isinstance(mem.read_strategy, EvalStrategy)
    assert mem.sound_mode is False


def test_sound_mode_read_strategy_is_any():
    mem = PagedSymbolicMemory(sound_mode=True)
    assert isinstance(mem.read_strategy, AnyStrategy)
    assert mem.sound_mode is True
    # Writes stay any in both modes.
    assert isinstance(mem.write_strategy, AnyStrategy)


def test_copy_preserves_sound_mode():
    mem = PagedSymbolicMemory(sound_mode=True)
    clone = mem.copy()
    assert clone.sound_mode is True
    assert isinstance(clone.read_strategy, AnyStrategy)


# -----------------------------------------------------------------------
# Cell-coherence property (z3-gated): the whole POINT of sound_mode.
# Two reads of the same symbolic address in sound_mode must resolve to
# the SAME concrete address (the AnyStrategy pin ensures this).  In
# eval mode they MAY resolve to different addresses (no pin).
# -----------------------------------------------------------------------
z3 = pytest.importorskip("z3")


def test_sound_mode_cell_coherence():
    """Two reads of the same symbolic address resolve to the same cell.

    AnyStrategy emits an ``addr_expr == chosen`` pin constraint on the
    first read.  When that constraint is injected into the context for the
    second read, AnyStrategy chooses the same cell.  This is the soundness
    guarantee that EvalStrategy (the default) does NOT provide.
    """
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

    domain = SymbolicDomain()

    # Pre-populate two concrete bytes at distinct addresses.
    mem = PagedSymbolicMemory(sound_mode=True)
    mem[0x100] = 0xAA
    mem[0x200] = 0xBB

    # A symbolic address that could resolve to either 0x100 or 0x200.
    addr_expr = z3.BitVec("addr", 64)
    ctx_constraints: list = [
        z3.Or(addr_expr == z3.BitVecVal(0x100, 64), addr_expr == z3.BitVecVal(0x200, 64))
    ]

    # First read: AnyStrategy picks one address and emits a pin.
    mem.set_constraints(ctx_constraints)
    val1, pin1 = mem.load_value_at_expr(addr_expr, 1, domain)
    assert val1 is not None, "first read must succeed"

    # Second read: inject the pin from the first read so the strategy sees it.
    mem.set_constraints(ctx_constraints + list(pin1))
    val2, pin2 = mem.load_value_at_expr(addr_expr, 1, domain)
    assert val2 is not None, "second read must succeed"

    # The two reads must return the same concrete byte.
    # (Both are concrete ints here because the cells are concrete bytes.)
    assert val1 == val2, (
        f"sound_mode cell-coherence violated: first read={val1!r}, second={val2!r}; "
        "pin constraint from first read was not respected"
    )
