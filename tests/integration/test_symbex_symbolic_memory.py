"""BN integration test — symbolic value survives a concrete stack-slot spill.

The key property:
with ``PagedSymbolicMemory`` active, a symbolic value spilled to a **concrete**
stack slot keeps its z3 link across the store/load round-trip.  Without that memory the
symbex driver no-op'd the symbolic store (``FlatByteMemory`` /
``SymbolicDomain.value_to_bytes`` raised ``NotImplementedError``), so the
reloaded value was a fresh ``undef`` with no relation to the spilled input — the
limitation documented at ``analyses/symbex.py``.

Why ``_main`` of the ``branchy`` fixture
----------------------------------------
Its aarch64 LLIL has a clean spill/reload pair through a concrete stack slot::

    1  LLIL_STORE [sp + 0x10 {__saved_x22}].q = x22   # spill x22 to stack
    ...
    24 LLIL_SET_REG x22 = [sp + 0x10 {__saved_x22}].q  # reload x22 from stack

We seed ``sp`` with a CONCRETE value (so ``[sp + 0x10]`` folds to a constant
address via the ``try_concretize`` fast path) and seed ``x22`` with a NAMED
symbolic BitVec.  After symbex, the reloaded ``x22`` on every completed path
must be z3-equivalent to the seeded symbol — proving the link survived the spill.

Gated on both ``binaryninja`` and ``z3`` because unit tests must run without them.
"""

from __future__ import annotations

import pytest

pytest.importorskip("binaryninja")
z3 = pytest.importorskip("z3")

import os  # noqa: E402

import binaryninja as bn  # noqa: E402

from ragnar_analysis_framework.symbex.driver import symbex_function  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import (  # noqa: E402
    PagedSymbolicMemory,
)
from ragnar_analysis_framework.core.state import State  # noqa: E402


_BRANCHY = os.path.join(
    os.path.dirname(__file__), os.pardir, "fixtures", "branchy"
)


@pytest.fixture(scope="module")
def branchy_bv():
    bv = bn.load(_BRANCHY)
    try:
        yield bv
    finally:
        bv.file.close()


def _main_function(bv):
    matches = [fn for fn in bv.functions if fn.name == "_main"]
    if not matches:
        pytest.skip(f"no _main in branchy; got {[f.name for f in bv.functions]}")
    return matches[0]


def _expr_equiv(a, b) -> bool:
    """True iff z3 proves ``a`` and ``b`` are the same value."""
    s = z3.Solver()
    s.add(z3.simplify(a) != z3.simplify(b))
    return s.check() == z3.unsat


def test_symbolic_value_survives_concrete_stack_slot(branchy_bv):
    """A symbolic x22 spilled to [sp+0x10] reloads as the SAME expression."""
    f = _main_function(branchy_bv)
    domain = SymbolicDomain()
    state: State[SymbolicValue] = State(bv=branchy_bv, domain=domain)
    # Concrete stack pointer → [sp + 0x10] folds to a concrete address.
    state.set_reg("sp", SymbolicValue(z3.BitVecVal(0x7FFF_0000, 64), 8))
    # Named symbolic value that gets spilled to the stack and reloaded.
    secret = z3.BitVec("secret", 64)
    state.set_reg("x22", SymbolicValue(secret, 8))

    report = symbex_function(
        branchy_bv,
        f,
        il_level=ILLevel.LLIL,
        seed_state=state,
        max_depth=16,
        fork_budget=64,
    )

    assert report.completed_paths, "expected at least one completed path"
    # The driver upgraded the backend to PagedSymbolicMemory.
    assert isinstance(report.completed_paths[0].final_state.mem, PagedSymbolicMemory)

    # On EVERY completed path, the reloaded x22 must be the seeded symbol —
    # the spill/reload through the concrete stack slot preserved the link.
    for i, cp in enumerate(report.completed_paths):
        x22_final = cp.final_state.get_reg("x22")
        assert isinstance(x22_final, SymbolicValue)
        assert _expr_equiv(x22_final.expr, secret), (
            f"path {i}: reloaded x22 lost its symbolic link to 'secret' — "
            f"got {x22_final.expr!r}"
        )


def test_stack_slot_holds_symbolic_bytes_not_concrete(branchy_bv):
    """The spilled value lands as SYMBOLIC cells, not concrete bytes.

    Reads the concrete stack-slot address out of the final memory and confirms
    the dict-compat shim does NOT see concrete bytes there (the cells are
    symbolic z3 slices), which is the whole point: a symbolic value was held in
    memory rather than being dropped to a concrete approximation.
    """
    f = _main_function(branchy_bv)
    domain = SymbolicDomain()
    state: State[SymbolicValue] = State(bv=branchy_bv, domain=domain)
    sp = 0x7FFF_0000
    state.set_reg("sp", SymbolicValue(z3.BitVecVal(sp, 64), 8))
    state.set_reg("x22", SymbolicValue(z3.BitVec("secret", 64), 8))

    report = symbex_function(
        branchy_bv,
        f,
        il_level=ILLevel.LLIL,
        seed_state=state,
        max_depth=16,
        fork_budget=64,
    )
    assert report.completed_paths
    mem = report.completed_paths[0].final_state.mem
    # LLIL index 0 does `sp = sp - 0x40`, so the spill at index 1
    # (`[sp + 0x10] = x22`) lands at (seed_sp - 0x40) + 0x10, not seed_sp + 0x10.
    slot = (sp - 0x40) + 0x10
    # The dict shim must NOT see a concrete byte at the symbolic slot.
    assert slot not in mem, "stack slot should hold a symbolic cell, not a byte"
    # But load_value reconstructs a symbolic value there.
    loaded = mem.load_value(slot, 8, domain)
    assert isinstance(loaded, SymbolicValue)
    assert _expr_equiv(loaded.expr, z3.BitVec("secret", 64))
