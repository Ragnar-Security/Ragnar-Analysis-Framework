"""BN-less unit tests for ``PagedSymbolicMemory`` + concretization strategies.

The whole file is gated on z3 via ``pytest.importorskip("z3")`` — the paged
symbolic backend holds z3 expressions and the strategies all need a solver, so
in a venv without the ``symbex`` extra these tests are skipped (matching the
convention used by ``test_symbex.py`` / ``test_symbolic_domain.py``).

No ``binaryninja`` import anywhere — the backend, ``SymbolicDomain``, and
``State`` all run on a tiny fake BV.

Coverage
--------
Concrete-address path (the #1 win — the thing ``FlatByteMemory`` cannot do):
* Store a ``SymbolicValue`` (z3 BitVec ``x``) at a CONCRETE address; load it
  back → the SAME z3 expression (structurally equal).  ``FlatByteMemory`` raises
  ``NotImplementedError`` here.
* Multi-byte symbolic round-trip (4-byte BitVec), little-endian byte order.
* Partial / overlapping access: load 2 bytes of a 4-byte symbolic store; mixed
  concrete + symbolic bytes in one multi-byte load.
* Concrete value under a symbolic domain stays concrete-readable (dict shim).
* Page boundaries: a multi-byte access spanning two pages round-trips.

copy() / fork independence:
* Cloning preserves backend type and page structure; mutating the clone (and
  the original) does not alias.

Concretization strategies against a hand-built solver:
* ``eval`` picks a satisfying address, no pin constraint.
* ``any`` picks an address AND emits ``addr == chosen``.
* ``min`` / ``max`` find the extreme satisfiable address under a bound.
* ``all`` enumerates up to ``limit`` distinct addresses.
* Symbolic-address store via ``any`` round-trips through the resolved cell and
  returns the pin; symbolic-address load via ``eval`` reads it back.

dict-compat shim (concrete-byte-only):
* ``[]`` / ``get`` / ``in`` / ``pop`` / ``items`` see concrete cells; symbolic
  cells are invisible (KeyError / default / False / no-op).
"""

from __future__ import annotations

from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.core.memory import (  # noqa: E402
    MemoryModel,
    PagedSymbolicMemory,
)
from ragnar_analysis_framework.symbex.memory.concretization import (  # noqa: E402
    AllStrategy,
    AnyStrategy,
    ConstraintContext,
    EvalStrategy,
    MaxStrategy,
    MinStrategy,
    make_strategy,
)
from ragnar_analysis_framework.core.state import State  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeBV:
    class _arch:
        regs: dict = {}

    arch = _arch()


def _expr_eq(a: Any, b: Any) -> bool:
    """Structural z3 equality — proves the SAME expression round-tripped.

    We simplify both sides and check ``a == b`` is a tautology via the solver
    (unsat of ``a != b``).  This is stronger than ``.eq`` (syntactic) — it
    proves semantic equivalence even if concat/extract reshaped the term.
    """
    s = z3.Solver()
    s.add(z3.simplify(a) != z3.simplify(b))
    return s.check() == z3.unsat


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class TestProtocol:
    def test_is_memory_model(self):
        assert isinstance(PagedSymbolicMemory(), MemoryModel)

    def test_empty_on_construction(self):
        assert len(PagedSymbolicMemory()) == 0


# ---------------------------------------------------------------------------
# The key case: symbolic VALUE through a CONCRETE address
# ---------------------------------------------------------------------------


class TestSymbolicValueConcreteAddress:
    def test_single_byte_symbolic_round_trip(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(expr=z3.BitVec("x", 8), size=1)
        mem.store_value(0x1000, x, 1, domain)
        loaded = mem.load_value(0x1000, 1, domain)
        assert isinstance(loaded, SymbolicValue)
        assert _expr_eq(loaded.expr, x.expr)

    def test_four_byte_symbolic_round_trip(self):
        """Store a 4-byte symbolic value, load it back: SAME expression."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        mem.store_value(0x2000, x, 4, domain)
        loaded = mem.load_value(0x2000, 4, domain)
        assert isinstance(loaded, SymbolicValue)
        assert loaded.size == 4
        # The reconstructed value (concat of extracted bytes) must be
        # z3-equivalent to the original 32-bit symbol.
        assert _expr_eq(loaded.expr, x.expr)

    def test_flat_byte_memory_cannot_do_this(self):
        """Contrast: FlatByteMemory raises on the same symbolic store."""
        from ragnar_analysis_framework.core.memory import FlatByteMemory

        mem = FlatByteMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        with pytest.raises(NotImplementedError):
            mem.store_value(0x2000, x, 4, domain)

    def test_partial_load_of_symbolic_store(self):
        """Load the low 2 bytes of a 4-byte symbolic store == Extract(15,0,x)."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        mem.store_value(0x3000, x, 4, domain)
        low = mem.load_value(0x3000, 2, domain)
        assert _expr_eq(low.expr, z3.Extract(15, 0, x.expr))

    def test_overlapping_symbolic_store(self):
        """Overwrite middle 2 bytes; verify per-byte reconstruction."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        y = SymbolicValue(expr=z3.BitVec("y", 16), size=2)
        mem.store_value(0x4000, x, 4, domain)
        mem.store_value(0x4001, y, 2, domain)  # overwrite bytes 1-2
        loaded = mem.load_value(0x4000, 4, domain)
        # Expected: byte0 = x[7:0], bytes1-2 = y[15:0], byte3 = x[31:24].
        expected = z3.Concat(
            z3.Extract(31, 24, x.expr),  # MSB
            z3.Extract(15, 0, y.expr),
            z3.Extract(7, 0, x.expr),  # LSB
        )
        assert _expr_eq(loaded.expr, expected)

    def test_mixed_concrete_and_symbolic_bytes(self):
        """A multi-byte load over one concrete + one symbolic byte concats."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x5000, SymbolicValue(z3.BitVecVal(0xAB, 8), 1), 1, domain)
        mem.store_value(0x5001, SymbolicValue(z3.BitVec("s", 8), 1), 1, domain)
        loaded = mem.load_value(0x5000, 2, domain)
        expected = z3.Concat(z3.BitVec("s", 8), z3.BitVecVal(0xAB, 8))
        assert _expr_eq(loaded.expr, expected)


# ---------------------------------------------------------------------------
# Concrete values under a symbolic domain stay concrete-readable
# ---------------------------------------------------------------------------


class TestConcreteValueUnderSymbolicDomain:
    def test_concrete_symbolic_value_stored_as_bytes(self):
        """A BitVecVal store lands as concrete int cells (dict-shim readable)."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        v = SymbolicValue(expr=z3.BitVecVal(0xDEADBEEF, 32), size=4)
        mem.store_value(0x6000, v, 4, domain)
        # Cells are concrete ints, little-endian.
        assert mem[0x6000] == 0xEF
        assert mem[0x6001] == 0xBE
        assert mem[0x6002] == 0xAD
        assert mem[0x6003] == 0xDE
        # And it loads back as a concrete BitVecVal.
        loaded = mem.load_value(0x6000, 4, domain)
        assert _expr_eq(loaded.expr, z3.BitVecVal(0xDEADBEEF, 32))

    def test_unmapped_load_returns_none(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        assert mem.load_value(0xDEAD, 4, domain) is None

    def test_partial_miss_returns_none(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x7000, SymbolicValue(z3.BitVec("x", 8), 1), 1, domain)
        # second byte unmapped → whole 2-byte load is None
        assert mem.load_value(0x7000, 2, domain) is None


# ---------------------------------------------------------------------------
# Page boundaries
# ---------------------------------------------------------------------------


class TestPageBoundaries:
    def test_access_spanning_two_pages(self):
        """A 4-byte symbolic store straddling a page boundary round-trips."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        # PAGE_SIZE is 0x1000; place the store so it crosses 0x2000.
        addr = 0x2000 - 2
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        mem.store_value(addr, x, 4, domain)
        # The 4 bytes live in two pages (page 1 and page 2).
        assert (addr // mem.PAGE_SIZE) != ((addr + 3) // mem.PAGE_SIZE)
        loaded = mem.load_value(addr, 4, domain)
        assert _expr_eq(loaded.expr, x.expr)

    def test_concrete_bytes_across_pages(self):
        mem = PagedSymbolicMemory()
        addr = 0x1000 - 1
        mem.store_bytes(addr, b"\x01\x02\x03")
        assert mem.load_bytes(addr, 3) == b"\x01\x02\x03"


# ---------------------------------------------------------------------------
# copy() / fork independence
# ---------------------------------------------------------------------------


class TestCopyIndependence:
    def test_copy_preserves_backend_type(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x1000, SymbolicValue(z3.BitVec("x", 8), 1), 1, domain)
        clone = mem.copy()
        assert isinstance(clone, PagedSymbolicMemory)

    def test_copy_round_trips_symbolic_cell(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        x = SymbolicValue(z3.BitVec("x", 32), 4)
        mem.store_value(0x1000, x, 4, domain)
        clone = mem.copy()
        loaded = clone.load_value(0x1000, 4, domain)
        assert _expr_eq(loaded.expr, x.expr)

    def test_clone_mutation_does_not_affect_original(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x1000, SymbolicValue(z3.BitVecVal(0xAA, 8), 1), 1, domain)
        clone = mem.copy()
        # Overwrite + add in the clone.
        clone.store_value(0x1000, SymbolicValue(z3.BitVecVal(0xFF, 8), 1), 1, domain)
        clone.store_value(0x9000, SymbolicValue(z3.BitVecVal(0x11, 8), 1), 1, domain)
        assert mem[0x1000] == 0xAA  # original untouched
        assert 0x9000 not in mem

    def test_original_mutation_does_not_affect_clone(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x1000, SymbolicValue(z3.BitVecVal(0x42, 8), 1), 1, domain)
        clone = mem.copy()
        mem.store_value(0x1000, SymbolicValue(z3.BitVecVal(0x99, 8), 1), 1, domain)
        mem.store_value(0x2000, SymbolicValue(z3.BitVecVal(0x01, 8), 1), 1, domain)
        assert clone[0x1000] == 0x42
        assert 0x2000 not in clone

    def test_new_page_in_clone_not_in_original(self):
        """Writing a brand-new page in the clone must not create it in orig."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        clone = mem.copy()
        clone.store_value(0x50000, SymbolicValue(z3.BitVec("z", 8), 1), 1, domain)
        assert (0x50000 // mem.PAGE_SIZE) not in mem._pages


# ---------------------------------------------------------------------------
# State integration — the value-centric seam end to end
# ---------------------------------------------------------------------------


class TestStateIntegration:
    def _state(self) -> State[SymbolicValue]:
        st: State[SymbolicValue] = State(bv=_FakeBV(), domain=SymbolicDomain())
        st.mem = PagedSymbolicMemory()
        return st

    def test_state_store_load_symbolic_through_concrete_addr(self):
        """State.store(concrete_addr, symbolic); State.load → same expr.

        This is the symbex.py:52-59 limitation lifted: a symbolic value spilled
        to a concrete stack slot keeps its symbolic link.
        """
        st = self._state()
        x = SymbolicValue(z3.BitVec("x", 32), 4)
        st.store(0x7FFF0000, x, 4)
        loaded = st.load(0x7FFF0000, 4)
        assert _expr_eq(loaded.expr, x.expr)

    def test_unmapped_load_returns_undef(self):
        st = self._state()
        loaded = st.load(0xDEAD0000, 4)
        # SymbolicDomain.undef returns a fresh BitVec; just assert it's a value.
        assert isinstance(loaded, SymbolicValue)
        assert loaded.size == 4

    def test_fork_via_mem_copy_independent(self):
        st = self._state()
        x = SymbolicValue(z3.BitVec("x", 32), 4)
        st.store(0x1000, x, 4)
        # Simulate _clone_state's mem.copy() path.
        clone = State(bv=st.bv, domain=st.domain)
        clone.mem = st.mem.copy()
        assert _expr_eq(clone.load(0x1000, 4).expr, x.expr)
        # Mutate the clone; original unchanged.
        clone.store(0x1000, SymbolicValue(z3.BitVecVal(0, 32), 4), 4)
        assert _expr_eq(st.load(0x1000, 4).expr, x.expr)


# ---------------------------------------------------------------------------
# Concretization strategies against a hand-built solver
# ---------------------------------------------------------------------------


class TestConcretizationStrategies:
    def test_eval_picks_satisfying_address_no_pin(self):
        a = z3.BitVec("a", 64)
        ctx = ConstraintContext(constraints=[a == 0x4000])
        res = EvalStrategy().resolve(a, 4, ctx)
        assert res.addresses == [0x4000]
        assert res.constraints == []

    def test_eval_unsat_returns_empty(self):
        a = z3.BitVec("a", 64)
        ctx = ConstraintContext(constraints=[a == 1, a == 2])  # contradictory
        res = EvalStrategy().resolve(a, 4, ctx)
        assert res.addresses == []

    def test_any_pins_the_address(self):
        a = z3.BitVec("a", 64)
        ctx = ConstraintContext(constraints=[z3.ULT(a, 0x10)])
        res = AnyStrategy().resolve(a, 4, ctx)
        assert len(res.addresses) == 1
        chosen = res.addresses[0]
        assert chosen < 0x10
        # The emitted pin must be a == chosen.
        assert len(res.constraints) == 1
        s = z3.Solver()
        s.add(res.constraints[0])
        s.add(a != chosen)
        assert s.check() == z3.unsat  # pin forces a == chosen

    def test_min_finds_smallest(self):
        a = z3.BitVec("a", 64)
        ctx = ConstraintContext(
            constraints=[z3.UGE(a, 0x1000), z3.ULE(a, 0x2000)]
        )
        res = MinStrategy().resolve(a, 4, ctx)
        assert res.addresses == [0x1000]

    def test_max_finds_largest(self):
        a = z3.BitVec("a", 64)
        ctx = ConstraintContext(
            constraints=[z3.UGE(a, 0x1000), z3.ULE(a, 0x2000)]
        )
        res = MaxStrategy().resolve(a, 4, ctx)
        assert res.addresses == [0x2000]

    def test_all_enumerates_up_to_limit(self):
        a = z3.BitVec("a", 64)
        # Constrain a to exactly {0x10, 0x11, 0x12}.
        ctx = ConstraintContext(
            constraints=[z3.Or(a == 0x10, a == 0x11, a == 0x12)]
        )
        res = AllStrategy(limit=8).resolve(a, 4, ctx)
        assert set(res.addresses) == {0x10, 0x11, 0x12}

    def test_all_respects_limit(self):
        a = z3.BitVec("a", 8)
        ctx = ConstraintContext(constraints=[])  # a can be anything 0..255
        res = AllStrategy(limit=4).resolve(a, 1, ctx)
        assert len(res.addresses) == 4

    def test_make_strategy_known_names(self):
        assert isinstance(make_strategy("eval"), EvalStrategy)
        assert isinstance(make_strategy("any"), AnyStrategy)
        assert isinstance(make_strategy("min"), MinStrategy)
        assert isinstance(make_strategy("max"), MaxStrategy)
        assert isinstance(make_strategy("all", limit=10), AllStrategy)

    def test_make_strategy_unknown_raises(self):
        with pytest.raises(ValueError):
            make_strategy("nonsense")


# ---------------------------------------------------------------------------
# Symbolic-ADDRESS load/store through the strategy layer
# ---------------------------------------------------------------------------


class TestSymbolicAddressAccess:
    def test_store_at_symbolic_addr_any_then_load_eval(self):
        """Store via `any` at a symbolic address, read it back via `eval`."""
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        a = z3.BitVec("a", 64)
        # Path constraint pins the symbolic address into a small range.
        mem.set_constraints([z3.UGE(a, 0x8000), z3.ULE(a, 0x8000)])  # a == 0x8000
        val = SymbolicValue(z3.BitVec("v", 32), 4)
        pins = mem.store_value_at_expr(a, val, 4, domain)
        # `any` resolved a == 0x8000 and pinned it.
        assert len(pins) == 1
        # The value landed at the resolved concrete address.
        loaded = mem.load_value(0x8000, 4, domain)
        assert _expr_eq(loaded.expr, val.expr)

    def test_load_at_symbolic_addr_eval(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        # Seed a concrete cell, then read it via a symbolic addr pinned to it.
        mem.store_value(0x9000, SymbolicValue(z3.BitVecVal(0x55, 8), 1), 1, domain)
        a = z3.BitVec("a", 64)
        mem.set_constraints([a == 0x9000])
        loaded, extra = mem.load_value_at_expr(a, 1, domain)
        assert extra == []  # eval emits no pin
        assert _expr_eq(loaded.expr, z3.BitVecVal(0x55, 8))

    def test_store_at_unsat_symbolic_addr_is_noop(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        a = z3.BitVec("a", 64)
        mem.set_constraints([a == 1, a == 2])  # unsat
        pins = mem.store_value_at_expr(a, SymbolicValue(z3.BitVec("v", 8), 1), 1, domain)
        assert pins == []
        assert len(mem) == 0  # nothing stored

    def test_set_constraints_not_carried_by_copy(self):
        """A fork must not inherit stale path constraints from the parent."""
        mem = PagedSymbolicMemory()
        a = z3.BitVec("a", 64)
        mem.set_constraints([a == 0x1234])
        clone = mem.copy()
        assert clone._ctx.constraints == []


# ---------------------------------------------------------------------------
# dict-compat shim (concrete-byte-only)
# ---------------------------------------------------------------------------


class TestDictShim:
    def test_concrete_byte_visible(self):
        mem = PagedSymbolicMemory()
        mem[0x1000] = 0xAB
        assert mem[0x1000] == 0xAB
        assert 0x1000 in mem
        assert mem.get(0x1000) == 0xAB

    def test_symbolic_cell_invisible_to_shim(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x2000, SymbolicValue(z3.BitVec("s", 8), 1), 1, domain)
        with pytest.raises(KeyError):
            _ = mem[0x2000]
        assert 0x2000 not in mem
        assert mem.get(0x2000) is None
        assert mem.get(0x2000, 99) == 99

    def test_pop_concrete(self):
        mem = PagedSymbolicMemory()
        mem[0x3000] = 0x7F
        assert mem.pop(0x3000) == 0x7F
        assert 0x3000 not in mem

    def test_pop_symbolic_is_noop(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem.store_value(0x4000, SymbolicValue(z3.BitVec("s", 8), 1), 1, domain)
        # pop with default → returns default, leaves the symbolic cell in place.
        assert mem.pop(0x4000, None) is None
        # Cell still there (loadable as a symbolic value).
        loaded = mem.load_value(0x4000, 1, domain)
        assert isinstance(loaded, SymbolicValue)

    def test_items_only_concrete(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem[0x5000] = 0x01
        mem.store_value(0x5001, SymbolicValue(z3.BitVec("s", 8), 1), 1, domain)
        assert dict(mem.items()) == {0x5000: 0x01}

    def test_len_counts_only_concrete(self):
        mem = PagedSymbolicMemory()
        domain = SymbolicDomain()
        mem[0x6000] = 0x01
        mem[0x6001] = 0x02
        mem.store_value(0x6002, SymbolicValue(z3.BitVec("s", 8), 1), 1, domain)
        assert len(mem) == 2

    def test_eq_empty_dict(self):
        mem = PagedSymbolicMemory()
        assert mem == {}

    def test_eq_concrete_dict(self):
        mem = PagedSymbolicMemory()
        mem[0x10] = 0x01
        mem[0x11] = 0x02
        assert mem == {0x10: 0x01, 0x11: 0x02}


# ---------------------------------------------------------------------------
# Regression: State._is_byte_mapped must return True for symbolic cells
# so _page_in_image_bytes does NOT overwrite them with image bytes.
# ---------------------------------------------------------------------------
class TestIsByteMappped:
    """_is_byte_mapped sees symbolic cells (PagedSymbolicMemory) correctly."""

    def test_concrete_byte_is_mapped(self):
        """A concrete int cell is mapped."""
        from types import SimpleNamespace
        from ragnar_analysis_framework.core.state import State
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        mem = PagedSymbolicMemory()
        bv = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))
        state: State = State(bv=bv, domain=SymbolicDomain(), mem=mem)
        state.mem[0x1000] = 0xAA
        assert state._is_byte_mapped(0x1000) is True

    def test_unmapped_byte_is_not_mapped(self):
        """An address with no cell at all is not mapped."""
        from types import SimpleNamespace
        from ragnar_analysis_framework.core.state import State
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        mem = PagedSymbolicMemory()
        bv = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))
        state: State = State(bv=bv, domain=SymbolicDomain(), mem=mem)
        assert state._is_byte_mapped(0x2000) is False

    def test_symbolic_byte_is_mapped(self):
        """A symbolic cell must be considered mapped (not overwritten by image fill).

        This is the core bug: ``__contains__`` on PagedSymbolicMemory returns
        False for symbolic cells; ``_is_byte_mapped`` must use _get_cell to
        see through that and return True.
        """
        from types import SimpleNamespace
        from ragnar_analysis_framework.core.state import State
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        mem = PagedSymbolicMemory()
        bv = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))
        state: State = State(bv=bv, domain=SymbolicDomain(), mem=mem)
        # Write a symbolic byte directly via the raw cell API.
        sym_byte = z3.BitVec("s", 8)
        mem._set_cell(0x3000, sym_byte)
        # __contains__ hides it (by the dict-compat shim contract).
        assert (0x3000 in mem) is False
        # _is_byte_mapped must still return True so we don't image-over it.
        assert state._is_byte_mapped(0x3000) is True
