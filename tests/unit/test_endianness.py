"""Unit tests for endianness-aware byte<->value paths.

These exercise one seam: endianness is resolved once in ``State.load`` /
``State.store`` via ``arch.endianness_of`` and threaded into the memory model,
which owns the byte<->address mapping.  The domain serializers
(``bytes_to_value`` / ``value_to_bytes``) stay LITTLE-ENDIAN-CANONICAL; only
the memory models reverse the byte order for big-endian.

All BN-less: a fake ``bv`` exposes ``arch.endianness`` whose ``str()`` contains
"Big" for the BE arches.  ``resolve_call_abi`` / ``endianness_of`` stringify
and check, mirroring BN's ``Endianness`` enum.

The little-endian assertions double as the regression guard: the default
``endianness="little"`` path must be byte-identical to the behaviour before big-endian support.
"""

from __future__ import annotations

import pytest

from ragnar_analysis_framework.core.arch import endianness_of
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.domain.taint import TaintDomain, TaintedValue
from ragnar_analysis_framework.core.memory.flat import FlatByteMemory
from ragnar_analysis_framework.core.memory.tainted import TaintedMemory
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Fake BN objects — an arch whose endianness stringifies LE or BE.
# ---------------------------------------------------------------------------
class _FakeEndianness:
    """Mimics a ``binaryninja.Endianness`` enum member by its ``str()``.

    BN's ``_bn_endianness`` lowercases ``str(arch.endianness)`` and checks for
    ``"big"``; ``"LittleEndian"`` / ``"BigEndian"`` are the real member reprs.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __str__(self) -> str:
        return self._name


class _FakeArch:
    def __init__(self, endianness: str) -> None:
        # endianness is a fake enum member, NOT the "little"/"big" string —
        # exercises the stringify-and-check path exactly like a real BN arch.
        self.endianness = _FakeEndianness(endianness)
        self.regs: dict = {}


class _FakeBV:
    def __init__(self, endianness: str) -> None:
        self.arch = _FakeArch(endianness)


def _le_bv() -> _FakeBV:
    return _FakeBV("LittleEndian")


def _be_bv() -> _FakeBV:
    return _FakeBV("BigEndian")


# A 32-bit value whose four bytes are all distinct so byte order is visible.
VAL = 0x11223344
ADDR = 0x4000


# ---------------------------------------------------------------------------
# endianness_of — the resolver helper
# ---------------------------------------------------------------------------
class TestEndiannessOf:
    def test_little(self):
        state = State(bv=_le_bv(), domain=ConcreteDomain())
        assert endianness_of(state) == "little"

    def test_big(self):
        state = State(bv=_be_bv(), domain=ConcreteDomain())
        assert endianness_of(state) == "big"

    def test_bn_less_defaults_little(self):
        # No bv / no arch at all → historical little-endian default.
        state = State(bv=object(), domain=ConcreteDomain())
        assert endianness_of(state) == "little"


# ---------------------------------------------------------------------------
# Concrete: ConcreteDomain over FlatByteMemory
# ---------------------------------------------------------------------------
class TestConcreteFlat:
    def test_little_endian_byte_order_and_round_trip(self):
        """LE regression: LSB at the lowest address, round-trips."""
        state = State(bv=_le_bv(), domain=ConcreteDomain())
        state.store(ADDR, VAL, 4)
        # LSB (0x44) at the lowest address — current/historical behaviour.
        assert state.memory[ADDR] == 0x44
        assert state.memory[ADDR + 1] == 0x33
        assert state.memory[ADDR + 2] == 0x22
        assert state.memory[ADDR + 3] == 0x11
        assert state.load(ADDR, 4) == VAL

    def test_big_endian_byte_order_and_round_trip(self):
        """BE: MSB at the lowest address, round-trips."""
        state = State(bv=_be_bv(), domain=ConcreteDomain())
        state.store(ADDR, VAL, 4)
        # MSB (0x11) at the lowest address.
        assert state.memory[ADDR] == 0x11
        assert state.memory[ADDR + 1] == 0x22
        assert state.memory[ADDR + 2] == 0x33
        assert state.memory[ADDR + 3] == 0x44
        assert state.load(ADDR, 4) == VAL

    def test_le_and_be_bytes_are_mirror_images(self):
        le = State(bv=_le_bv(), domain=ConcreteDomain())
        be = State(bv=_be_bv(), domain=ConcreteDomain())
        le.store(ADDR, VAL, 4)
        be.store(ADDR, VAL, 4)
        le_bytes = [le.memory[ADDR + i] for i in range(4)]
        be_bytes = [be.memory[ADDR + i] for i in range(4)]
        assert le_bytes == be_bytes[::-1]

    def test_single_byte_is_endianness_invariant(self):
        le = State(bv=_le_bv(), domain=ConcreteDomain())
        be = State(bv=_be_bv(), domain=ConcreteDomain())
        le.store(ADDR, 0xAB, 1)
        be.store(ADDR, 0xAB, 1)
        assert le.memory[ADDR] == 0xAB == be.memory[ADDR]
        assert le.load(ADDR, 1) == 0xAB == be.load(ADDR, 1)


# ---------------------------------------------------------------------------
# Direct memory-model calls — the defaulted "little" param is unchanged,
# and a explicit "little" matches the default (regression seam).
# ---------------------------------------------------------------------------
class TestMemoryModelDefaultParam:
    def test_flat_default_param_is_little(self):
        domain = ConcreteDomain()
        m_default = FlatByteMemory()
        m_explicit = FlatByteMemory()
        m_default.store_value(ADDR, VAL, 4, domain)  # default endianness
        m_explicit.store_value(ADDR, VAL, 4, domain, "little")
        assert dict(m_default.items()) == dict(m_explicit.items())
        assert m_default.load_value(ADDR, 4, domain) == VAL

    def test_flat_big_reverses(self):
        domain = ConcreteDomain()
        m = FlatByteMemory()
        m.store_value(ADDR, VAL, 4, domain, "big")
        assert m[ADDR] == 0x11
        assert m.load_value(ADDR, 4, domain, "big") == VAL


# ---------------------------------------------------------------------------
# Taint: TaintDomain over TaintedMemory (z3-independent)
# ---------------------------------------------------------------------------
class TestTaintedMemory:
    def test_big_endian_byte_order_and_labels_preserved(self):
        state = State(bv=_be_bv(), domain=TaintDomain(), mem=TaintedMemory())
        tv = TaintedValue(value=VAL, labels=frozenset({"src"}))
        state.store(ADDR, tv, 4)
        # Concrete bytes are big-endian (MSB at the lowest address).
        assert state.memory[ADDR] == 0x11
        assert state.memory[ADDR + 1] == 0x22
        assert state.memory[ADDR + 2] == 0x33
        assert state.memory[ADDR + 3] == 0x44
        loaded = state.load(ADDR, 4)
        assert isinstance(loaded, TaintedValue)
        assert loaded.value == VAL  # round-trips
        assert loaded.labels == frozenset({"src"})  # labels survive

    def test_little_endian_byte_order_and_labels_preserved(self):
        state = State(bv=_le_bv(), domain=TaintDomain(), mem=TaintedMemory())
        tv = TaintedValue(value=VAL, labels=frozenset({"src"}))
        state.store(ADDR, tv, 4)
        assert state.memory[ADDR] == 0x44  # LSB low — historical
        loaded = state.load(ADDR, 4)
        assert loaded.value == VAL
        assert loaded.labels == frozenset({"src"})

    def test_overlapping_partial_load_unions_labels_both_endiannesses(self):
        # Two adjacent tainted stores; a load straddling them unions labels
        # regardless of endianness (the label union is order-independent).
        for bv in (_le_bv(), _be_bv()):
            state = State(bv=bv, domain=TaintDomain(), mem=TaintedMemory())
            state.store(ADDR, TaintedValue(0xAA, frozenset({"a"})), 1)
            state.store(ADDR + 1, TaintedValue(0xBB, frozenset({"b"})), 1)
            loaded = state.load(ADDR, 2)
            assert loaded.labels == frozenset({"a", "b"})


# ---------------------------------------------------------------------------
# Symbolic: SymbolicDomain over PagedSymbolicMemory (z3-guarded)
# ---------------------------------------------------------------------------
z3 = pytest.importorskip("z3")


def _prove_eq(a, b) -> bool:
    """Prove ``a`` and ``b`` are the SAME bitvector (unsat of ``a != b``)."""
    s = z3.Solver()
    s.add(z3.simplify(a) != z3.simplify(b))
    return s.check() == z3.unsat


class TestPagedSymbolicMemory:
    def _state(self, bv):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        return State(bv=bv, domain=SymbolicDomain(), mem=PagedSymbolicMemory())

    def test_symbolic_round_trip_big_endian(self):
        """A symbolic BitVec stored then loaded round-trips under BE."""
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state = self._state(_be_bv())
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        state.store(ADDR, x, 4)
        loaded = state.load(ADDR, 4)
        assert isinstance(loaded, SymbolicValue)
        assert _prove_eq(loaded.expr, x.expr)

    def test_symbolic_round_trip_little_endian(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state = self._state(_le_bv())
        x = SymbolicValue(expr=z3.BitVec("x", 32), size=4)
        state.store(ADDR, x, 4)
        loaded = state.load(ADDR, 4)
        assert _prove_eq(loaded.expr, x.expr)

    def test_concrete_into_symbolic_store_yields_be_byte_order(self):
        """A concrete-valued store under BE lands MSB-first in the cells."""
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state = self._state(_be_bv())
        v = SymbolicValue(expr=z3.BitVecVal(VAL, 32), size=4)
        state.store(ADDR, v, 4)
        # The cells are concrete int bytes (BitVecVal store), readable via shim.
        assert state.memory[ADDR] == 0x11  # MSB at the lowest address
        assert state.memory[ADDR + 1] == 0x22
        assert state.memory[ADDR + 2] == 0x33
        assert state.memory[ADDR + 3] == 0x44
        # And a concrete load reconstructs the value.
        loaded = state.load(ADDR, 4)
        assert _prove_eq(loaded.expr, z3.BitVecVal(VAL, 32))

    def test_concrete_into_symbolic_store_yields_le_byte_order(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state = self._state(_le_bv())
        v = SymbolicValue(expr=z3.BitVecVal(VAL, 32), size=4)
        state.store(ADDR, v, 4)
        assert state.memory[ADDR] == 0x44  # LSB low — historical
        assert state.memory[ADDR + 3] == 0x11
        loaded = state.load(ADDR, 4)
        assert _prove_eq(loaded.expr, z3.BitVecVal(VAL, 32))

    def test_symbolic_byte_slices_land_msb_first_on_be(self):
        """Direct cell inspection: per-byte Extract slices placed MSB-first.

        With a genuinely-symbolic value, byte 0 (the LSB slice
        ``Extract(7,0,x)``) must land at the HIGHEST address on BE, and the
        MSB slice ``Extract(31,24,x)`` at the lowest.
        """
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state = self._state(_be_bv())
        x = z3.BitVec("x", 32)
        state.store(ADDR, SymbolicValue(expr=x, size=4), 4)
        # Lowest address holds the MSB slice; highest holds the LSB slice.
        msb_cell = state.mem._get_cell(ADDR)
        lsb_cell = state.mem._get_cell(ADDR + 3)
        assert _prove_eq(msb_cell, z3.Extract(31, 24, x))
        assert _prove_eq(lsb_cell, z3.Extract(7, 0, x))

    def test_symbolic_address_path_honors_be_endianness(self):
        """The symbolic-ADDRESS seam (store/load_value_at_expr) must lay bytes
        out BE too — else it disagrees with the concrete-address path on BE.

        Regression: store a concrete value at a
        genuinely-symbolic (but pinned) address with ``endianness="big"``, then
        read it back via the concrete-address ``state.load`` — they must agree
        (MSB at the lowest address), proving the two paths are consistent.
        """
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        domain = SymbolicDomain()
        a = z3.BitVec("a", 64)
        mem.set_constraints([a == ADDR])  # pin the symbolic address to ADDR
        v = SymbolicValue(z3.BitVecVal(VAL, 32), 4)
        mem.store_value_at_expr(a, v, 4, domain, endianness="big")
        # BE: MSB at the lowest address — same layout as the concrete path.
        assert mem._get_cell(ADDR) == 0x11
        assert mem._get_cell(ADDR + 3) == 0x44
        # And the symbolic-address load with BE reconstructs the value.
        loaded, _ = mem.load_value_at_expr(a, 4, domain, endianness="big")
        assert _prove_eq(loaded.expr, z3.BitVecVal(VAL, 32))

    def test_symbolic_address_path_le_default_unchanged(self):
        """LE default for the symbolic-address seam is byte-identical to before."""
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        domain = SymbolicDomain()
        a = z3.BitVec("a", 64)
        mem.set_constraints([a == ADDR])
        v = SymbolicValue(z3.BitVecVal(VAL, 32), 4)
        mem.store_value_at_expr(a, v, 4, domain)  # default endianness="little"
        assert mem._get_cell(ADDR) == 0x44  # LSB low — historical LE behavior
        assert mem._get_cell(ADDR + 3) == 0x11
