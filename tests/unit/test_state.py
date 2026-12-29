"""Unit tests for `core.state.State`.

A fake `bv` exposing `arch.regs[name].size` is used so these tests run
without `binaryninja` installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.state import CallFrame, State


@dataclass
class _FakeRegInfo:
    size: int
    full_width_reg: str = ""
    offset: int = 0


class _FakeArch:
    def __init__(self, reg_infos: dict[str, _FakeRegInfo]):
        self.regs = reg_infos


class _FakeBV:
    def __init__(self, reg_infos: dict[str, _FakeRegInfo]):
        self.arch = _FakeArch(reg_infos)


@pytest.fixture
def bv() -> _FakeBV:
    # A minimal x86-64-shaped rax/eax/al overlap so register-width
    # propagation (now centralised in ``State.set_reg``) has the
    # ``full_width_reg`` / ``offset`` metadata it derives the layout from.
    return _FakeBV(
        {
            "rax": _FakeRegInfo(size=8, full_width_reg="rax", offset=0),
            "eax": _FakeRegInfo(size=4, full_width_reg="rax", offset=0),
            "al": _FakeRegInfo(size=1, full_width_reg="rax", offset=0),
        }
    )


@pytest.fixture
def state(bv) -> State[int]:
    return State(bv=bv, domain=ConcreteDomain())


class TestRegisters:
    def test_set_then_get(self, state):
        state.set_reg("rax", 0xDEAD_BEEF)
        assert state.get_reg("rax") == 0xDEAD_BEEF

    def test_get_unknown_register_returns_undef(self, state):
        # ConcreteDomain.undef returns 0 regardless of size.
        assert state.get_reg("rbx") == 0

    def test_set_reg_propagates_to_sub_registers(self, state):
        # Register-width propagation is now CENTRALISED in ``State.set_reg``
        # (it was previously bolted onto the LLIL SET_REG visitor only).  A
        # full-width write to a PHYSICAL register therefore refreshes its
        # overlapping sub-registers.  ``write_size=None`` here uses ``rax``'s
        # natural 8-byte width.
        state.set_reg("rax", 0xDEAD_BEEFCAFEBABE)
        assert state.get_reg("rax") == 0xDEAD_BEEFCAFEBABE
        # `eax` (low 4 bytes) and `al` (low byte) are now derived slices.
        assert state.get_reg("eax") == 0xCAFEBABE
        assert state.get_reg("al") == 0xBE

    def test_set_reg_no_propagation_for_non_arch_name(self):
        # A name that is NOT a physical register (not in ``arch.regs``) is a
        # plain write — propagation early-returns.  This is the contract MLIL /
        # HLIL named variables (var_14, rax_1, ...) rely on.
        bv = _FakeBV({"rax": _FakeRegInfo(size=8, full_width_reg="rax")})
        state = State(bv=bv, domain=ConcreteDomain())
        state.set_reg("var_14", 0xDEAD_BEEF)
        assert state.get_reg("var_14") == 0xDEAD_BEEF
        # No spurious sibling registers were created.
        assert "rax" not in state.regs

    def test_set_reg_overwrites(self, state):
        state.set_reg("rax", 1)
        state.set_reg("rax", 2)
        assert state.get_reg("rax") == 2

    def test_unknown_register_with_no_arch_info_still_works(self):
        # bv with no `arch` attribute at all.
        state = State(bv=object(), domain=ConcreteDomain())
        # Should not raise — falls back to default size, returns undef.
        assert state.get_reg("anything") == 0


class TestMemory:
    def test_store_then_load(self, state):
        state.store(0x1000, 0xAA, size=1)
        assert state.load(0x1000, size=1) == 0xAA

    def test_load_unmapped_returns_undef(self, state):
        assert state.load(0xDEAD, size=4) == 0

    def test_store_overwrites(self, state):
        state.store(0x1000, 1, size=4)
        state.store(0x1000, 2, size=4)
        assert state.load(0x1000, size=4) == 2

    def test_multi_byte_round_trip(self, state):
        # 4-byte store, 4-byte load returns the original value.
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        assert state.load(0x1000, size=4) == 0xDEAD_BEEF

    def test_memory_is_byte_addressed(self, state):
        # Storing 0xDEAD_BEEF little-endian at 0x1000 yields cells:
        #   0x1000 -> 0xEF, 0x1001 -> 0xBE, 0x1002 -> 0xAD, 0x1003 -> 0xDE
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        assert state.memory[0x1000] == 0xEF
        assert state.memory[0x1001] == 0xBE
        assert state.memory[0x1002] == 0xAD
        assert state.memory[0x1003] == 0xDE

    def test_partial_overlap_read_returns_correct_byte(self, state):
        # 4-byte store, then 1-byte loads at each offset within the range.
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        assert state.load(0x1000, size=1) == 0xEF
        assert state.load(0x1001, size=1) == 0xBE
        assert state.load(0x1002, size=1) == 0xAD
        assert state.load(0x1003, size=1) == 0xDE

    def test_partial_overlap_read_two_bytes(self, state):
        # Read a 2-byte slice from the middle of a 4-byte store.
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        # Bytes at 0x1001..0x1002 are 0xBE, 0xAD → LE int = 0xADBE.
        assert state.load(0x1001, size=2) == 0xADBE

    def test_mixed_defined_undef_keeps_the_defined_bytes(self, state):
        # Only bytes 0x1000..0x1001 are defined.  The other two bytes of the
        # load are unknown, which is zero for the concrete domain.
        state.store(0x1000, 0xBEEF, size=2)
        assert state.load(0x1000, size=4) == 0x0000_BEEF

    def test_overlapping_stores_preserve_byte_granularity(self, state):
        # Two overlapping multi-byte stores; the later one only overwrites
        # the bytes it actually covers.
        state.store(0x1000, 0xDEAD_BEEF, size=4)  # 4 bytes
        state.store(0x1002, 0x1234, size=2)  # overwrites bytes 2-3
        # Bytes 0x1000..0x1001 are still 0xEF, 0xBE from the first store;
        # bytes 0x1002..0x1003 are now 0x34, 0x12 from the second.
        assert state.load(0x1000, size=4) == 0x1234_BEEF


class TestCallStack:
    def test_push_and_pop_lifo(self, state):
        # Simulate caller A at index 10, then B at index 20.
        state.curr_function = "A"
        state.push_call(return_index=11)
        state.curr_function = "B"
        state.push_call(return_index=21)
        state.curr_function = "C"

        top = state.pop_call()
        assert isinstance(top, CallFrame)
        assert top.function == "B"
        assert top.return_index == 21

        next_ = state.pop_call()
        assert next_.function == "A"
        assert next_.return_index == 11

        assert state.pop_call() is None

    def test_pop_on_empty_returns_none(self, state):
        assert state.pop_call() is None
