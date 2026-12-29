"""BN-less unit tests for ``MemoryModel`` protocol and ``FlatByteMemory``.

All tests in this file run without ``binaryninja`` installed.

Coverage
--------
- Byte write/read round-trip through ``load_value`` / ``store_value``.
- Multi-byte little-endian load/store through a ``State`` + domain.
- Unmapped byte in range → ``load_value`` returns ``None`` → ``State.load``
  returns ``undef``.
- dict-compat API: ``[]``, ``in``, ``.get``, ``.pop``, iteration, ``len``.
- Independent clone via ``mem.copy()`` — backend type is preserved
  (``FlatByteMemory``, not a raw dict).
- Fork via ``cloned.mem = state.mem.copy()`` — mutating clone doesn't affect
  original.
- ``memory`` property: get + set (dict and FlatByteMemory assignment).
- ``state.memory == {}`` equality with a plain dict.
- ``MemoryModel`` protocol runtime-checkable isinstance.
- **Proof test**: a fake ``MemoryModel`` that stores DOMAIN VALUES directly
  (no bytes serialisation at all) wired into a ``State`` and round-tripping
  correctly.  This proves the seam now hosts a value-carrying symbolic
  backend without hitting ``domain.value_to_bytes``.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.memory.base import MemoryModel
from ragnar_analysis_framework.core.memory.flat import FlatByteMemory
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeBV:
    """Minimal fake BinaryView for State construction in tests."""

    class _arch:
        regs: dict = {}

    arch = _arch()


def _state() -> State[int]:
    return State(bv=_FakeBV(), domain=ConcreteDomain())


# ---------------------------------------------------------------------------
# FlatByteMemory — construction and dict-compat shim
# ---------------------------------------------------------------------------


class TestFlatByteMemoryBasic:
    def test_empty_on_construction(self):
        mem = FlatByteMemory()
        assert len(mem) == 0

    def test_setitem_getitem_round_trip(self):
        mem = FlatByteMemory()
        mem[0x1000] = 0xAB
        assert mem[0x1000] == 0xAB

    def test_getitem_missing_raises_keyerror(self):
        mem = FlatByteMemory()
        with pytest.raises(KeyError):
            _ = mem[0xDEAD]

    def test_contains_true_after_write(self):
        mem = FlatByteMemory()
        mem[0x2000] = 0x00
        assert 0x2000 in mem

    def test_contains_false_for_unmapped(self):
        mem = FlatByteMemory()
        assert 0x9999 not in mem

    def test_get_mapped_returns_byte(self):
        mem = FlatByteMemory()
        mem[0x3000] = 0x7F
        assert mem.get(0x3000) == 0x7F

    def test_get_unmapped_returns_default(self):
        mem = FlatByteMemory()
        assert mem.get(0xABCD) is None
        assert mem.get(0xABCD, 42) == 42

    def test_pop_mapped(self):
        mem = FlatByteMemory()
        mem[0x4000] = 0x55
        val = mem.pop(0x4000)
        assert val == 0x55
        assert 0x4000 not in mem

    def test_pop_unmapped_with_default(self):
        mem = FlatByteMemory()
        val = mem.pop(0xBEEF, None)
        assert val is None

    def test_pop_unmapped_without_default_raises(self):
        mem = FlatByteMemory()
        with pytest.raises(KeyError):
            mem.pop(0xBEEF)

    def test_len(self):
        mem = FlatByteMemory()
        mem[10] = 1
        mem[20] = 2
        mem[30] = 3
        assert len(mem) == 3

    def test_iteration_yields_addresses(self):
        mem = FlatByteMemory()
        mem[0x10] = 0xAA
        mem[0x20] = 0xBB
        assert set(mem) == {0x10, 0x20}

    def test_items_returns_addr_byte_pairs(self):
        mem = FlatByteMemory()
        mem[0x50] = 0x01
        mem[0x51] = 0x02
        assert dict(mem.items()) == {0x50: 0x01, 0x51: 0x02}

    def test_keys_and_values(self):
        mem = FlatByteMemory()
        mem[100] = 7
        assert list(mem.keys()) == [100]
        assert list(mem.values()) == [7]


# ---------------------------------------------------------------------------
# FlatByteMemory — load_bytes / store_bytes
# ---------------------------------------------------------------------------


class TestFlatByteMemoryLoadStoreBytes:
    def test_store_and_load_single_byte(self):
        mem = FlatByteMemory()
        mem.store_bytes(0x1000, b"\xAB")
        assert mem.load_bytes(0x1000, 1) == b"\xAB"

    def test_store_and_load_multi_byte(self):
        mem = FlatByteMemory()
        mem.store_bytes(0x2000, b"\xDE\xAD\xBE\xEF")
        assert mem.load_bytes(0x2000, 4) == b"\xDE\xAD\xBE\xEF"

    def test_load_unmapped_returns_none(self):
        mem = FlatByteMemory()
        assert mem.load_bytes(0xDEAD, 2) is None

    def test_load_partial_miss_returns_none(self):
        """Only the first byte is mapped — load of 2 bytes should return None."""
        mem = FlatByteMemory()
        mem[0x1000] = 0xFF
        # 0x1001 not mapped → whole 2-byte load is None.
        assert mem.load_bytes(0x1000, 2) is None

    def test_partial_overwrite(self):
        """Store 4 bytes, overwrite 2 in the middle, verify all 4 cells."""
        mem = FlatByteMemory()
        mem.store_bytes(0x3000, b"\x01\x02\x03\x04")
        mem.store_bytes(0x3001, b"\xAA\xBB")  # overwrite bytes 1-2
        assert mem.load_bytes(0x3000, 4) == b"\x01\xAA\xBB\x04"


# ---------------------------------------------------------------------------
# FlatByteMemory — load_value / store_value (primary primitives)
# ---------------------------------------------------------------------------


class TestFlatByteMemoryLoadStoreValue:
    def test_store_and_load_value_single_byte(self):
        mem = FlatByteMemory()
        domain = ConcreteDomain()
        mem.store_value(0x1000, 0xAB, 1, domain)
        result = mem.load_value(0x1000, 1, domain)
        assert result == 0xAB

    def test_store_and_load_value_multi_byte_little_endian(self):
        mem = FlatByteMemory()
        domain = ConcreteDomain()
        mem.store_value(0x2000, 0xDEAD_BEEF, 4, domain)
        result = mem.load_value(0x2000, 4, domain)
        assert result == 0xDEAD_BEEF

    def test_load_value_unmapped_returns_none(self):
        """load_value returns None for unmapped ranges — not undef, not 0."""
        mem = FlatByteMemory()
        domain = ConcreteDomain()
        assert mem.load_value(0xDEAD, 4, domain) is None

    def test_load_value_partial_miss_returns_none(self):
        mem = FlatByteMemory()
        domain = ConcreteDomain()
        mem.store_value(0x1000, 0xBEEF, 2, domain)
        # Byte at 0x1002 unmapped → None
        assert mem.load_value(0x1000, 4, domain) is None

    def test_store_value_writes_individual_bytes(self):
        """Verify bytes are stored little-endian, exactly as before."""
        mem = FlatByteMemory()
        domain = ConcreteDomain()
        mem.store_value(0x1000, 0xDEAD_BEEF, 4, domain)
        assert mem[0x1000] == 0xEF
        assert mem[0x1001] == 0xBE
        assert mem[0x1002] == 0xAD
        assert mem[0x1003] == 0xDE


# ---------------------------------------------------------------------------
# FlatByteMemory — equality
# ---------------------------------------------------------------------------


class TestFlatByteMemoryEquality:
    def test_equal_to_empty_dict(self):
        mem = FlatByteMemory()
        assert mem == {}

    def test_not_equal_to_nonempty_dict(self):
        mem = FlatByteMemory()
        assert mem != {0x1000: 0xFF}

    def test_equal_to_matching_dict(self):
        mem = FlatByteMemory()
        mem[0x10] = 0x01
        mem[0x11] = 0x02
        assert mem == {0x10: 0x01, 0x11: 0x02}

    def test_equal_to_another_flat_byte_memory(self):
        a = FlatByteMemory()
        a[0xAA] = 0x55
        b = FlatByteMemory()
        b[0xAA] = 0x55
        assert a == b

    def test_not_equal_to_other_flat_byte_memory(self):
        a = FlatByteMemory()
        a[0x1] = 0xFF
        b = FlatByteMemory()
        assert a != b


# ---------------------------------------------------------------------------
# FlatByteMemory — cloning preserves backend type
# ---------------------------------------------------------------------------


class TestFlatByteMemoryCopy:
    def test_copy_returns_flat_byte_memory(self):
        """copy() must return a FlatByteMemory, not a raw dict."""
        orig = FlatByteMemory()
        orig[0x1000] = 0xAA
        clone = orig.copy()
        assert isinstance(clone, FlatByteMemory)

    def test_copy_is_independent(self):
        """Mutating the clone must not affect the original."""
        orig = FlatByteMemory()
        orig[0x1000] = 0xAA
        clone = orig.copy()
        clone[0x1000] = 0xFF
        clone[0x2000] = 0x11
        assert orig[0x1000] == 0xAA
        assert 0x2000 not in orig

    def test_original_mutation_does_not_affect_copy(self):
        """Mutating the original after copying must not affect the clone."""
        orig = FlatByteMemory()
        orig[0x5000] = 0x42
        clone = orig.copy()
        orig[0x5000] = 0x99
        orig[0x6000] = 0x01
        assert clone[0x5000] == 0x42
        assert 0x6000 not in clone

    def test_copy_contains_same_data(self):
        orig = FlatByteMemory()
        orig.store_bytes(0x100, b"\x01\x02\x03")
        clone = orig.copy()
        assert clone.load_bytes(0x100, 3) == b"\x01\x02\x03"


# ---------------------------------------------------------------------------
# FlatByteMemory — dict() interop (kept for any legacy callers)
# ---------------------------------------------------------------------------


class TestFlatByteMemoryDictInterop:
    def test_dict_of_flat_byte_memory(self):
        """dict(FlatByteMemory) must work — iterates keys + getitem."""
        mem = FlatByteMemory()
        mem[0x10] = 0xAA
        mem[0x20] = 0xBB
        d = dict(mem)
        assert d == {0x10: 0xAA, 0x20: 0xBB}


# ---------------------------------------------------------------------------
# MemoryModel protocol runtime check
# ---------------------------------------------------------------------------


class TestMemoryModelProtocol:
    def test_flat_byte_memory_is_memory_model(self):
        assert isinstance(FlatByteMemory(), MemoryModel)


# ---------------------------------------------------------------------------
# State.memory property
# ---------------------------------------------------------------------------


class TestStateMemoryProperty:
    def test_default_is_flat_byte_memory(self):
        state = _state()
        assert isinstance(state.mem, FlatByteMemory)
        assert isinstance(state.memory, FlatByteMemory)

    def test_memory_property_returns_mem(self):
        state = _state()
        assert state.memory is state.mem

    def test_memory_setter_accepts_dict(self):
        """Assigning a plain dict wraps it in FlatByteMemory."""
        state = _state()
        state.memory = {0x1000: 0xAB, 0x1001: 0xCD}
        assert isinstance(state.mem, FlatByteMemory)
        assert state.memory[0x1000] == 0xAB
        assert state.memory[0x1001] == 0xCD

    def test_memory_setter_accepts_flat_byte_memory(self):
        state = _state()
        new_mem = FlatByteMemory({0x2000: 0xFF})
        state.memory = new_mem
        assert state.mem is new_mem

    def test_memory_equals_empty_dict_when_fresh(self):
        """state.memory == {} must work (tests do this)."""
        state = _state()
        assert state.memory == {}

    def test_memory_not_equal_empty_dict_after_write(self):
        state = _state()
        state.memory[0x1000] = 0x01
        assert state.memory != {}


# ---------------------------------------------------------------------------
# State.load / State.store through FlatByteMemory (via load_value/store_value)
# ---------------------------------------------------------------------------


class TestStateLoadStoreViaMemoryModel:
    def test_single_byte_round_trip(self):
        state = _state()
        state.store(0x1000, 0xAA, size=1)
        assert state.load(0x1000, size=1) == 0xAA

    def test_multi_byte_little_endian_round_trip(self):
        state = _state()
        state.store(0x2000, 0xDEAD_BEEF, size=4)
        assert state.load(0x2000, size=4) == 0xDEAD_BEEF

    def test_bytes_in_memory_after_store(self):
        """Store 0xDEADBEEF, verify individual bytes in memory (little-endian)."""
        state = _state()
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        assert state.memory[0x1000] == 0xEF
        assert state.memory[0x1001] == 0xBE
        assert state.memory[0x1002] == 0xAD
        assert state.memory[0x1003] == 0xDE

    def test_unmapped_bytes_in_range_are_undef(self):
        """Only the unmapped bytes are undef (ConcreteDomain.undef == 0)."""
        state = _state()
        state.store(0x1000, 0xBEEF, size=2)
        assert state.load(0x1000, size=4) == 0x0000_BEEF
        assert state.load(0x2000, size=4) == state.domain.undef(4)

    def test_partial_overlap_reads(self):
        state = _state()
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        assert state.load(0x1000, size=1) == 0xEF
        assert state.load(0x1001, size=1) == 0xBE
        assert state.load(0x1002, size=1) == 0xAD
        assert state.load(0x1003, size=1) == 0xDE

    def test_overlapping_stores_preserve_byte_granularity(self):
        state = _state()
        state.store(0x1000, 0xDEAD_BEEF, size=4)
        state.store(0x1002, 0x1234, size=2)
        assert state.load(0x1000, size=4) == 0x1234_BEEF


# ---------------------------------------------------------------------------
# Fork via mem.copy() — backend-type-preserving clone
# ---------------------------------------------------------------------------


class TestStateForkViaMem:
    def test_mem_copy_clone_is_independent(self):
        """_clone_state now uses cloned.mem = state.mem.copy() — verify."""
        state = _state()
        state.store(0x1000, 0xAA, size=1)

        # Simulate the new _clone_state path exactly.
        cloned = State(bv=state.bv, domain=state.domain)
        cloned.regs = dict(state.regs)
        cloned.mem = state.mem.copy()

        assert cloned.load(0x1000, size=1) == 0xAA

        cloned.store(0x1000, 0xFF, size=1)
        assert state.load(0x1000, size=1) == 0xAA  # original unaffected

    def test_mem_copy_preserves_backend_type(self):
        """copy() must return FlatByteMemory, not a raw dict."""
        state = _state()
        state.store(0x2000, 0xBB, size=1)
        clone_mem = state.mem.copy()
        assert isinstance(clone_mem, FlatByteMemory)

    def test_original_mutation_does_not_affect_fork(self):
        state = _state()
        state.store(0x3000, 0xCC, size=1)

        cloned = State(bv=state.bv, domain=state.domain)
        cloned.mem = state.mem.copy()

        state.store(0x3000, 0xDD, size=1)
        state.store(0x4000, 0xEE, size=1)

        assert cloned.load(0x3000, size=1) == 0xCC
        assert cloned.load(0x4000, size=1) == 0  # undef


# ---------------------------------------------------------------------------
# PROOF TEST — value-carrying backend (no bytes serialisation at all)
#
# This demonstrates that the seam can now host a symbolic-capable backend.
# The fake MemoryModel stores domain values (V) directly in a dict[int, V]
# — no bytes round-trip, no domain.value_to_bytes, no domain.bytes_to_value.
# State.load/store delegate to load_value/store_value so they transparently
# use the fake backend without ever calling the bytes path.
# ---------------------------------------------------------------------------


class _ValueMemory:
    """Fake MemoryModel that stores domain values directly.

    Represents what a ``PagedSymbolicMemory`` will do — hold cells that
    are domain values (potentially z3 expressions), not raw bytes.
    ``load_value`` / ``store_value`` never touch bytes at all.
    """

    def __init__(self) -> None:
        # Maps (addr, size) → V. A real paged model would use z3
        # concat/extract; here we just track the exact stored value.
        self._cells: dict[tuple[int, int], Any] = {}
        self._bytes_touched = False  # proof: never set to True

    # --- primary primitives ---
    def load_value(
        self, addr: int, size: int, domain: Any, endianness: str = "little"
    ) -> Any:
        # No bytes. No domain.bytes_to_value. Return the stored value directly.
        # Value-granular: byte order is irrelevant, so endianness is ignored.
        return self._cells.get((addr, size))

    def store_value(
        self,
        addr: int,
        value: Any,
        size: int,
        domain: Any,
        endianness: str = "little",
    ) -> None:
        # No bytes. No domain.value_to_bytes. Store the value directly.
        # Value-granular: byte order is irrelevant, so endianness is ignored.
        self._cells[(addr, size)] = value

    # --- secondary byte path (not used in the proof test) ---
    def load_bytes(self, addr: int, size: int) -> Optional[bytes]:
        self._bytes_touched = True
        return None

    def store_bytes(self, addr: int, data: bytes) -> None:
        self._bytes_touched = True

    # --- dict shim (minimal, not the focus here) ---
    def __getitem__(self, addr: int) -> int:
        raise KeyError(addr)

    def __setitem__(self, addr: int, byte: int) -> None:
        pass

    def __contains__(self, addr: object) -> bool:
        return False

    def get(self, addr: int, default: Any = None) -> Any:
        return default

    def pop(self, addr: int, *args: Any) -> Any:
        if args:
            return args[0]
        raise KeyError(addr)

    def items(self) -> Any:
        return []

    def __iter__(self) -> Iterator[int]:
        return iter([])

    def __len__(self) -> int:
        return 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ValueMemory) and self._cells == other._cells

    def copy(self) -> "_ValueMemory":
        c = _ValueMemory()
        c._cells = dict(self._cells)
        return c


class TestProofValueCarryingBackend:
    """Prove the seam can host a symbolic-capable backend.

    These tests demonstrate that State.load/store route through
    load_value/store_value so a backend that stores domain values directly
    (no bytes) works correctly — and that the bytes path is never invoked.
    """

    def _state_with_value_memory(self) -> State[int]:
        state = State(bv=_FakeBV(), domain=ConcreteDomain())
        state.mem = _ValueMemory()
        return state

    def test_store_and_load_via_value_backend_round_trips(self):
        """State.load(State.store(v)) == v through a bytes-free backend."""
        state = self._state_with_value_memory()
        # For ConcreteDomain, load_value returns the stored int directly.
        # The key point: no bytes serialisation is involved in the path
        # State.store → mem.store_value → _ValueMemory.store_value.
        state.store(0x1000, 42, size=4)
        result = state.load(0x1000, size=4)
        assert result == 42

    def test_bytes_path_never_invoked_by_state_load_store(self):
        """State.load/store must never call load_bytes/store_bytes."""
        state = self._state_with_value_memory()
        mem = state.mem  # _ValueMemory instance
        assert isinstance(mem, _ValueMemory)

        state.store(0x2000, 99, size=1)
        state.load(0x2000, size=1)

        assert not mem._bytes_touched, (
            "State.load/store went through the bytes path — "
            "seam is still bytes-centric, not value-centric"
        )

    def test_unmapped_value_returns_undef(self):
        """load_value returning None → State.load returns domain.undef."""
        state = self._state_with_value_memory()
        result = state.load(0xDEAD, size=4)
        assert result == state.domain.undef(4)

    def test_mem_copy_preserves_value_backend_type(self):
        """copy() must return the same backend type, not downgrade to bytes."""
        state = self._state_with_value_memory()
        state.store(0x3000, 77, size=2)
        clone_mem = state.mem.copy()
        assert isinstance(clone_mem, _ValueMemory)
        # And the data is there.
        cloned = State(bv=state.bv, domain=state.domain)
        cloned.mem = clone_mem
        assert cloned.load(0x3000, size=2) == 77
