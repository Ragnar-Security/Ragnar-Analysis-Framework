"""BN-less unit tests for ``TaintedMemory`` (memory taint).

All tests run without ``binaryninja``.

``TaintedMemory`` is the taint-carrying concrete memory backend: it stores the
concrete bytes AND a per-byte shadow label set so a ``TaintedValue`` stored to
an address and reloaded keeps its labels (which ``FlatByteMemory`` drops on the
``value_to_bytes`` / ``bytes_to_value`` round trip).

Coverage
--------
- Store a ``TaintedValue`` then load it back → labels preserved (and unioned
  across the byte range).
- Partial-overlap load picks up the labels of any tainted byte it straddles.
- A clean (unlabeled) store/load stays clean.
- A clean store OVER a previously tainted range clears the stale labels.
- ``copy()`` isolates the shadow (mutating the clone doesn't touch the parent).
- Unmapped byte in range → ``load_value`` returns ``None``.
- dict-compat shim is concrete-byte-only and does not disturb labels.
- ``__eq__`` against a plain dict compares concrete bytes only.
- Satisfies the ``MemoryModel`` runtime-checkable protocol.
- Wired into a ``State`` over ``TaintDomain``: ``store``/``load`` preserve taint.
"""

from __future__ import annotations

from ragnar_analysis_framework.core.domain.taint import (
    TaintDomain,
    TaintedValue,
    tainted,
    untainted,
)
from ragnar_analysis_framework.core.memory.base import MemoryModel
from ragnar_analysis_framework.core.memory.tainted import TaintedMemory
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _domain() -> TaintDomain:
    return TaintDomain()


def _fake_bv() -> object:
    """Minimal bv: no arch (so reg-width lookups fall back), no image backer."""

    class _NoArch:
        arch = None

    return _NoArch()


# ---------------------------------------------------------------------------
# store_value / load_value — the core taint round trip
# ---------------------------------------------------------------------------
class TestStoreLoadRoundTrip:
    def test_tainted_store_load_preserves_labels(self):
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x100, tainted(0xDEADBEEF, "argv"), 4, domain)

        loaded = mem.load_value(0x100, 4, domain)
        assert isinstance(loaded, TaintedValue)
        assert loaded.value == 0xDEADBEEF
        assert loaded.labels == frozenset({"argv"})

    def test_labels_union_across_byte_range(self):
        """Two adjacent tainted stores → a load spanning both unions labels."""
        mem = TaintedMemory()
        domain = _domain()
        # Two distinct 2-byte tainted stores at 0x200 and 0x202.
        mem.store_value(0x200, tainted(0x1111, "src_a"), 2, domain)
        mem.store_value(0x202, tainted(0x2222, "src_b"), 2, domain)

        # A 4-byte load straddling both picks up the union.
        loaded = mem.load_value(0x200, 4, domain)
        assert isinstance(loaded, TaintedValue)
        assert loaded.labels == frozenset({"src_a", "src_b"})

    def test_partial_overlap_load_picks_up_labels(self):
        """A load that overlaps even one tainted byte carries that label."""
        mem = TaintedMemory()
        domain = _domain()
        # Taint a 4-byte value at 0x300.
        mem.store_value(0x300, tainted(0xCAFEBABE, "user"), 4, domain)
        # Write clean concrete bytes so the load range is fully mapped at
        # 0x302..0x305 without tagging labels there.
        mem.store_value(0x304, untainted(0x0000), 2, domain)

        # Load 0x302..0x305: 0x302,0x303 are tainted (part of the first
        # store), 0x304,0x305 are clean → the load is still tainted.
        loaded = mem.load_value(0x302, 4, domain)
        assert isinstance(loaded, TaintedValue)
        assert loaded.labels == frozenset({"user"})

    def test_clean_store_load_stays_clean(self):
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x400, untainted(0x12345678), 4, domain)

        loaded = mem.load_value(0x400, 4, domain)
        assert isinstance(loaded, TaintedValue)
        assert loaded.value == 0x12345678
        assert loaded.labels == frozenset()

    def test_clean_store_clears_stale_taint(self):
        """A clean store over a tainted range removes the stale labels."""
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x500, tainted(0xFFFF, "old"), 4, domain)
        # Overwrite the same range with a clean value.
        mem.store_value(0x500, untainted(0x0001), 4, domain)

        loaded = mem.load_value(0x500, 4, domain)
        assert loaded.labels == frozenset(), "clean store must clear stale taint"

    def test_unmapped_byte_in_range_returns_none(self):
        mem = TaintedMemory()
        domain = _domain()
        # Only 0x600..0x603 mapped; a 8-byte load straddles unmapped cells.
        mem.store_value(0x600, tainted(0x1111, "x"), 4, domain)
        assert mem.load_value(0x600, 8, domain) is None


# ---------------------------------------------------------------------------
# copy() — fork isolation of the shadow
# ---------------------------------------------------------------------------
class TestCopyIsolatesShadow:
    def test_copy_preserves_bytes_and_labels(self):
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x10, tainted(0xAB, "L"), 1, domain)

        clone = mem.copy()
        assert isinstance(clone, TaintedMemory)
        loaded = clone.load_value(0x10, 1, domain)
        assert loaded.value == 0xAB
        assert loaded.labels == frozenset({"L"})

    def test_mutating_clone_does_not_touch_parent_labels(self):
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x20, tainted(0x01, "parent"), 1, domain)

        clone = mem.copy()
        # Re-tag the clone with a different label and a different value.
        clone.store_value(0x20, tainted(0x02, "child"), 1, domain)

        parent_loaded = mem.load_value(0x20, 1, domain)
        clone_loaded = clone.load_value(0x20, 1, domain)
        assert parent_loaded.labels == frozenset({"parent"})
        assert parent_loaded.value == 0x01
        assert clone_loaded.labels == frozenset({"child"})
        assert clone_loaded.value == 0x02

    def test_clearing_clone_does_not_clear_parent(self):
        mem = TaintedMemory()
        domain = _domain()
        mem.store_value(0x30, tainted(0x09, "keep"), 1, domain)

        clone = mem.copy()
        clone.store_value(0x30, untainted(0x09), 1, domain)  # clear on clone

        assert mem.load_value(0x30, 1, domain).labels == frozenset({"keep"})
        assert clone.load_value(0x30, 1, domain).labels == frozenset()


# ---------------------------------------------------------------------------
# dict-compat shim — concrete-byte-only, leaves labels alone
# ---------------------------------------------------------------------------
class TestDictShim:
    def test_setitem_getitem_concrete_bytes(self):
        mem = TaintedMemory()
        mem[0x40] = 0xAA
        assert mem[0x40] == 0xAA
        assert 0x40 in mem
        assert mem.get(0x41) is None
        assert mem.get(0x40) == 0xAA

    def test_shim_write_does_not_create_labels(self):
        mem = TaintedMemory()
        domain = _domain()
        mem[0x50] = 0xAA  # concrete-byte shim write — no labels
        loaded = mem.load_value(0x50, 1, domain)
        assert loaded.labels == frozenset()

    def test_pop_and_len_and_iter(self):
        mem = TaintedMemory({0x60: 1, 0x61: 2})
        assert len(mem) == 2
        assert sorted(mem) == [0x60, 0x61]
        assert mem.pop(0x60) == 1
        assert 0x60 not in mem
        assert len(mem) == 1

    def test_eq_against_plain_dict_compares_bytes_only(self):
        mem = TaintedMemory()
        domain = _domain()
        # A tainted store still equals the equivalent byte dict — the shim
        # surface is concrete-byte-only.
        mem.store_value(0x70, tainted(0x0102, "t"), 2, domain)
        assert mem == {0x70: 0x02, 0x71: 0x01}

    def test_empty_equals_empty_dict(self):
        assert TaintedMemory() == {}


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------
class TestProtocol:
    def test_is_memory_model_instance(self):
        assert isinstance(TaintedMemory(), MemoryModel)


# ---------------------------------------------------------------------------
# Wired into State over TaintDomain — the real round trip State.store/load
# ---------------------------------------------------------------------------
class TestStateIntegration:
    def test_state_store_load_preserves_taint(self):
        state: State = State(bv=_fake_bv(), domain=TaintDomain())
        state.mem = TaintedMemory()

        state.store(0x1000, tainted(0x41, "stdin"), 4)
        loaded = state.load(0x1000, 4)
        assert isinstance(loaded, TaintedValue)
        assert loaded.value == 0x41
        assert loaded.labels == frozenset({"stdin"})

    def test_state_clean_store_load_stays_clean(self):
        state: State = State(bv=_fake_bv(), domain=TaintDomain())
        state.mem = TaintedMemory()

        state.store(0x2000, untainted(0x55), 4)
        loaded = state.load(0x2000, 4)
        assert loaded.labels == frozenset()
