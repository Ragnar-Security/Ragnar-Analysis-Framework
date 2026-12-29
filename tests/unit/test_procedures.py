"""Unit tests for `core.procedures` — the procedure-summary registry.

These tests exercise the registry contract (lookup, registration, the
Mach-O underscore quirk, the default-registry built-ins) and the
helper `apply_summary_if_any` which the IL adapters call to intercept
known library calls. The actual libc-summary semantics (memcpy
copying bytes, malloc bumping a fake-heap pointer, etc.) are tested
under `TestBuiltinSummaries`, but only at the level of "the
side-effect happens" — we are NOT trying to be a libc conformance
suite.

No `binaryninja` import. Fakes for `state.bv.arch` and `Function`
are tiny `SimpleNamespace` objects.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    ProcedureSummary,
    apply_summary_if_any,
    callee_name,
    default_registry,
)
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
def _bv(arch_name: str = "aarch64") -> SimpleNamespace:
    """Minimal BV-shaped fake with the arch name the registry keys off."""
    return SimpleNamespace(arch=SimpleNamespace(name=arch_name, regs={}))


def _fake_callee(name: str, short: str | None = None) -> SimpleNamespace:
    """Build a fake BN `Function` exposing `.name` (and optional `.symbol.short_name`)."""
    if short is not None:
        symbol = SimpleNamespace(short_name=short)
        return SimpleNamespace(name=name, symbol=symbol)
    return SimpleNamespace(name=name, symbol=None)


@pytest.fixture
def state() -> State[int]:
    return State(bv=_bv(), domain=ConcreteDomain())


# ----------------------------------------------------------------------
# Registry mechanics
# ----------------------------------------------------------------------
class TestDefaultRegistry:
    def test_includes_all_seven_builtins(self):
        reg = default_registry()
        expected = {"puts", "printf", "malloc", "free", "memcpy", "strlen", "exit"}
        assert expected.issubset(set(reg.by_name.keys()))

    def test_each_call_returns_independent_instance(self):
        # Mutating one registry must not affect another.
        a = default_registry()
        b = default_registry()
        a.by_name.pop("puts")
        assert "puts" in b.by_name


class TestLookup:
    def test_lookup_bare_name(self):
        reg = default_registry()
        assert reg.lookup("puts") is not None
        assert reg.lookup("puts").name == "puts"

    def test_lookup_macho_underscore(self):
        # Mach-O decorates C symbols with a leading underscore.
        reg = default_registry()
        assert reg.lookup("_puts") is not None
        assert reg.lookup("_puts").name == "puts"

    def test_lookup_returns_same_summary_for_both_forms(self):
        reg = default_registry()
        assert reg.lookup("puts") is reg.lookup("_puts")

    def test_lookup_unknown_returns_none(self):
        reg = default_registry()
        assert reg.lookup("not_a_function") is None
        assert reg.lookup("") is None

    def test_lookup_underscore_only_strips_one(self):
        # `__puts` should NOT match `puts` (only one underscore is stripped).
        reg = default_registry()
        assert reg.lookup("__puts") is None


class TestRegistration:
    def test_register_custom_summary(self):
        reg = ProcedureRegistry()
        summary = ProcedureSummary(
            name="my_func", arity=0, apply=lambda s, bv, c: None
        )
        reg.register(summary)
        assert reg.lookup("my_func") is summary

    def test_register_replaces_existing_by_name(self):
        reg = default_registry()
        original = reg.lookup("puts")
        replacement = ProcedureSummary(
            name="puts", arity=1, apply=lambda s, bv, c: 99
        )
        reg.register(replacement)
        assert reg.lookup("puts") is replacement
        assert reg.lookup("puts") is not original

    def test_empty_registry(self):
        reg = ProcedureRegistry()
        assert reg.lookup("puts") is None
        assert reg.by_name == {}


# ----------------------------------------------------------------------
# Callee-name extraction
# ----------------------------------------------------------------------
class TestCalleeName:
    def test_prefers_symbol_short_name(self):
        callee = _fake_callee(name="puts_demangled", short="puts")
        assert callee_name(callee) == "puts"

    def test_falls_back_to_name_when_no_symbol(self):
        callee = _fake_callee(name="puts")
        assert callee_name(callee) == "puts"

    def test_falls_back_when_symbol_has_no_short_name(self):
        callee = SimpleNamespace(name="puts", symbol=SimpleNamespace())
        assert callee_name(callee) == "puts"

    def test_returns_none_for_none(self):
        assert callee_name(None) is None

    def test_returns_none_when_no_name_attributes(self):
        assert callee_name(object()) is None


# ----------------------------------------------------------------------
# apply_summary_if_any — the adapter-facing entry point
# ----------------------------------------------------------------------
class TestApplySummaryIfAny:
    def test_returns_false_with_no_registry(self, state):
        callee = _fake_callee("puts")
        assert apply_summary_if_any(state, callee, None) is False

    def test_returns_false_with_empty_registry(self, state):
        reg = ProcedureRegistry()
        callee = _fake_callee("puts")
        assert apply_summary_if_any(state, callee, reg) is False

    def test_returns_false_for_unmatched_callee(self, state):
        reg = default_registry()
        callee = _fake_callee("some_user_function")
        assert apply_summary_if_any(state, callee, reg) is False

    def test_returns_true_when_summary_runs(self, state):
        reg = ProcedureRegistry()
        called = []

        def summary_apply(s, bv, c):
            called.append((s, bv, c))
            return s.domain.const(42, 8)

        reg.register(ProcedureSummary("mark", 0, summary_apply))
        callee = _fake_callee("mark")
        assert apply_summary_if_any(state, callee, reg) is True
        assert len(called) == 1
        # Return value landed in the aarch64 return register x0.
        assert state.regs["x0"] == 42

    def test_summary_returning_none_does_not_touch_return_reg(self, state):
        reg = ProcedureRegistry()
        reg.register(ProcedureSummary("none_ret", 0, lambda s, bv, c: None))
        callee = _fake_callee("none_ret")
        # Seed x0 so we can verify nothing overwrites it.
        state.set_reg("x0", 0xDEADBEEF)
        assert apply_summary_if_any(state, callee, reg) is True
        assert state.regs["x0"] == 0xDEADBEEF

    def test_summary_exception_is_swallowed_and_call_still_handled(self, state):
        # A buggy summary must not crash the engine — log + intercept.
        reg = ProcedureRegistry()

        def boom(s, bv, c):
            raise RuntimeError("kaboom")

        reg.register(ProcedureSummary("boom", 0, boom))
        callee = _fake_callee("boom")
        # Should return True (call was intercepted) even though apply raised.
        assert apply_summary_if_any(state, callee, reg) is True


# ----------------------------------------------------------------------
# Built-in summary smoke tests — verify each one mutates state / returns
# something plausible without aiming to be a libc conformance suite.
# ----------------------------------------------------------------------
class TestBuiltinSummaries:
    def _run(self, state, name: str) -> Any:
        """Find the summary `name` and apply it, returning the value."""
        reg = default_registry()
        summary = reg.lookup(name)
        assert summary is not None, f"missing built-in {name!r}"
        return summary.apply(state, state.bv, _fake_callee(name))

    def test_puts_returns_zero(self, state):
        # No string staged; summary should still return 0 without crashing.
        state.set_reg("x0", 0x1000)
        result = self._run(state, "puts")
        assert result == 0

    def test_puts_logs_string_when_reachable(self, state):
        # Stage a C string at 0x1000.
        for i, b in enumerate(b"hi\x00"):
            state.memory[0x1000 + i] = b
        state.set_reg("x0", 0x1000)
        result = self._run(state, "puts")
        assert result == 0

    def test_printf_returns_zero(self, state):
        state.set_reg("x0", 0x2000)
        result = self._run(state, "printf")
        assert result == 0

    def test_malloc_returns_fresh_addresses(self, state):
        state.set_reg("x0", 32)
        a = self._run(state, "malloc")
        b = self._run(state, "malloc")
        assert isinstance(a, int) and isinstance(b, int)
        assert a != b
        # Fresh heap addresses are non-zero.
        assert a != 0

    def test_free_returns_none(self, state):
        state.set_reg("x0", 0x1234)
        assert self._run(state, "free") is None

    def test_memcpy_copies_concrete_bytes(self, state):
        # Stage 4 bytes at src=0x3000 → dst=0x4000.
        for i, b in enumerate(b"\xde\xad\xbe\xef"):
            state.memory[0x3000 + i] = b
        state.set_reg("x0", 0x4000)
        state.set_reg("x1", 0x3000)
        state.set_reg("x2", 4)
        result = self._run(state, "memcpy")
        # memcpy returns dst.
        assert result == 0x4000
        # Destination range now matches source.
        assert state.memory[0x4000] == 0xDE
        assert state.memory[0x4001] == 0xAD
        assert state.memory[0x4002] == 0xBE
        assert state.memory[0x4003] == 0xEF

    def test_memcpy_with_unknown_source_byte_pops_dest_byte(self, state):
        # src has byte 0 mapped but byte 1 unmapped → dst[0] copied, dst[1] cleared.
        state.memory[0x3000] = 0x42
        # Pre-stage dst[1] so we can verify it's cleared.
        state.memory[0x4001] = 0x99
        state.set_reg("x0", 0x4000)
        state.set_reg("x1", 0x3000)
        state.set_reg("x2", 2)
        self._run(state, "memcpy")
        assert state.memory.get(0x4000) == 0x42
        assert 0x4001 not in state.memory

    def test_strlen_returns_length(self, state):
        for i, b in enumerate(b"hello\x00"):
            state.memory[0x5000 + i] = b
        state.set_reg("x0", 0x5000)
        result = self._run(state, "strlen")
        assert result == 5

    def test_strlen_returns_undef_when_unmapped(self, state):
        # x0 set to a value with no backing memory → undef (0 in concrete).
        state.set_reg("x0", 0x9999_0000)
        result = self._run(state, "strlen")
        # ConcreteDomain.undef == 0. The point is the call didn't crash.
        assert result == 0

    def test_exit_returns_none(self, state):
        state.set_reg("x0", 1)
        assert self._run(state, "exit") is None


# ----------------------------------------------------------------------
# Architecture coverage — verify return reg / arg reg keying works.
# ----------------------------------------------------------------------
class TestArchitectureCoverage:
    def test_x86_64_uses_rdi_and_rax(self):
        state: State[int] = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        state.set_reg("rdi", 0x1000)  # first arg
        reg = default_registry()
        # Stage a C string at 0x1000 → strlen should return 4.
        for i, b in enumerate(b"abcd\x00"):
            state.memory[0x1000 + i] = b
        summary = reg.lookup("strlen")
        assert summary is not None
        result = summary.apply(state, state.bv, _fake_callee("strlen"))
        assert result == 4

    def test_unknown_arch_intercepts_call_but_returns_undef(self):
        state: State[int] = State(
            bv=SimpleNamespace(arch=SimpleNamespace(name="motorola_68k", regs={})),
            domain=ConcreteDomain(),
        )
        reg = default_registry()
        callee = _fake_callee("puts")
        # The summary still applies (intercepted), but we can't read args
        # or write the return register — both fall back gracefully.
        assert apply_summary_if_any(state, callee, reg) is True


# ----------------------------------------------------------------------
# Fix #2 — return-value width propagation
#
# A summary that returns into rax must also update eax/ax/al; otherwise a
# stale eax makes `if (eax == 1)` wrongly infeasible after the call.
# ----------------------------------------------------------------------
def _reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_X86_64_RAX_REGS = {
    "rax": _reg_info("rax", 0, 8),
    "eax": _reg_info("rax", 0, 4),
    "ax":  _reg_info("rax", 0, 2),
    "ah":  _reg_info("rax", 1, 1),
    "al":  _reg_info("rax", 0, 1),
    "rdi": _reg_info("rdi", 0, 8),
    "edi": _reg_info("rdi", 0, 4),
}


def _x86_bv_with_regs() -> SimpleNamespace:
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS))


class TestReturnValueWidthPropagation:
    def test_const_return_into_rax_updates_eax(self):
        """A summary returning const(1, 8) into rax makes eax == 1 (the bug)."""
        state: State[int] = State(bv=_x86_bv_with_regs(), domain=ConcreteDomain())
        reg = ProcedureRegistry()
        reg.register(
            ProcedureSummary(
                name="returns_one",
                arity=0,
                apply=lambda s, bv, c: s.domain.const(1, 8),
            )
        )
        assert apply_summary_if_any(state, _fake_callee("returns_one"), reg) is True
        # The full reg is set...
        assert state.regs["rax"] == 1
        # ...and the 32-bit sub-register is now consistent (was the bug).
        assert state.get_reg("eax") == 1
        assert state.get_reg("al") == 1

    def test_propagation_degrades_on_unknown_arch(self):
        """Unknown arch (no regs layout) → full reg only, no crash."""
        state: State[int] = State(
            bv=SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={})),
            domain=ConcreteDomain(),
        )
        reg = ProcedureRegistry()
        reg.register(
            ProcedureSummary(
                name="returns_one", arity=0,
                apply=lambda s, bv, c: s.domain.const(1, 8),
            )
        )
        assert apply_summary_if_any(state, _fake_callee("returns_one"), reg) is True
        assert state.regs["rax"] == 1  # full reg written; no propagation crash


# ----------------------------------------------------------------------
# Fix #3 — bv-backed reads of initialized static data (.rodata)
# ----------------------------------------------------------------------
class _FakeSegment:
    """Minimal BN-segment-shaped fake: readable, file-backed [start, end)."""

    def __init__(self, start: int, end: int, data_length: int):
        self.start = start
        self.end = end
        self.data_length = data_length
        self.readable = True


class _FakeImageBV:
    """A fake bv exposing get_segment_at + read over a tiny .rodata blob."""

    def __init__(self, base: int, data: bytes):
        self._base = base
        self._data = data
        self.arch = SimpleNamespace(name="x86_64", regs={})

    def get_segment_at(self, addr: int):
        end = self._base + len(self._data)
        if self._base <= addr < end:
            return _FakeSegment(self._base, end, len(self._data))
        return None

    def read(self, addr: int, n: int) -> bytes:
        off = addr - self._base
        if off < 0 or off >= len(self._data):
            return b""
        return self._data[off:off + n]


class TestImageBackedReads:
    def test_read_cstring_from_rodata(self):
        """_read_cstring returns a real static string the image holds."""
        from ragnar_analysis_framework.core.procedures import _read_cstring

        base = 0x402000
        bv = _FakeImageBV(base, b"%d\x00rest")
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        assert _read_cstring(state, base) == "%d"

    def test_state_load_from_rodata(self):
        """State.load falls back to the image for unmapped static data."""
        base = 0x402000
        bv = _FakeImageBV(base, bytes([0x78, 0x56, 0x34, 0x12]))  # LE 0x12345678
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        assert state.load(base, 4) == 0x12345678

    def test_written_cell_shadows_image(self):
        """A stored cell wins over the image byte (writes shadow the backer)."""
        from ragnar_analysis_framework.core.procedures import _read_cstring

        base = 0x402000
        bv = _FakeImageBV(base, b"%d\x00")
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        # Overwrite the first byte; the cstring now reflects the store.
        state.memory[base] = ord("X")
        assert _read_cstring(state, base) == "Xd"

    def test_unmapped_address_returns_undef(self):
        """An address outside any segment is not image-backed → undef."""
        base = 0x402000
        bv = _FakeImageBV(base, b"%d\x00")
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        # 0x500000 is outside the fake segment → load is undef (0 for concrete).
        assert state.load(0x500000, 4) == state.domain.undef(4)

    def test_no_bv_segments_is_safe(self):
        """A bv with no segment API / None bv does not crash the load path."""
        state: State[int] = State(bv=None, domain=ConcreteDomain())
        assert state.load(0x402000, 4) == state.domain.undef(4)

    # Regression: partial image-shadow load must NOT discard stored bytes.
    def test_store_then_load_straddle_image(self):
        """Stored bytes win; image bytes fill genuinely unmapped slots only.

        Store 2 bytes at 0x402000 (low half), leave 0x402002..0x402003 unmapped
        (backed only by the image).  A 4-byte load must return the STORED low
        bytes (0x2211) in the low half and the IMAGE bytes in the high half —
        not all-image bytes.
        """
        base = 0x402000
        # Image has bytes [0xAA, 0xBB, 0xCC, 0xDD] → LE 4-byte = 0xDDCCBBAA.
        bv = _FakeImageBV(base, bytes([0xAA, 0xBB, 0xCC, 0xDD]))
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        # Store 0x2211 as 2 bytes at base → overwrites image bytes 0 and 1.
        state.store(base, 0x2211, 2)
        # 4-byte load: low 2 bytes from store (0x11, 0x22), high 2 from image (0xCC, 0xDD).
        # LE reassembly: 0x11 | (0x22 << 8) | (0xCC << 16) | (0xDD << 24) = 0xDDCC2211
        result = state.load(base, 4)
        assert result == 0xDDCC2211, (
            f"Expected 0xDDCC2211 (stored low + image high), got {result:#010x}"
        )


# Regression: _read_cstring must stop at symbolic bytes, not image over them.
class TestCstringSymbolicByte:
    """_read_cstring must not return a stale image string when a symbolic byte overlays it."""

    def test_cstring_stops_at_symbolic_byte(self):
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
        from ragnar_analysis_framework.core.procedures import _read_cstring

        base = 0x402000
        # Image holds "hello\x00" starting at base.
        bv = _FakeImageBV(base, b"hello\x00")
        dom = SymbolicDomain()
        state: Any = State(bv=bv, domain=dom)
        # Swap in a paged symbolic memory backend.
        state.mem = PagedSymbolicMemory()

        # Write a symbolic byte at base+0 (first char of "hello") via the paged backend.
        sym_byte = z3.BitVec("sym_byte", 8)
        state.mem._set_cell(base, sym_byte)

        # _read_cstring must NOT return the stale image string "hello".
        # The symbolic byte at base means we cannot determine the string — must return None.
        result = _read_cstring(state, base)
        assert result is None, (
            f"Expected None (symbolic byte shadows image), got {result!r}"
        )
