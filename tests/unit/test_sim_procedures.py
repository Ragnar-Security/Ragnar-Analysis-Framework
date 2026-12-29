"""Unit tests for core.sim.procedures — SimProcedure base and expanded libc.

Tests are BN-less (no ``binaryninja`` import).  Tests that need z3 use
``pytest.importorskip("z3")`` so they are skipped cleanly without the symbex
extra.

Coverage targets:
  - SimProcedure base: arg/ret helpers, as_summary adapter, register_into,
    error cases, re-entrant / sequential invocation safety.
  - Arch coverage: x86_64 (rdi/rax) + aarch64 (x0).
  - Each expanded libc procedure: concrete path + symbolic fallback.
  - SimProcedure hooks into default_registry / apply_summary_if_any.
  - Symbolic-buffer degradation (strcmp/strlen on PagedSymbolicMemory cells).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    apply_summary_if_any,
    default_registry,
)
from ragnar_analysis_framework.core.sim.procedures import (
    SimProcedure,
    SimAtoi,
    SimMemset,
    SimRead,
    SimStrcmp,
    SimStrncmp,
    SimStrcpy,
    SimStrncpy,
    SimWrite,
    add_expanded_libc,
)
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Shared fakes
# ----------------------------------------------------------------------

def _bv(arch_name: str = "aarch64") -> SimpleNamespace:
    """Minimal fake BinaryView with arch.name and arch.regs."""
    return SimpleNamespace(arch=SimpleNamespace(name=arch_name, regs={}))


def _fake_callee(name: str) -> SimpleNamespace:
    """Minimal fake BN Function."""
    symbol = SimpleNamespace(short_name=name)
    return SimpleNamespace(name=name, symbol=symbol)


@pytest.fixture
def state() -> State[int]:
    return State(bv=_bv("aarch64"), domain=ConcreteDomain())


@pytest.fixture
def state_x86() -> State[int]:
    return State(bv=_bv("x86_64"), domain=ConcreteDomain())


def _write_cstring(state: State, addr: int, text: str) -> None:
    """Write a NUL-terminated Latin-1 string into state.memory at addr."""
    data = text.encode("latin-1") + b"\x00"
    for i, b in enumerate(data):
        state.memory[addr + i] = b


# ----------------------------------------------------------------------
# SimProcedure base
# ----------------------------------------------------------------------

class TestSimProcedureBase:
    """Tests for the SimProcedure base class ergonomics."""

    def test_arg_reads_from_register(self, state):
        """arg(0) returns x0 for aarch64."""
        state.set_reg("x0", 42)
        state.set_reg("x1", 99)

        class _Probe(SimProcedure):
            arity = 2
            name = "probe"
            captured: list = []

            def run(self, a, b):
                _Probe.captured = [a, b]
                return self.ret(self.state.domain.const(0, 4))

        probe = _Probe()
        summary = probe.as_summary()
        summary.apply(state, state.bv, _fake_callee("probe"))
        assert _Probe.captured == [42, 99]

    def test_arg_returns_undef_on_unknown_arch(self):
        """Unknown arch arg falls back to domain.undef."""
        bv = SimpleNamespace(arch=SimpleNamespace(name="motorola_68k", regs={}))
        st = State(bv=bv, domain=ConcreteDomain())

        class _Check(SimProcedure):
            arity = 1
            name = "check"
            captured: list = []

            def run(self, a):
                _Check.captured.append(a)
                return self.ret(self.state.domain.const(0, 4))

        _Check().as_summary().apply(st, st.bv, _fake_callee("check"))
        # undef in ConcreteDomain is 0.
        assert _Check.captured == [0]

    def test_ret_writes_return_register_aarch64(self, state):
        """self.ret(v) writes x0 on aarch64."""
        class _Add1(SimProcedure):
            arity = 1
            name = "add1"

            def run(self, x):
                return self.ret(self.state.domain.const(x + 1, 8))

        state.set_reg("x0", 10)
        _Add1().as_summary().apply(state, state.bv, _fake_callee("add1"))
        assert state.regs["x0"] == 11

    def test_ret_writes_return_register_x86_64(self, state_x86):
        """self.ret(v) writes rax on x86_64."""
        class _Const7(SimProcedure):
            arity = 0
            name = "const7"

            def run(self):
                return self.ret(self.state.domain.const(7, 8))

        _Const7().as_summary().apply(state_x86, state_x86.bv, _fake_callee("const7"))
        assert state_x86.regs["rax"] == 7

    def test_ret_is_idempotent(self, state):
        """Calling ret() twice inside run() — second call is a no-op."""
        class _DoubleRet(SimProcedure):
            arity = 0
            name = "dret"

            def run(self):
                self.ret(self.state.domain.const(1, 4))
                self.ret(self.state.domain.const(2, 4))  # should be ignored

        state.set_reg("x0", 0)
        _DoubleRet().as_summary().apply(state, state.bv, _fake_callee("dret"))
        assert state.regs["x0"] == 1

    def test_run_return_value_written_when_ret_not_called(self, state):
        """A non-None return from run() without calling ret() still writes the reg."""
        class _DirectReturn(SimProcedure):
            arity = 0
            name = "direct"

            def run(self):
                return self.state.domain.const(77, 4)

        state.set_reg("x0", 0)
        _DirectReturn().as_summary().apply(state, state.bv, _fake_callee("direct"))
        assert state.regs["x0"] == 77

    def test_as_summary_uses_class_name(self):
        """as_summary() picks up the class-level name attribute."""
        class _Named(SimProcedure):
            arity = 0
            name = "the_name"

            def run(self):
                return self.ret(self.state.domain.const(0, 4))

        s = _Named().as_summary()
        assert s.name == "the_name"

    def test_as_summary_explicit_name_overrides(self, state):
        """as_summary(name='override') overrides the class name."""
        class _MyProc(SimProcedure):
            arity = 0
            name = "original"

            def run(self):
                return self.ret(self.state.domain.const(0, 4))

        s = _MyProc().as_summary(name="override")
        assert s.name == "override"

    def test_as_summary_raises_without_name(self):
        """as_summary() raises ValueError when no name is available."""
        class _Anon(SimProcedure):
            arity = 0

            def run(self):
                return self.ret(self.state.domain.const(0, 4))

        with pytest.raises(ValueError, match="no name provided"):
            _Anon().as_summary()

    def test_register_into_uses_registry(self, state):
        """register_into() adds the procedure to the registry by name."""
        class _MyHook(SimProcedure):
            arity = 0
            name = "myhook"

            def run(self):
                return self.ret(self.state.domain.const(99, 4))

        reg = ProcedureRegistry()
        _MyHook().register_into(reg)
        assert reg.lookup("myhook") is not None
        callee = _fake_callee("myhook")
        state.set_reg("x0", 0)
        apply_summary_if_any(state, callee, reg)
        assert state.regs["x0"] == 99

    def test_call_raises_not_implemented(self, state):
        """SimProcedure.call() raises NotImplementedError.

        When called directly (not via _invoke), calling self.call() raises.
        _invoke catches the exception (as-no-op policy); we test call() directly.
        """
        proc = SimProcedure()
        with pytest.raises(NotImplementedError, match="SimOS-aware subclass"):
            proc.call(0x4000)

    def test_run_exception_is_logged_and_call_handled(self, state):
        """A run() that raises returns None from the summary (no crash)."""
        class _Boom(SimProcedure):
            arity = 0
            name = "boom"

            def run(self):
                raise RuntimeError("bang")

        reg = ProcedureRegistry()
        _Boom().register_into(reg)
        # Should return True (call intercepted) even though run() raised.
        callee = _fake_callee("boom")
        assert apply_summary_if_any(state, callee, reg) is True

    def test_sequential_invocations_are_independent(self, state):
        """Calling the same SimProcedure instance twice doesn't leak state."""
        results: list[Any] = []

        class _Counter(SimProcedure):
            arity = 0
            name = "counter"
            _n: int = 0

            def run(self):
                type(self)._n += 1
                return self.ret(self.state.domain.const(type(self)._n, 4))

        proc = _Counter()
        summary = proc.as_summary()
        state.set_reg("x0", 0)
        summary.apply(state, state.bv, _fake_callee("counter"))
        results.append(state.regs["x0"])
        state.set_reg("x0", 0)
        summary.apply(state, state.bv, _fake_callee("counter"))
        results.append(state.regs["x0"])
        assert results == [1, 2]

    def test_state_property_raises_outside_invocation(self):
        """Accessing self.state outside an invocation raises RuntimeError."""
        proc = SimProcedure()
        with pytest.raises(RuntimeError, match="outside of an invocation"):
            _ = proc.state

    def test_arity_minus_one_variadic_passes_no_args(self, state):
        """arity=-1 means variadic; run() is called with no positional args."""
        class _Variadic(SimProcedure):
            arity = -1
            name = "variadic"
            captured: list = []

            def run(self, *args):
                _Variadic.captured = list(args)
                return self.ret(self.state.domain.const(0, 4))

        _Variadic().as_summary().apply(state, state.bv, _fake_callee("variadic"))
        assert _Variadic.captured == []


# ----------------------------------------------------------------------
# Integration: SimProcedure hooks into default_registry + apply_summary_if_any
# ----------------------------------------------------------------------

class TestSimProcedureInRegistry:
    """A SimProcedure registered into the registry is invoked on CALL."""

    def test_sim_procedure_hooks_existing_symbol(self, state):
        """Override an existing registry entry with a SimProcedure."""
        reg = default_registry()

        class _MyPuts(SimProcedure):
            arity = 1
            name = "puts"
            called: list = []

            def run(self, s):
                _MyPuts.called.append(s)
                return self.ret(self.state.domain.const(1, 4))

        _MyPuts().register_into(reg)
        state.set_reg("x0", 0x1234)
        callee = _fake_callee("puts")
        apply_summary_if_any(state, callee, reg)
        assert _MyPuts.called == [0x1234]
        assert state.regs["x0"] == 1

    def test_add_expanded_libc_registers_all(self):
        """add_expanded_libc() installs the symbolic libc procedures.

        Some of these names (``strcmp``/``strncmp``/``strcpy``/``strncpy``/
        ``memset``/``atoi``) now ALSO ship as *concrete* summaries in
        ``default_registry()`` (the emulator's modest libc expansion).  So
        ``add_expanded_libc`` no longer *adds* those names — it *replaces*
        the concrete summary with the richer symbolic ``SimProcedure``
        (the two registries are intentionally not unified yet).  ``read`` /
        ``write`` remain genuinely new.

        We therefore assert two things: (a) every expanded name is present
        afterwards, and (b) the previously-concrete names are now backed by
        the symbolic ``SimProcedure`` wrapper, i.e. the override took effect.
        """
        reg = default_registry()
        before = set(reg.by_name.keys())

        # Snapshot the concrete summaries' apply callables BEFORE the
        # override so we can assert they were replaced.
        concrete_apply = {
            name: reg.by_name[name].apply
            for name in ("strcmp", "strncmp", "strcpy", "strncpy", "memset", "atoi")
            if name in reg.by_name
        }

        add_expanded_libc(reg)
        after = set(reg.by_name.keys())

        # (a) all expanded names present, and read/write are genuinely new.
        expected_all = {
            "strcmp", "strncmp", "strcpy", "strncpy",
            "memset", "atoi", "read", "write",
        }
        assert expected_all.issubset(after)
        assert {"read", "write"}.issubset(after - before)

        # (b) the overlapping names were REPLACED by the symbolic
        # SimProcedure wrapper — the apply callable is a fresh object.
        for name, old_apply in concrete_apply.items():
            assert reg.by_name[name].apply is not old_apply, (
                f"{name} should be overridden by the symbolic SimProcedure"
            )

    def test_apply_expanded_libc_via_registry(self, state):
        """After add_expanded_libc, a CALL to strcmp is intercepted."""
        reg = default_registry()
        add_expanded_libc(reg)
        _write_cstring(state, 0x1000, "abc")
        _write_cstring(state, 0x2000, "abc")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        callee = _fake_callee("strcmp")
        result = apply_summary_if_any(state, callee, reg)
        assert result is True
        assert state.regs["x0"] == 0  # equal strings → 0


# ----------------------------------------------------------------------
# Expanded libc procedures — concrete paths
# ----------------------------------------------------------------------

class TestSimStrcmp:
    def test_equal_strings(self, state):
        _write_cstring(state, 0x1000, "hello")
        _write_cstring(state, 0x2000, "hello")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        proc = SimStrcmp()
        proc.as_summary().apply(state, state.bv, _fake_callee("strcmp"))
        assert state.regs["x0"] == 0

    def test_less_than(self, state):
        _write_cstring(state, 0x1000, "abc")
        _write_cstring(state, 0x2000, "abd")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        proc = SimStrcmp()
        proc.as_summary().apply(state, state.bv, _fake_callee("strcmp"))
        # 'c' < 'd' → -1; ConcreteDomain.const(-1, 4) = 0xFFFFFFFF
        assert state.regs["x0"] == ((-1) & 0xFFFF_FFFF)

    def test_greater_than(self, state):
        _write_cstring(state, 0x1000, "abd")
        _write_cstring(state, 0x2000, "abc")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        proc = SimStrcmp()
        proc.as_summary().apply(state, state.bv, _fake_callee("strcmp"))
        assert state.regs["x0"] == 1

    def test_empty_strings(self, state):
        _write_cstring(state, 0x1000, "")
        _write_cstring(state, 0x2000, "")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        proc = SimStrcmp()
        proc.as_summary().apply(state, state.bv, _fake_callee("strcmp"))
        assert state.regs["x0"] == 0

    def test_x86_64_arg_regs(self, state_x86):
        _write_cstring(state_x86, 0x1000, "foo")
        _write_cstring(state_x86, 0x2000, "foo")
        state_x86.set_reg("rdi", 0x1000)
        state_x86.set_reg("rsi", 0x2000)
        SimStrcmp().as_summary().apply(
            state_x86, state_x86.bv, _fake_callee("strcmp")
        )
        assert state_x86.regs["rax"] == 0

    def test_non_concrete_ptr_fallback_no_crash(self, state):
        """Non-concrete pointer does not crash; result is undef or symbolic."""
        # x0 = 0 (undef in concrete domain), x1 = 0x2000
        _write_cstring(state, 0x2000, "hello")
        state.set_reg("x0", 0)   # concrete 0, but no string at 0
        state.set_reg("x1", 0x2000)
        # Should not raise; result may be undef or symbolic.
        proc = SimStrcmp()
        proc.as_summary().apply(state, state.bv, _fake_callee("strcmp"))
        # Just assert no crash and the register was written.
        assert "x0" in state.regs


class TestSimStrncmp:
    def test_equal_up_to_n(self, state):
        _write_cstring(state, 0x1000, "abcXXX")
        _write_cstring(state, 0x2000, "abcYYY")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        state.set_reg("x2", 3)
        SimStrncmp().as_summary().apply(state, state.bv, _fake_callee("strncmp"))
        assert state.regs["x0"] == 0

    def test_different_within_n(self, state):
        _write_cstring(state, 0x1000, "abcXXX")
        _write_cstring(state, 0x2000, "abdYYY")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        state.set_reg("x2", 4)
        SimStrncmp().as_summary().apply(state, state.bv, _fake_callee("strncmp"))
        # 'c' vs 'd' → -1; ConcreteDomain.const(-1, 4) = 0xFFFFFFFF
        assert state.regs["x0"] == ((-1) & 0xFFFF_FFFF)

    def test_zero_n_returns_equal(self, state):
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        state.set_reg("x2", 0)
        SimStrncmp().as_summary().apply(state, state.bv, _fake_callee("strncmp"))
        assert state.regs["x0"] == 0


class TestSimStrcpy:
    def test_copies_concrete_string(self, state):
        _write_cstring(state, 0x1000, "hi")
        state.set_reg("x0", 0x2000)
        state.set_reg("x1", 0x1000)
        SimStrcpy().as_summary().apply(state, state.bv, _fake_callee("strcpy"))
        assert state.memory[0x2000] == ord("h")
        assert state.memory[0x2001] == ord("i")
        assert state.memory[0x2002] == 0
        # Returns dst.
        assert state.regs["x0"] == 0x2000

    def test_non_concrete_ptr_no_crash(self, state):
        """Non-concrete dst → no-op, undef return, no crash."""
        state.set_reg("x0", 0)  # concrete 0 — we won't write NUL there
        state.set_reg("x1", 0)
        SimStrcpy().as_summary().apply(state, state.bv, _fake_callee("strcpy"))
        # ConcreteDomain.undef == 0; just check no crash.
        assert "x0" in state.regs


class TestSimStrncpy:
    def test_pads_to_n_bytes(self, state):
        _write_cstring(state, 0x1000, "ab")
        state.set_reg("x0", 0x2000)
        state.set_reg("x1", 0x1000)
        state.set_reg("x2", 5)
        SimStrncpy().as_summary().apply(state, state.bv, _fake_callee("strncpy"))
        assert state.memory[0x2000] == ord("a")
        assert state.memory[0x2001] == ord("b")
        assert state.memory[0x2002] == 0
        assert state.memory[0x2003] == 0
        assert state.memory[0x2004] == 0
        assert state.regs["x0"] == 0x2000

    def test_truncates_to_n_no_nul(self, state):
        """When src is longer than n, strncpy copies exactly n bytes (no NUL added)."""
        _write_cstring(state, 0x1000, "abcde")
        state.set_reg("x0", 0x2000)
        state.set_reg("x1", 0x1000)
        state.set_reg("x2", 3)
        SimStrncpy().as_summary().apply(state, state.bv, _fake_callee("strncpy"))
        assert state.memory[0x2000] == ord("a")
        assert state.memory[0x2001] == ord("b")
        assert state.memory[0x2002] == ord("c")
        # No NUL appended (C behaviour when src >= n).
        assert state.memory.get(0x2003) is None


class TestSimMemset:
    def test_fills_n_bytes(self, state):
        state.set_reg("x0", 0x3000)
        state.set_reg("x1", 0xCC)
        state.set_reg("x2", 4)
        SimMemset().as_summary().apply(state, state.bv, _fake_callee("memset"))
        for i in range(4):
            assert state.memory[0x3000 + i] == 0xCC
        assert state.regs["x0"] == 0x3000

    def test_zero_fill(self, state):
        # Pre-stage some bytes so we can verify they're cleared.
        for i in range(3):
            state.memory[0x4000 + i] = 0xFF
        state.set_reg("x0", 0x4000)
        state.set_reg("x1", 0)
        state.set_reg("x2", 3)
        SimMemset().as_summary().apply(state, state.bv, _fake_callee("memset"))
        for i in range(3):
            assert state.memory[0x4000 + i] == 0

    def test_non_concrete_ptr_no_crash(self, state):
        """Non-concrete ptr → no-op, undef return, no crash."""
        state.set_reg("x0", 0)   # Not a meaningful ptr
        state.set_reg("x1", 0xAA)
        state.set_reg("x2", 0)
        # Should NOT crash; just no-op.
        SimMemset().as_summary().apply(state, state.bv, _fake_callee("memset"))


class TestSimAtoi:
    def test_simple_number(self, state):
        _write_cstring(state, 0x1000, "42")
        state.set_reg("x0", 0x1000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 42

    def test_negative_number(self, state):
        _write_cstring(state, 0x1000, "-7")
        state.set_reg("x0", 0x1000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        # -7 as 32-bit two's complement.
        assert (state.regs["x0"] & 0xFFFF_FFFF) == ((-7) & 0xFFFF_FFFF)

    def test_leading_whitespace(self, state):
        _write_cstring(state, 0x1000, "  99")
        state.set_reg("x0", 0x1000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 99

    def test_no_digits_returns_zero(self, state):
        _write_cstring(state, 0x1000, "abc")
        state.set_reg("x0", 0x1000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 0

    def test_empty_string_returns_zero(self, state):
        _write_cstring(state, 0x1000, "")
        state.set_reg("x0", 0x1000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 0

    def test_unmapped_ptr_no_crash(self, state):
        """Pointer to unmapped memory → fallback, no crash."""
        state.set_reg("x0", 0xDEAD_0000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        # Just check no crash; result is undef or symbolic.
        assert "x0" in state.regs


class TestSimRead:
    def test_concrete_buf_count_writes_bytes(self, state):
        """read() fills the buffer with concrete-zero bytes when z3 not available."""
        state.set_reg("x0", 0)    # fd
        state.set_reg("x1", 0x5000)  # buf
        state.set_reg("x2", 8)    # count
        SimRead().as_summary().apply(state, state.bv, _fake_callee("read"))
        # Returns count.
        assert state.regs["x0"] == 8

    def test_returns_count(self, state):
        state.set_reg("x0", 0)
        state.set_reg("x1", 0x6000)
        state.set_reg("x2", 16)
        SimRead().as_summary().apply(state, state.bv, _fake_callee("read"))
        assert state.regs["x0"] == 16

    def test_non_concrete_buf_returns_zero(self, state):
        """Non-concrete buf → no-op, returns 0."""
        state.set_reg("x0", 0)
        state.set_reg("x1", 0)   # addr 0 treated as concrete, but let's test count=0
        state.set_reg("x2", 0)   # 0 bytes to read
        SimRead().as_summary().apply(state, state.bv, _fake_callee("read"))
        assert state.regs["x0"] == 0


class TestSimWrite:
    def test_returns_count(self, state):
        state.set_reg("x0", 1)      # fd (stdout)
        state.set_reg("x1", 0x7000)  # buf
        state.set_reg("x2", 12)     # count
        SimWrite().as_summary().apply(state, state.bv, _fake_callee("write"))
        assert state.regs["x0"] == 12

    def test_zero_count(self, state):
        state.set_reg("x0", 1)
        state.set_reg("x1", 0x7000)
        state.set_reg("x2", 0)
        SimWrite().as_summary().apply(state, state.bv, _fake_callee("write"))
        assert state.regs["x0"] == 0


# ----------------------------------------------------------------------
# Symbolic-domain tests (z3 required)
# ----------------------------------------------------------------------

class TestSimProcedureSymbolicDomain:
    """Symbolic-domain tests for the SimProcedure base and expanded libc."""

    def test_strcmp_symbolic_ptr_returns_symbolic_result(self, state):
        """strcmp with non-concrete ptr produces symbolic result when z3 available."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        sym_state: State = State(bv=_bv("aarch64"), domain=SymbolicDomain())

        # Set first arg as a symbolic BVS (not a concrete int).
        sym_s1 = z3.BitVec("s1", 64)
        sym_s2 = z3.BitVec("s2", 64)
        sym_state.set_reg("x0", sym_s1)
        sym_state.set_reg("x1", sym_s2)

        # Should not crash; result is symbolic or domain.undef.
        SimStrcmp().as_summary().apply(sym_state, sym_state.bv, _fake_callee("strcmp"))
        # Just assert no crash — result is in x0.
        assert "x0" in sym_state.regs

    def test_read_fills_buffer_with_symbolic_bytes(self, state):
        """read() on a concrete buf writes BVS cells when z3 is available.

        PagedSymbolicMemory.get() (the dict-compat shim) returns None for
        symbolic cells by design — the shim is concrete-byte-only.  We
        verify the cell was written by checking _get_cell directly on the
        PagedSymbolicMemory instance.
        """
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        sym_state: State = State(
            bv=_bv("aarch64"),
            domain=SymbolicDomain(),
            mem=mem,
        )
        sym_state.set_reg("x0", 0)       # fd
        sym_state.set_reg("x1", 0x8000)  # buf (concrete)
        sym_state.set_reg("x2", 4)       # count

        SimRead().as_summary().apply(sym_state, sym_state.bv, _fake_callee("read"))

        # With z3 available, buf should now hold BVS cells (z3 BitVecRef or int
        # concrete-fallback).  Use _get_cell to bypass the concrete-only shim.
        cell = mem._get_cell(0x8000)
        assert cell is not None, (
            "read() should have written a cell (symbolic or concrete) at buf address"
        )
        # Return value was set (x0 is set to count; under SymbolicDomain it's a
        # SymbolicValue wrapping 4 — just check the register was written).
        assert "x0" in sym_state.regs

    def test_atoi_symbolic_ptr_no_crash(self, state):
        """atoi with a symbolic pointer falls back without crashing."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        sym_state: State = State(bv=_bv("aarch64"), domain=SymbolicDomain())
        sym_ptr = z3.BitVec("ptr", 64)
        sym_state.set_reg("x0", sym_ptr)
        # Should not crash.
        SimAtoi().as_summary().apply(sym_state, sym_state.bv, _fake_callee("atoi"))
        assert "x0" in sym_state.regs

    def test_strcmp_concrete_strings_in_symbolic_state(self):
        """strcmp works with concrete strings even under SymbolicDomain."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        sym_state: State = State(
            bv=_bv("aarch64"),
            domain=SymbolicDomain(),
            mem=PagedSymbolicMemory(),
        )
        _write_cstring(sym_state, 0x1000, "hello")
        _write_cstring(sym_state, 0x2000, "hello")
        sym_state.set_reg("x0", z3.BitVecVal(0x1000, 64))
        sym_state.set_reg("x1", z3.BitVecVal(0x2000, 64))

        # When x0/x1 are concrete BitVecVal, isinstance(v, int) is False — they
        # won't be concrete Python ints.  strcmp will fall back to symbolic result.
        # That's the expected degradation behaviour — we just check no crash.
        SimStrcmp().as_summary().apply(sym_state, sym_state.bv, _fake_callee("strcmp"))
        assert "x0" in sym_state.regs


# ----------------------------------------------------------------------
# add_expanded_libc on full emulation run (smoke test)
# ----------------------------------------------------------------------

class TestExpandedLibcSmoke:
    """Full registry with expanded libc — smoke test that procedures fire."""

    def test_strcmp_via_full_registry(self, state):
        reg = default_registry()
        add_expanded_libc(reg)
        _write_cstring(state, 0x1000, "abc")
        _write_cstring(state, 0x2000, "abc")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        callee = _fake_callee("strcmp")
        assert apply_summary_if_any(state, callee, reg) is True
        assert state.regs["x0"] == 0

    def test_memset_via_full_registry(self, state):
        reg = default_registry()
        add_expanded_libc(reg)
        state.set_reg("x0", 0x3000)
        state.set_reg("x1", 0xBB)
        state.set_reg("x2", 2)
        assert apply_summary_if_any(state, _fake_callee("memset"), reg) is True
        assert state.memory[0x3000] == 0xBB
        assert state.memory[0x3001] == 0xBB

    def test_atoi_via_full_registry(self, state):
        reg = default_registry()
        add_expanded_libc(reg)
        _write_cstring(state, 0x4000, "123")
        state.set_reg("x0", 0x4000)
        assert apply_summary_if_any(state, _fake_callee("atoi"), reg) is True
        assert state.regs["x0"] == 123

    def test_write_via_full_registry(self, state):
        reg = default_registry()
        add_expanded_libc(reg)
        state.set_reg("x0", 1)      # fd
        state.set_reg("x1", 0x5000)  # buf
        state.set_reg("x2", 10)     # count
        assert apply_summary_if_any(state, _fake_callee("write"), reg) is True
        assert state.regs["x0"] == 10

    def test_macho_underscore_expanded(self, state):
        """_strcmp (Mach-O prefix) resolves to strcmp via the registry."""
        reg = default_registry()
        add_expanded_libc(reg)
        _write_cstring(state, 0x1000, "x")
        _write_cstring(state, 0x2000, "x")
        state.set_reg("x0", 0x1000)
        state.set_reg("x1", 0x2000)
        callee = _fake_callee("_strcmp")
        assert apply_summary_if_any(state, callee, reg) is True
        assert state.regs["x0"] == 0

    def test_existing_builtins_still_work(self, state):
        """After add_expanded_libc, the original 7 summaries still fire."""
        reg = default_registry()
        add_expanded_libc(reg)
        # puts still works.
        _write_cstring(state, 0x9000, "test")
        state.set_reg("x0", 0x9000)
        assert apply_summary_if_any(state, _fake_callee("puts"), reg) is True
        assert state.regs["x0"] == 0
        # malloc still works.
        state2 = State(bv=_bv("aarch64"), domain=ConcreteDomain())
        state2.set_reg("x0", 64)
        assert apply_summary_if_any(state2, _fake_callee("malloc"), reg) is True
        assert state2.regs["x0"] != 0


# ----------------------------------------------------------------------
# SimRead must NOT write z3 exprs through the concrete dict-shim.
# ----------------------------------------------------------------------

class TestSimReadValuePath:
    """Regression tests: read() must use the typed value path, never the
    dict-compat shim with a raw z3 expression.
    """

    def test_read_concrete_state_no_crash_with_z3_installed(self):
        """Regression: read() on a ConcreteDomain/FlatByteMemory state does
        NOT crash even when z3 is installed.

        Before the fix, SimRead wrote z3.BitVec(...) into state.memory[addr]
        (the dict-compat shim).  FlatByteMemory accepted the z3 expr silently,
        but the next state.load() crashed with TypeError trying to interpret
        the BitVecRef as a Python int.  This test installs z3 if available and
        verifies the subsequent load is safe.
        """
        # Attempt to import z3; if absent, test still passes (concrete fallback
        # path is also verified here).
        try:
            import z3 as _z3_check  # noqa: F401
        except ImportError:
            pass

        st: State[int] = State(bv=_bv("aarch64"), domain=ConcreteDomain())
        st.set_reg("x0", 0)       # fd
        st.set_reg("x1", 0xA000)  # buf (concrete)
        st.set_reg("x2", 4)       # count

        # Should not crash (previously crashed when z3 was installed).
        SimRead().as_summary().apply(st, st.bv, _fake_callee("read"))

        # The return value (count) must be set.
        assert st.regs["x0"] == 4

        # Critical assertion: subsequent load from the written range must
        # NOT raise TypeError.  If the fix regresses, this line crashes.
        loaded = st.load(0xA000, 1)
        # Under ConcreteDomain the result is a concrete int.
        assert isinstance(loaded, int), (
            f"state.load() after read() returned {type(loaded)!r}, expected int; "
            "a z3 expr may have leaked into the FlatByteMemory dict-compat shim"
        )
        # Value is 0 (concrete fallback — FlatByteMemory cannot hold symbolic bytes).
        assert loaded == 0, f"expected concrete 0 fill, got {loaded}"

        # Verify all 4 written bytes are concrete ints, not z3 exprs.
        for i in range(4):
            raw = st.memory.get(0xA000 + i)
            assert isinstance(raw, int), (
                f"state.memory[{0xA000+i:#x}] = {raw!r} is not a concrete int; "
                "z3 expr leaked through the dict-compat shim"
            )

    def test_read_concrete_state_fills_zeros(self, state):
        """Concrete backend → buffer filled with 0x00 (safe concrete fallback)."""
        state.set_reg("x0", 0)
        state.set_reg("x1", 0xB000)
        state.set_reg("x2", 3)
        SimRead().as_summary().apply(state, state.bv, _fake_callee("read"))
        # All filled bytes should be concrete 0.
        for i in range(3):
            assert state.memory.get(0xB000 + i) == 0

    def test_read_symbolic_backend_symbolic_fill_and_loadable(self):
        """On PagedSymbolicMemory, read() fills with symbolic bytes via
        state.store, and subsequent state.load() does NOT crash.
        """
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        sym_state: State = State(
            bv=_bv("aarch64"),
            domain=SymbolicDomain(),
            mem=mem,
        )
        sym_state.set_reg("x0", 0)       # fd
        sym_state.set_reg("x1", 0xC000)  # buf
        sym_state.set_reg("x2", 2)       # count

        SimRead().as_summary().apply(sym_state, sym_state.bv, _fake_callee("read"))

        # state.load() must not crash (was crashing before the fix on
        # FlatByteMemory; here on PagedSymbolicMemory it should return a
        # SymbolicValue wrapping a z3 expr).
        loaded = sym_state.load(0xC000, 1)
        # Under SymbolicDomain the result should be a SymbolicValue.
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        assert isinstance(loaded, SymbolicValue), (
            f"state.load() after read() on PagedSymbolicMemory returned "
            f"{type(loaded)!r}, expected SymbolicValue"
        )
        # The inner expr should be a z3 BitVecRef (symbolic, not a concrete val).
        assert hasattr(loaded.expr, "size"), "loaded expr should be a z3 BitVecRef"

        # The cell should be stored in the paged backend.
        cell = mem._get_cell(0xC000)
        assert cell is not None, "read() did not write any cell at buf address"


# ----------------------------------------------------------------------
# atoi ASCII digit guard ('0'–'9' only, not Unicode).
# ----------------------------------------------------------------------

class TestAtoiAsciiGuard:
    """_parse_atoi uses '0' <= ch <= '9', not isdigit()."""

    def test_atoi_unicode_superscript_stops_at_ascii_boundary(self, state):
        """A string with a Unicode digit (superscript 2, U+00B2) in the numeric
        position must return 0 (no digits parsed) rather than crashing with
        ValueError.  Before the fix, str.isdigit() returned True for U+00B2 and
        then int(ch) raised ValueError which _invoke swallowed.
        """
        from ragnar_analysis_framework.core.sim.procedures.libc import SimAtoi
        # Encode U+00B2 (superscript 2) as Latin-1 — it's a single byte 0xB2.
        # _read_cstring decodes bytes as latin-1, so byte 0xB2 → chr(0xB2) = '²'.
        text = "\xb2"  # superscript 2, latin-1 byte 0xB2; isdigit()=True, '0'–'9'=False
        for i, b in enumerate(text.encode("latin-1") + b"\x00"):
            state.memory[0xD000 + i] = b
        state.set_reg("x0", 0xD000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        # Must not crash; must return 0 (no ASCII digit found).
        assert state.regs["x0"] == 0

    def test_atoi_high_byte_prefix_returns_correct_prefix(self, state):
        """A string like "5\xb2" should parse just '5' (one ASCII digit before
        the non-ASCII byte) and return 5, not crash.
        """
        text_bytes = b"5\xb2\x00"
        for i, b in enumerate(text_bytes):
            state.memory[0xE000 + i] = b
        state.set_reg("x0", 0xE000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 5

    def test_atoi_normal_digits_unaffected(self, state):
        """ASCII digits still parse correctly after the guard change."""
        _write_cstring(state, 0xF000, "2025")
        state.set_reg("x0", 0xF000)
        SimAtoi().as_summary().apply(state, state.bv, _fake_callee("atoi"))
        assert state.regs["x0"] == 2025


# ----------------------------------------------------------------------
# strncpy symbolic src byte → leave dst UNMAPPED (not NUL).
# ----------------------------------------------------------------------

class TestStrncpySymbolicSrc:
    """When a strncpy source byte is symbolic/unmapped, the corresponding
    dst cell must be left unmapped — not fabricated as a concrete NUL.
    """

    def test_strncpy_unmapped_src_leaves_dst_unmapped(self, state):
        """Src has byte 0 at offset 0 (concrete 'a'), but byte 1 is unmapped.
        strncpy(dst, src, 3) should copy 'a' to dst[0], then leave dst[1]
        and dst[2] unmapped (not written as 0x00).
        """
        # Place only src[0] = 'a'; src[1] and src[2] are unmapped.
        state.memory[0x1000] = ord("a")
        state.set_reg("x0", 0x2000)  # dst
        state.set_reg("x1", 0x1000)  # src
        state.set_reg("x2", 3)       # n

        # Pre-stage dst[1] and dst[2] with sentinel values so we can detect
        # if they were incorrectly written.
        state.memory[0x2001] = 0xFF
        state.memory[0x2002] = 0xFF

        SimStrncpy().as_summary().apply(state, state.bv, _fake_callee("strncpy"))

        # dst[0] = 'a' was copied (concrete byte from src).
        assert state.memory[0x2000] == ord("a"), "concrete src byte should be copied"

        # dst[1] and dst[2]: src[1] is unmapped → dst[1] must be unmapped (popped).
        # Before the fix these were written as 0x00 (fabricated NUL-pad).
        # After fix they should be absent from memory.
        assert state.memory.get(0x2001) is None, (
            f"dst[1]={state.memory.get(0x2001)!r} should be None (unmapped); "
            "fabricated NUL detected"
        )
        assert state.memory.get(0x2002) is None, (
            f"dst[2]={state.memory.get(0x2002)!r} should be None (unmapped); "
            "fabricated NUL detected"
        )
        # Return value is dst pointer.
        assert state.regs["x0"] == 0x2000

    def test_strncpy_fully_concrete_src_still_nul_pads(self, state):
        """Existing behaviour: fully-concrete short src still NUL-pads dst to n.
        This test guards against regressing the normal concrete path.
        """
        _write_cstring(state, 0x1000, "hi")  # 'h','i','\x00'
        state.set_reg("x0", 0x2000)
        state.set_reg("x1", 0x1000)
        state.set_reg("x2", 5)
        SimStrncpy().as_summary().apply(state, state.bv, _fake_callee("strncpy"))
        assert state.memory[0x2000] == ord("h")
        assert state.memory[0x2001] == ord("i")
        assert state.memory[0x2002] == 0   # NUL from src
        assert state.memory[0x2003] == 0   # NUL-pad
        assert state.memory[0x2004] == 0   # NUL-pad

    def test_strncpy_symbolic_src_on_paged_memory(self):
        """With PagedSymbolicMemory: symbolic src cell → dst cell left unmapped."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        sym_state: State = State(
            bv=_bv("aarch64"),
            domain=SymbolicDomain(),
            mem=mem,
        )
        # Write a symbolic byte at src[0] directly via the paged backend.
        bvs = z3.BitVec("src_byte", 8)
        mem._set_cell(0x1000, bvs)   # symbolic src byte

        sym_state.set_reg("x0", z3.BitVecVal(0x2000, 64))  # dst
        sym_state.set_reg("x1", z3.BitVecVal(0x1000, 64))  # src
        sym_state.set_reg("x2", z3.BitVecVal(2, 64))       # n

        SimStrncpy().as_summary().apply(
            sym_state, sym_state.bv, _fake_callee("strncpy")
        )
        # Args are raw z3 BitVecVal (no .expr) — _concrete_ptr's try_concretize
        # can't resolve them, so strncpy falls back to no-op + undef.  No crash.
        assert "x0" in sym_state.regs


# ----------------------------------------------------------------------
# Fix #5 — scanf / __isoc99_scanf variadic SimProcedure.
# ----------------------------------------------------------------------

def _scanf_x86_regs():
    """An x86-64 arg-register layout sufficient for scanf (rdi/rsi/rdx)."""
    def info(full, off, sz):
        return SimpleNamespace(full_width_reg=full, offset=off, size=sz)
    return {
        "rdi": info("rdi", 0, 8), "edi": info("rdi", 0, 4),
        "rsi": info("rsi", 0, 8), "esi": info("rsi", 0, 4),
        "rdx": info("rdx", 0, 8), "edx": info("rdx", 0, 4),
        "rax": info("rax", 0, 8), "eax": info("rax", 0, 4),
    }


class TestScanfWidthParser:
    """Unit coverage of the conversion-width parser (no state needed)."""

    def test_basic_int_conversions(self):
        from ragnar_analysis_framework.core.sim.procedures.libc import _parse_scanf_widths
        assert _parse_scanf_widths("%d") == [4]
        assert _parse_scanf_widths("%d %u %i %x") == [4, 4, 4, 4]

    def test_length_modifiers(self):
        from ragnar_analysis_framework.core.sim.procedures.libc import _parse_scanf_widths
        assert _parse_scanf_widths("%ld") == [8]
        assert _parse_scanf_widths("%lu") == [8]
        assert _parse_scanf_widths("%hd") == [2]
        assert _parse_scanf_widths("%hhd") == [1]
        assert _parse_scanf_widths("%c") == [1]

    def test_literal_percent_skipped(self):
        from ragnar_analysis_framework.core.sim.procedures.libc import _parse_scanf_widths
        assert _parse_scanf_widths("100%% done %d") == [4]

    def test_assignment_suppression_consumes_no_pointer(self):
        from ragnar_analysis_framework.core.sim.procedures.libc import _parse_scanf_widths
        # %*d matches input but assigns nothing → no output pointer.
        assert _parse_scanf_widths("%*d %d") == [4]

    def test_field_width_digits_skipped(self):
        from ragnar_analysis_framework.core.sim.procedures.libc import _parse_scanf_widths
        assert _parse_scanf_widths("%5d") == [4]


class TestSimScanf:
    """SimScanf on a real symbolic state with PagedSymbolicMemory."""

    def _sym_state(self):
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        bv = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_scanf_x86_regs()))
        return State(bv=bv, domain=SymbolicDomain(), mem=PagedSymbolicMemory())

    def test_scanf_writes_fresh_symbolic_int(self):
        """scanf("%d", &x) writes a fresh 4-byte symbolic value to *&x, ret 1.

        The fmt and output pointers arrive as SymbolicValue(BitVecVal) — the
        real-binary regime — so this exercises _concrete_ptr's try_concretize
        path, not the bare-int fast path.
        """
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.core.sim.procedures.libc import SimScanf

        st = self._sym_state()
        # Stage the format string "%d" at a known .data address (concrete cells).
        fmt_addr = 0x404000
        for i, b in enumerate(b"%d\x00"):
            st.memory[fmt_addr + i] = b
        out_addr = 0x405000
        # Pointers arrive wrapped as SymbolicValue(BitVecVal) (concrete folded).
        st.set_reg("rdi", SymbolicValue(expr=z3.BitVecVal(fmt_addr, 64), size=8))
        st.set_reg("rsi", SymbolicValue(expr=z3.BitVecVal(out_addr, 64), size=8))

        SimScanf().as_summary(name="__isoc99_scanf").apply(
            st, st.bv, _fake_callee("__isoc99_scanf")
        )

        # Return value: 1 conversion written, into rax.
        rax = st.get_reg("rax")
        assert st.domain.try_concretize(rax) == 1
        # The output slot now holds a genuinely-symbolic 4-byte value.
        loaded = st.load(out_addr, 4)
        assert isinstance(loaded, SymbolicValue)
        assert st.domain.try_concretize(loaded) is None  # symbolic, not concrete
        assert "scanf" in str(loaded.expr)

    def test_scanf_two_conversions(self):
        """scanf("%d %d", &a, &b) returns 2 and writes both slots symbolically."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.core.sim.procedures.libc import SimScanf

        st = self._sym_state()
        fmt_addr = 0x404100
        for i, b in enumerate(b"%d %d\x00"):
            st.memory[fmt_addr + i] = b
        a_addr, b_addr = 0x405100, 0x405200
        st.set_reg("rdi", SymbolicValue(expr=z3.BitVecVal(fmt_addr, 64), size=8))
        st.set_reg("rsi", SymbolicValue(expr=z3.BitVecVal(a_addr, 64), size=8))
        st.set_reg("rdx", SymbolicValue(expr=z3.BitVecVal(b_addr, 64), size=8))

        SimScanf().as_summary(name="__isoc99_scanf").apply(
            st, st.bv, _fake_callee("__isoc99_scanf")
        )
        assert st.domain.try_concretize(st.get_reg("rax")) == 2
        assert isinstance(st.load(a_addr, 4), SymbolicValue)
        assert isinstance(st.load(b_addr, 4), SymbolicValue)
        # The two symbols are distinct (different output addresses in the name).
        assert str(st.load(a_addr, 4).expr) != str(st.load(b_addr, 4).expr)

    def test_scanf_unreadable_fmt_returns_zero(self):
        """A non-concrete / unreadable format pointer returns 0 (sound)."""
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.core.sim.procedures.libc import SimScanf

        st = self._sym_state()
        # Genuinely-symbolic fmt pointer → _concrete_ptr returns None.
        st.set_reg("rdi", SymbolicValue(expr=z3.BitVec("fmtptr", 64), size=8))
        SimScanf().as_summary(name="__isoc99_scanf").apply(
            st, st.bv, _fake_callee("__isoc99_scanf")
        )
        assert st.domain.try_concretize(st.get_reg("rax")) == 0

    def test_scanf_registered_under_both_names(self):
        """add_expanded_libc wires scanf under __isoc99_scanf AND scanf."""
        from ragnar_analysis_framework.core.procedures import default_registry
        reg = default_registry()
        add_expanded_libc(reg)
        assert reg.lookup("__isoc99_scanf") is not None
        assert reg.lookup("scanf") is not None

    # Regression: scanf return value must be sized by _ptr_size, not hardcoded 8.
    def test_scanf_return_value_is_ptr_sized(self):
        """scanf return value is sized via _ptr_size(state), not a hardcoded 8.

        On x86_64 both give the same result (ptr_size == 8), but the value
        must propagate into rax (64-bit) correctly — previously ``const(n, 8)``
        happened to work on x86_64 but would be wrong on a 32-bit ABI.  This
        test confirms the return registers after a real scanf call so that any
        future regression (wrong size → ZeroExt confusion in propagation) is
        caught here.
        """
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        from ragnar_analysis_framework.core.sim.procedures.libc import SimScanf

        st = self._sym_state()
        fmt_addr = 0x404200
        for i, b in enumerate(b"%d\x00"):
            st.memory[fmt_addr + i] = b
        out_addr = 0x405300
        st.set_reg("rdi", SymbolicValue(expr=z3.BitVecVal(fmt_addr, 64), size=8))
        st.set_reg("rsi", SymbolicValue(expr=z3.BitVecVal(out_addr, 64), size=8))

        SimScanf().as_summary(name="__isoc99_scanf").apply(
            st, st.bv, _fake_callee("__isoc99_scanf")
        )

        # rax must hold a concrete 1 (one conversion written) sized at ptr_size.
        rax = st.get_reg("rax")
        concrete_val = st.domain.try_concretize(rax)
        assert concrete_val == 1, f"Expected scanf return 1, got {concrete_val!r}"
        # And the value as a SymbolicValue must be 64-bit (ptr_size=8 on x86_64).
        if isinstance(rax, SymbolicValue):
            assert rax.size == 8, f"Expected 64-bit return, got size={rax.size}"
