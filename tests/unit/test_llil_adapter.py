"""Unit tests for `core.il_adapter.llil.LLILAdapter`.

These tests stand in for BN's `LowLevelILInstruction` with tiny
`SimpleNamespace`-based fakes. The adapter dispatches on
`instruction.operation.name`, so any object whose `operation.name`
matches `LLIL_<OP>` is enough to exercise a visitor.

Register-propagation tests use a fake `bv` exposing a minimal
`arch.regs` dict that mirrors x86-64's `rax`/`eax`/`ax`/`ah`/`al`
layout — enough to verify both the "write full-width updates subs"
and "write sub-register zeroes upper half of 64-bit full-width" cases
without importing `binaryninja`.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.domain.taint import TaintDomain, TaintedValue
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.il_adapter.strict_llil import (
    StrictLLILAdapter,
    UnsupportedILError,
)
from ragnar_analysis_framework.core.procedures import ProcedureRegistry, ProcedureSummary
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    """Build a fake `operation` object whose `.name` matches the LLIL op."""
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    """Build a fake LLIL instruction with the given operation and fields."""
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _make_reg_info(
    full_width: str, offset: int, size: int
) -> SimpleNamespace:
    """Mimic BN's `RegisterInfo` shape."""
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


# An x86-64-shaped arch.regs covering one full-width register plus subs.
_X86_64_RAX_REGS = {
    "rax": _make_reg_info("rax", 0, 8),
    "eax": _make_reg_info("rax", 0, 4),
    "ax":  _make_reg_info("rax", 0, 2),
    "ah":  _make_reg_info("rax", 1, 1),
    "al":  _make_reg_info("rax", 0, 1),
}


def _give_stack(state: State[Any]) -> None:
    arch = state.bv.arch
    arch.regs = {**arch.regs, "rsp": _make_reg_info("rsp", 0, 8)}
    arch.stack_pointer = "rsp"
    arch.address_size = 8
    state.set_reg("rsp", 0x7000)


def _x86_bv() -> SimpleNamespace:
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS))


@pytest.fixture
def state() -> State[int]:
    return State(bv=_x86_bv(), domain=ConcreteDomain())


@pytest.fixture
def adapter() -> LLILAdapter[int]:
    return LLILAdapter()


# Helper: a "function" the adapter can subscript. A list-of-instructions
# is the simplest BN-shaped fake (LLILFunction.__getitem__ accepts int).
def _fn(instructions: list) -> list:
    return instructions


# ----------------------------------------------------------------------
# Value-producing opcodes
# ----------------------------------------------------------------------
class TestEvalValueOps:
    def test_const(self, state, adapter):
        inst = _make_inst("LLIL_CONST", constant=0x42, size=4)
        assert adapter._eval(state, inst) == 0x42

    def test_const_ptr(self, state, adapter):
        inst = _make_inst("LLIL_CONST_PTR", constant=0xDEAD, size=8)
        assert adapter._eval(state, inst) == 0xDEAD

    def test_reg_reads_state(self, state, adapter):
        state.set_reg("rax", 0xCAFE)
        inst = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        assert adapter._eval(state, inst) == 0xCAFE

    def test_reg_unknown_returns_domain_undef(self, state, adapter):
        inst = _make_inst("LLIL_REG", src=SimpleNamespace(name="rbx"), size=8)
        assert adapter._eval(state, inst) == 0  # ConcreteDomain.undef == 0

    def test_add_recurses(self, state, adapter):
        lhs = _make_inst("LLIL_CONST", constant=3, size=4)
        rhs = _make_inst("LLIL_CONST", constant=4, size=4)
        inst = _make_inst("LLIL_ADD", operands=[lhs, rhs], size=4)
        assert adapter._eval(state, inst) == 7

    def test_sub(self, state, adapter):
        lhs = _make_inst("LLIL_CONST", constant=10, size=4)
        rhs = _make_inst("LLIL_CONST", constant=3, size=4)
        inst = _make_inst("LLIL_SUB", operands=[lhs, rhs], size=4)
        assert adapter._eval(state, inst) == 7

    def test_and_or_xor(self, state, adapter):
        a = _make_inst("LLIL_CONST", constant=0b1100, size=4)
        b = _make_inst("LLIL_CONST", constant=0b1010, size=4)
        assert adapter._eval(
            state, _make_inst("LLIL_AND", operands=[a, b], size=4)
        ) == 0b1000
        assert adapter._eval(
            state, _make_inst("LLIL_OR", operands=[a, b], size=4)
        ) == 0b1110
        assert adapter._eval(
            state, _make_inst("LLIL_XOR", operands=[a, b], size=4)
        ) == 0b0110

    def test_load_reads_state_memory(self, state, adapter):
        state.store(0x1000, 0xABCD, 4)
        addr = _make_inst("LLIL_CONST_PTR", constant=0x1000, size=8)
        inst = _make_inst("LLIL_LOAD", src=addr, size=4)
        assert adapter._eval(state, inst) == 0xABCD

    @pytest.mark.parametrize(
        ("op", "carry", "expected"),
        [("ADC", 0, 1), ("ADC", 1, 2), ("SBB", 0, 0xFFFF_FFFD), ("SBB", 1, 0xFFFF_FFFC)],
    )
    def test_adc_sbb_use_the_carry(self, state, adapter, op, carry, expected):
        operands = [
            _make_inst("LLIL_CONST", constant=0xFFFF_FFFF, size=4),
            _make_inst("LLIL_CONST", constant=2, size=4),
            _make_inst("LLIL_CONST", constant=carry, size=1),
        ]
        inst = _make_inst(f"LLIL_{op}", operands=operands, size=4)
        assert adapter._eval(state, inst) == expected


# ----------------------------------------------------------------------
# MUL / shifts / division — LLIL opcode visitors added to mirror MLIL
# (so generic LLIL targets that emit them don't silently fall through to a
# wrong value).
# ----------------------------------------------------------------------
class TestArithExtras:
    def _bin(self, adapter, state, op_name, a, b, size=4):
        lhs = _make_inst("LLIL_CONST", constant=a, size=size)
        rhs = _make_inst("LLIL_CONST", constant=b, size=size)
        return adapter._eval(
            state, _make_inst(op_name, operands=[lhs, rhs], size=size)
        )

    def test_mul(self, state, adapter):
        assert self._bin(adapter, state, "LLIL_MUL", 6, 7) == 42

    def test_lsl(self, state, adapter):
        # 1 << 4 == 16
        assert self._bin(adapter, state, "LLIL_LSL", 1, 4) == 16

    def test_lsr(self, state, adapter):
        # 0xF0 >> 4 == 0x0F (logical)
        assert self._bin(adapter, state, "LLIL_LSR", 0xF0, 4) == 0x0F

    def test_asr_sign_propagates(self, state, adapter):
        # 0xFFFFFFFF (-1 as int32) >> 1 (arithmetic) stays 0xFFFFFFFF.
        assert self._bin(adapter, state, "LLIL_ASR", 0xFFFFFFFF, 1) == 0xFFFFFFFF

    def test_divu(self, state, adapter):
        assert self._bin(adapter, state, "LLIL_DIVU", 100, 7) == 14

    def test_divs_negative(self, state, adapter):
        # -10 / 3 == -3 (truncate toward zero) → 0xFFFFFFFD as int32.
        assert self._bin(adapter, state, "LLIL_DIVS", 0xFFFFFFF6, 3) == 0xFFFFFFFD

    def test_modu(self, state, adapter):
        assert self._bin(adapter, state, "LLIL_MODU", 100, 7) == 2

    def test_mods_negative(self, state, adapter):
        # -10 % 3 == -1 (C truncation semantics) → 0xFFFFFFFF as int32.
        assert self._bin(adapter, state, "LLIL_MODS", 0xFFFFFFF6, 3) == 0xFFFFFFFF

    def test_divu_by_zero_returns_undef(self, state, adapter):
        assert self._bin(adapter, state, "LLIL_DIVU", 100, 0) == 0  # undef -> 0


# ----------------------------------------------------------------------
# Width conversions — SX (sign-extend) / ZX (zero-extend)
# ----------------------------------------------------------------------
class TestWidthConversions:
    def test_sx_negative(self, state, adapter):
        # Sign-extend 0xFF (a byte, high bit set) to 4 bytes → 0xFFFFFFFF.
        src = _make_inst("LLIL_CONST", constant=0xFF, size=1)
        src.size = 1
        inst = _make_inst("LLIL_SX", src=src, size=4)
        assert adapter._eval(state, inst) == 0xFFFFFFFF

    def test_sx_positive(self, state, adapter):
        # Sign-extend 0x7F (positive byte) to 4 bytes → 0x7F unchanged.
        src = _make_inst("LLIL_CONST", constant=0x7F, size=1)
        src.size = 1
        inst = _make_inst("LLIL_SX", src=src, size=4)
        assert adapter._eval(state, inst) == 0x7F

    def test_zx_zero_extends(self, state, adapter):
        # Zero-extend 0xFF (a byte) to 4 bytes → 0x000000FF.
        src = _make_inst("LLIL_CONST", constant=0xFF, size=1)
        src.size = 1
        inst = _make_inst("LLIL_ZX", src=src, size=4)
        assert adapter._eval(state, inst) == 0xFF


# ----------------------------------------------------------------------
# Comparisons — including the CMP_NE bug-fix verification
# ----------------------------------------------------------------------
class TestComparisons:
    def _cmp(self, adapter, state, op_name, a, b, size=4):
        lhs = _make_inst("LLIL_CONST", constant=a, size=size)
        rhs = _make_inst("LLIL_CONST", constant=b, size=size)
        return adapter._eval(
            state, _make_inst(op_name, operands=[lhs, rhs], size=size)
        )

    def test_cmp_e_true(self, state, adapter):
        assert self._cmp(adapter, state, "LLIL_CMP_E", 5, 5) is True

    def test_cmp_e_false(self, state, adapter):
        assert self._cmp(adapter, state, "LLIL_CMP_E", 5, 6) is False

    def test_cmp_ne_is_not_eq(self, state, adapter):
        # Critical regression check: the legacy emulator implemented
        # CMP_NE as `==`. The new adapter must route to the real cmp_ne.
        assert self._cmp(adapter, state, "LLIL_CMP_NE", 5, 5) is False
        assert self._cmp(adapter, state, "LLIL_CMP_NE", 5, 6) is True

    def test_cmp_ne_is_inverse_of_cmp_e(self, state, adapter):
        for a, b in [(0, 0), (1, 2), (-1 & 0xFFFFFFFF, 0xFFFFFFFF)]:
            assert (
                self._cmp(adapter, state, "LLIL_CMP_NE", a, b)
                is not self._cmp(adapter, state, "LLIL_CMP_E", a, b)
            )

    def test_signed_compares(self, state, adapter):
        # 0xFFFFFFFF is -1 signed; 1 is 1.
        assert self._cmp(
            adapter, state, "LLIL_CMP_SLT", 0xFFFFFFFF, 1
        ) is True
        assert self._cmp(
            adapter, state, "LLIL_CMP_SGT", 0xFFFFFFFF, 1
        ) is False

    def test_unsigned_compares(self, state, adapter):
        assert self._cmp(adapter, state, "LLIL_CMP_ULT", 1, 2) is True
        assert self._cmp(adapter, state, "LLIL_CMP_UGT", 1, 2) is False
        assert self._cmp(adapter, state, "LLIL_CMP_ULE", 2, 2) is True
        assert self._cmp(adapter, state, "LLIL_CMP_UGE", 2, 2) is True


# ----------------------------------------------------------------------
# Effects
# ----------------------------------------------------------------------
class TestSetReg:
    def test_writes_register(self, state, adapter):
        src = _make_inst("LLIL_CONST", constant=0x1234, size=8)
        inst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="rax"),
            src=src,
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        assert state.regs["rax"] == 0x1234

    def test_propagates_full_width_to_subs(self, state, adapter):
        src = _make_inst("LLIL_CONST", constant=0xDEADBEEFCAFEBABE, size=8)
        inst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="rax"),
            src=src,
            size=8,
        )
        adapter.step(state, _fn([inst]), 0)
        assert state.regs["rax"] == 0xDEADBEEFCAFEBABE
        assert state.regs["eax"] == 0xCAFEBABE
        assert state.regs["ax"] == 0xBABE
        assert state.regs["al"] == 0xBE
        assert state.regs["ah"] == 0xBA

    def test_propagates_low_byte_into_full_width(self, state, adapter):
        # Seed rax with a known value.
        state.regs["rax"] = 0xDEADBEEFCAFEBABE
        # Write 0x11 to al — only the low byte of rax should change.
        src = _make_inst("LLIL_CONST", constant=0x11, size=1)
        inst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="al"),
            src=src,
            size=1,
        )
        adapter.step(state, _fn([inst]), 0)
        assert state.regs["al"] == 0x11
        assert state.regs["rax"] == 0xDEADBEEFCAFEBA11
        assert state.regs["ax"] == 0xBA11
        assert state.regs["ah"] == 0xBA

    def test_eax_write_zero_extends_rax(self, state, adapter):
        # x86-64 quirk: writing eax zeros upper 32 bits of rax.
        state.regs["rax"] = 0xDEADBEEFCAFEBABE
        src = _make_inst("LLIL_CONST", constant=0x11223344, size=4)
        inst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="eax"),
            src=src,
            size=4,
        )
        adapter.step(state, _fn([inst]), 0)
        assert state.regs["eax"] == 0x11223344
        assert state.regs["rax"] == 0x0000000011223344

    def test_16_bit_write_keeps_the_upper_half_on_i386(self, adapter):
        no_extend = SimpleNamespace(name="NoExtend")
        eax, ax = _make_reg_info("eax", 0, 4), _make_reg_info("eax", 0, 2)
        eax.extend = ax.extend = no_extend
        bv = SimpleNamespace(arch=SimpleNamespace(name="x86", regs={"eax": eax, "ax": ax}))
        state = State(bv=bv, domain=ConcreteDomain())
        state.set_reg("eax", 0x1234_5678)
        state.set_reg("ax", 0x9ABC)
        assert state.regs["eax"] == 0x1234_9ABC

    def test_skips_write_when_rhs_unimplemented(self, state, adapter):
        # An unknown opcode in the rhs evaluates to None and the write
        # should be skipped rather than crash.
        bogus = _make_inst("LLIL_DOESNOTEXIST", size=8)
        inst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="rax"),
            src=bogus,
            size=8,
        )
        adapter.step(state, _fn([inst]), 0)
        assert "rax" not in state.regs


class TestTaintPropagation:
    def test_labels_reach_overlapping_registers(self, adapter):
        domain = TaintDomain()
        state = State(bv=_x86_bv(), domain=domain)
        state.set_reg("rax", TaintedValue(0x1122_3344, labels=frozenset({"input"})))

        assert state.regs["al"] == TaintedValue(0x44, labels=frozenset({"input"}))
        assert state.regs["ah"] == TaintedValue(0x33, labels=frozenset({"input"}))

    def test_a_part_does_not_taint_a_separate_part(self, adapter):
        state = State(bv=_x86_bv(), domain=TaintDomain())
        state.set_reg("ah", TaintedValue(3, labels=frozenset({"input"})))
        assert state.get_reg("al").labels == frozenset()
        assert state.get_reg("rax").labels == {"input"}

    def test_concrete_part_comes_from_a_seeded_register(self, adapter):
        state = State(bv=_x86_bv(), domain=ConcreteDomain(), regs={"rax": 0x1234})
        assert state.get_reg("ah") == 0x12


class TestStore:
    def test_writes_to_memory(self, state, adapter):
        addr = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)
        val = _make_inst("LLIL_CONST", constant=0xCAFE, size=4)
        inst = _make_inst("LLIL_STORE", dest=addr, src=val, size=4)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        assert state.load(0x2000, 4) == 0xCAFE


class TestControlFlow:
    def test_goto_returns_next_index(self, state, adapter):
        inst = _make_inst("LLIL_GOTO", dest=42)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=42)

    def test_if_true_branch(self, state, adapter):
        cond = _make_inst("LLIL_CONST", constant=1, size=4)
        inst = _make_inst(
            "LLIL_IF", condition=cond, true=10, false=20
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=10)

    def test_if_false_branch(self, state, adapter):
        cond = _make_inst("LLIL_CONST", constant=0, size=4)
        inst = _make_inst(
            "LLIL_IF", condition=cond, true=10, false=20
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=20)

    def test_if_from_cmp(self, state, adapter):
        lhs = _make_inst("LLIL_CONST", constant=5, size=4)
        rhs = _make_inst("LLIL_CONST", constant=5, size=4)
        cond = _make_inst("LLIL_CMP_E", operands=[lhs, rhs], size=4)
        inst = _make_inst(
            "LLIL_IF", condition=cond, true=10, false=20
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result.next_index == 10

    def test_ret(self, state, adapter):
        inst = _make_inst("LLIL_RET")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(is_return=True)

    def test_noret(self, state, adapter):
        inst = _make_inst("LLIL_NORET")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(is_return=True)


class TestCalls:
    def test_call_with_known_target_returns_call_target(self, adapter):
        # Adapter forwards the callee's LLIL function, not the raw
        # Function — the engine subscripts whatever it gets as if it
        # were IL, so a bare Function would surface BasicBlocks.
        callee_llil_marker = object()
        callee = SimpleNamespace(low_level_il=callee_llil_marker, name="callee")

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS)

            def get_function_at(self, addr):
                if addr == 0x4000:
                    return callee
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("LLIL_CALL", dest=dest, size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result.call_target is callee_llil_marker
        assert result.is_return is False

    def test_call_with_callee_lacking_llil_falls_through(self, adapter):
        # Thunks / externs may not have LLIL; the adapter should warn
        # and fall through rather than push an unwalkable frame.
        callee = SimpleNamespace(name="extern_no_il")
        # Deliberately no `low_level_il` attribute.

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS)

            def get_function_at(self, addr):
                return callee

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("LLIL_CALL", dest=dest, size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()

    def test_call_with_unknown_target_falls_through(self, adapter):
        class _BV:
            arch = SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS)

            def get_function_at(self, addr):
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("LLIL_CALL", dest=dest, size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()

    def test_tailcall_without_callee_il_returns_and_is_reported(self, adapter):
        callee_marker = object()

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS)

            def get_function_at(self, addr):
                return callee_marker

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("LLIL_TAILCALL", dest=dest, size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result.is_return is True
        assert result.call_target is None
        assert sum(adapter.skipped_calls.values()) == 1


class TestProcedureInterception:
    """Verify the registry wiring in `visit_llil_call`.

    These tests register a custom summary and check that the adapter
    runs it instead of pushing a call frame. We deliberately don't
    rely on the libc default-registry semantics here — those are tested
    in `test_procedures.py`. Inline summaries keep the call wiring
    decoupled from the specific libc-summary implementations.
    """

    def _bv(self):
        from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa
        return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS))

    def _intercepting_setup(self, name_attr: str):
        """Build a state, callee, and call instruction whose target name
        is `name_attr`. Returns `(state, inst, callee, callee_il)`. The
        adapter forwards `callee.low_level_il` to the engine when no
        summary intercepts, so the fake provides one."""
        callee_il = SimpleNamespace(name=f"{name_attr}_llil")
        callee = SimpleNamespace(name=name_attr, symbol=None, low_level_il=callee_il)

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs=_X86_64_RAX_REGS)

            def get_function_at(self, addr):
                if addr == 0x4000:
                    return callee
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("LLIL_CALL", dest=dest, size=8)
        return state, inst, callee, callee_il

    def test_summary_intercepts_call_no_frame_pushed(self):
        from ragnar_analysis_framework.core.procedures import (
            ProcedureRegistry,
            ProcedureSummary,
        )

        reg = ProcedureRegistry()
        applied = []

        def summary(s, bv, c):
            applied.append(c)
            return s.domain.const(0x99, 8)

        reg.register(ProcedureSummary("my_lib_fn", 0, summary))
        adapter = LLILAdapter(registry=reg)

        state, inst, callee, callee_il = self._intercepting_setup("my_lib_fn")
        result = adapter.step(state, _fn([inst]), 0)
        # Critical: NO call frame requested — summary handled it.
        assert result.call_target is None
        assert result == StepResult()
        assert applied == [callee]
        # Summary's return value landed in rax (x86_64 return reg).
        assert state.regs["rax"] == 0x99

    def test_no_matching_summary_falls_back_to_push_frame(self):
        from ragnar_analysis_framework.core.procedures import ProcedureRegistry

        # Empty registry → no name will match; adapter should push the frame.
        adapter = LLILAdapter(registry=ProcedureRegistry())
        state, inst, callee, callee_il = self._intercepting_setup("totally_unknown")
        result = adapter.step(state, _fn([inst]), 0)
        assert result.call_target is callee_il

    def test_default_registry_intercepts_libc(self):
        # No registry override → adapter uses default_registry() which
        # includes puts/printf/malloc/etc.
        adapter = LLILAdapter()
        state, inst, callee, callee_il = self._intercepting_setup("puts")
        result = adapter.step(state, _fn([inst]), 0)
        # puts was intercepted: no frame push, default returned 0 in rax.
        assert result.call_target is None
        assert state.regs.get("rax") == 0

    def test_constructor_registry_kwarg_overrides_default(self):
        from ragnar_analysis_framework.core.procedures import ProcedureRegistry

        # Pass an empty registry → puts should NOT be intercepted now.
        adapter = LLILAdapter(registry=ProcedureRegistry())
        state, inst, callee, callee_il = self._intercepting_setup("puts")
        result = adapter.step(state, _fn([inst]), 0)
        # No interception → adapter asks engine to enter the callee.
        assert result.call_target is callee_il


class TestStackOps:
    # These fixtures' fake bv has no stack-pointer register (`_sp_reg_name`
    # returns None), so PUSH/POP degrade to a safe no-op rather than modelling
    # the stack.  These tests lock that DEGRADATION contract — real push/pop
    # semantics (with an SP reg present) are covered by TestStackMechanics.
    def test_push_noop_when_no_sp_reg(self, state, adapter):
        inst = _make_inst(
            "LLIL_PUSH",
            operands=[_make_inst("LLIL_CONST", constant=0x1234, size=8)],
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()

    def test_pop_noop_when_no_sp_reg(self, state, adapter):
        inst = _make_inst("LLIL_POP", operands=[], size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()


class TestUnimplementedOpcode:
    def test_unknown_op_returns_default_step_result(
        self, state, adapter, capsys
    ):
        inst = _make_inst("LLIL_DOES_NOT_EXIST")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        captured = capsys.readouterr()
        assert "unimplemented opcode" in captured.err


class TestOutOfRangeIndex:
    def test_out_of_range_index_signals_return(self, state, adapter):
        # Function with N=3 instructions; ask for index N+5.
        prog = _fn(
            [
                _make_inst("LLIL_RET"),
                _make_inst("LLIL_RET"),
                _make_inst("LLIL_RET"),
            ]
        )
        result = adapter.step(state, prog, len(prog) + 5)
        assert result == StepResult(is_return=True)


# ----------------------------------------------------------------------
# Engine integration — end-to-end sanity check
# ----------------------------------------------------------------------
class TestEngineIntegration:
    def test_set_reg_const_then_return(self, state, adapter):
        from ragnar_analysis_framework.core.engine import Engine

        src = _make_inst("LLIL_CONST", constant=0x99, size=8)
        prog = _fn(
            [
                _make_inst(
                    "LLIL_SET_REG",
                    dest=SimpleNamespace(name="rax"),
                    src=src,
                    size=8,
                ),
                _make_inst("LLIL_RET"),
            ]
        )

        # The engine's "function" must look like a BN function (with a
        # .name attr for the log message). Wrap our list.
        @dataclass
        class _Fn:
            instructions: list
            name: str = "test"

            def __getitem__(self, i):
                return self.instructions[i]

            def __len__(self):
                return len(self.instructions)

        engine = Engine(state, adapter)
        engine.run_function(_Fn(prog))
        assert state.regs["rax"] == 0x99


# ----------------------------------------------------------------------
# Symbolic-domain store/load: the address-concretization fix.
#
# Under SymbolicDomain the store/load visitors receive a SymbolicValue
# address (even when it wraps a concrete BitVecVal). These tests verify:
#   (c) a store to a concrete-symbolic address then a load-back
#       round-trips the value (no crash, value preserved);
#   (d) a store to a genuinely-symbolic address no-ops without raising,
#       and a load from one returns undef.
# The whole class is gated on z3 being installed.
# ----------------------------------------------------------------------
@pytest.mark.skipif(
    importlib.util.find_spec("z3") is None,
    reason="z3-solver not installed (symbex extra)",
)
class TestSymbolicStoreLoad:
    def _setup(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        state = State(bv=_x86_bv(), domain=SymbolicDomain())
        return state, LLILAdapter()

    def _concrete_symbolic_addr_inst(self, base: int, offset: int):
        """An address sub-expr that simplifies to a concrete BitVecVal.

        `const(base) - const(offset)` is a SymbolicValue whose simplified
        form is a numeral — exactly the seeded-stack-pointer case from
        the demo (rsp/rbp minus a frame offset).
        """
        lhs = _make_inst("LLIL_CONST_PTR", constant=base, size=8)
        rhs = _make_inst("LLIL_CONST", constant=offset, size=8)
        return _make_inst("LLIL_SUB", operands=[lhs, rhs], size=8)

    def test_store_then_load_concrete_symbolic_address_roundtrips(self):
        import z3

        state, adapter = self._setup()
        # Store 0xCAFE to (0x7FFF_F000 - 0x18), a concrete-symbolic addr.
        addr = self._concrete_symbolic_addr_inst(0x7FFF_F000, 0x18)
        val = _make_inst("LLIL_CONST", constant=0xCAFE, size=4)
        store = _make_inst("LLIL_STORE", dest=addr, src=val, size=4)
        result = adapter.step(state, _fn([store]), 0)
        assert result == StepResult()
        # The byte map must actually hold the bytes at the concrete addr.
        assert state.memory != {}, "store must have landed in memory"

        # Load it back through the visitor and confirm the value matches.
        load_addr = self._concrete_symbolic_addr_inst(0x7FFF_F000, 0x18)
        load = _make_inst("LLIL_LOAD", src=load_addr, size=4)
        loaded = adapter._eval(state, load)
        simplified = z3.simplify(loaded.expr)
        assert z3.is_bv_value(simplified)
        assert simplified.as_long() == 0xCAFE

    def test_store_to_genuinely_symbolic_address_noops(self):
        state, adapter = self._setup()
        # A free symbolic index makes the address genuinely symbolic.
        sym_reg = _make_inst("LLIL_REG", src=SimpleNamespace(name="rbx"), size=8)
        base = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        addr = _make_inst("LLIL_ADD", operands=[base, sym_reg], size=8)
        val = _make_inst("LLIL_CONST", constant=0xDEAD, size=4)
        store = _make_inst("LLIL_STORE", dest=addr, src=val, size=4)
        # Must NOT raise; store is a no-op, memory untouched.
        result = adapter.step(state, _fn([store]), 0)
        assert result == StepResult()
        assert state.memory == {}, "symbolic-address store must no-op"

    def test_load_from_genuinely_symbolic_address_returns_undef(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state, adapter = self._setup()
        sym_reg = _make_inst("LLIL_REG", src=SimpleNamespace(name="rbx"), size=8)
        base = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        addr = _make_inst("LLIL_ADD", operands=[base, sym_reg], size=8)
        load = _make_inst("LLIL_LOAD", src=addr, size=4)
        loaded = adapter._eval(state, load)
        # undef is a fresh symbolic BitVec of the requested width — not a
        # crash, not a concrete value.
        assert isinstance(loaded, SymbolicValue)
        assert loaded.size == 4


# ----------------------------------------------------------------------
# Stack mechanics — PUSH / POP (descent-stack round-trip)
#
# Verifies the real push/pop implementation: PUSH decrements the stack
# pointer by one pointer-width and stores the operand at the new [rsp];
# POP loads [rsp] and increments the pointer.  The pair is symmetric so a
# register-preserving callee (`push rbp; …; pop rbp; ret`) round-trips the
# saved register AND leaves rsp net-zero.  These were no-ops before the
# descent-stack fix, which is why LLIL descent into a callee corrupted rbp.
# ----------------------------------------------------------------------

# An x86-64-shaped arch with the stack/frame registers PUSH/POP touch, plus
# the BN fields the SP-name / pointer-width helpers read (stack_pointer,
# address_size).
_X86_64_STACK_REGS = {
    "rsp": _make_reg_info("rsp", 0, 8),
    "rbp": _make_reg_info("rbp", 0, 8),
    "rax": _make_reg_info("rax", 0, 8),
}


def _x86_stack_bv() -> SimpleNamespace:
    return SimpleNamespace(
        arch=SimpleNamespace(
            name="x86_64",
            regs=_X86_64_STACK_REGS,
            stack_pointer="rsp",
            address_size=8,
        )
    )


class TestStackMechanics:
    def _setup(self):
        state = State(bv=_x86_stack_bv(), domain=ConcreteDomain())
        return state, LLILAdapter()

    def test_push_decrements_sp_and_stores(self):
        state, adapter = self._setup()
        state.set_reg("rsp", 0x7FFF_F000_0000)
        operand = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        state.set_reg("rax", 0xCAFEF00D)
        push = _make_inst("LLIL_PUSH", operands=[operand], size=8)
        result = adapter.step(state, _fn([push]), 0)
        assert result == StepResult()
        # SP dropped one pointer-width.
        assert state.get_reg("rsp") == 0x7FFF_EFFF_FFF8
        # Value landed at the new [rsp].
        assert state.load(0x7FFF_EFFF_FFF8, 8) == 0xCAFEF00D

    def test_pop_loads_and_increments_sp_as_effect(self):
        state, adapter = self._setup()
        # Seed a value at [rsp] and pop it as a top-level effect.
        state.set_reg("rsp", 0x7FFF_EFFF_FFF8)
        state.store(0x7FFF_EFFF_FFF8, 0x1234, 8)
        pop = _make_inst("LLIL_POP", size=8)
        result = adapter.step(state, _fn([pop]), 0)
        assert result == StepResult()
        # SP climbed one pointer-width.
        assert state.get_reg("rsp") == 0x7FFF_F000_0000

    def test_pop_returns_value_in_eval_context(self):
        # `rbp = pop` — POP appears as a value sub-expression (index == -1).
        state, adapter = self._setup()
        state.set_reg("rsp", 0x7FFF_EFFF_FFF8)
        state.store(0x7FFF_EFFF_FFF8, 0xDEADBEEF, 8)
        pop = _make_inst("LLIL_POP", size=8)
        value = adapter._eval(state, pop)
        assert value == 0xDEADBEEF
        # The SP increment must fire in the value context too.
        assert state.get_reg("rsp") == 0x7FFF_F000_0000

    def test_push_pop_round_trips_sp_and_value(self):
        # push X; pop -> the popped value equals X and SP is net-zero.
        state, adapter = self._setup()
        base = 0x7FFF_F000_0000
        state.set_reg("rsp", base)
        state.set_reg("rax", 0xABCDEF01)
        operand = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        push = _make_inst("LLIL_PUSH", operands=[operand], size=8)
        pop = _make_inst("LLIL_POP", size=8)
        adapter.step(state, _fn([push]), 0)
        assert state.get_reg("rsp") == base - 8
        popped = adapter._eval(state, pop)
        assert popped == 0xABCDEF01
        assert state.get_reg("rsp") == base  # net-zero delta

    def test_callee_prologue_epilogue_round_trips_rbp(self):
        # Simulate the body of `push rbp; mov rbp,rsp; …; pop rbp; ret`.
        # Seed rbp=KNOWN, rsp=KNOWN; after push rbp / (work) / pop rbp the
        # frame pointer must be restored to KNOWN and rsp back to its
        # pre-call value (net-zero), proving descent round-trips rbp.
        state, adapter = self._setup()
        KNOWN_RBP = 0x7FFF_F000_1000
        SP0 = 0x7FFF_F000_0000
        state.set_reg("rbp", KNOWN_RBP)
        state.set_reg("rsp", SP0)

        rbp_operand = _make_inst("LLIL_REG", src=SimpleNamespace(name="rbp"), size=8)
        push_rbp = _make_inst("LLIL_PUSH", operands=[rbp_operand], size=8)
        adapter.step(state, _fn([push_rbp]), 0)
        # `mov rbp, rsp` — callee establishes its own frame; clobbers rbp.
        state.set_reg("rbp", state.get_reg("rsp"))
        assert state.get_reg("rbp") != KNOWN_RBP  # rbp now corrupted mid-call

        # `pop rbp` (epilogue) — restore the caller's frame pointer.
        pop_rbp = _make_inst("LLIL_POP", size=8)
        restored = adapter._eval(state, pop_rbp)
        state.set_reg("rbp", restored)

        assert state.get_reg("rbp") == KNOWN_RBP, "rbp must round-trip across descent"
        assert state.get_reg("rsp") == SP0, "rsp must return to its pre-call value"

    def test_push_pop_symmetric_on_symbolic_sp(self):
        # With a GENUINELY symbolic SP, PUSH skips the store but still
        # decrements SP; POP must mirror it (advance SP) even though it can't
        # read the slot — otherwise a push/pop pair leaves SP at sp-ptr and
        # silently corrupts stack depth.  Regression test.
        z3 = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import (
            SymbolicDomain,
            SymbolicValue,
        )

        state = State(bv=_x86_stack_bv(), domain=SymbolicDomain())
        sp_sym = SymbolicValue(expr=z3.BitVec("sp_sym", 64), size=8)
        state.set_reg("rsp", sp_sym)

        operand = _make_inst("LLIL_CONST", constant=0x1234, size=8)
        push = _make_inst("LLIL_PUSH", operands=[operand], size=8)
        adapter = LLILAdapter()
        adapter.step(state, _fn([push]), 0)
        # SP decremented symbolically.
        pop = _make_inst("LLIL_POP", size=8)
        adapter._eval(state, pop)  # value context — undef, but SP must advance

        # Net-zero: (sp - ptr) + ptr simplifies back to the original symbol.
        rsp_after = state.get_reg("rsp")
        assert z3.simplify(rsp_after.expr == sp_sym.expr), (
            "push/pop must be SP-symmetric even on a symbolic stack pointer"
        )


class TestStrictLLIL:
    @pytest.mark.parametrize("opcode", ["LLIL_ADC", "LLIL_UNIMPL", "LLIL_SET_REG"])
    def test_unsupported_nested_operation_does_not_write_register(self, state, opcode):
        state.set_reg("rax", 7)
        rhs = _make_inst(opcode, size=8)
        inst = _make_inst("LLIL_SET_REG", dest=SimpleNamespace(name="rax"), src=rhs, size=8)

        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [inst], 0)

        assert exc.value.code == "unsupported_il"
        assert state.get_reg("rax") == 7

    @pytest.mark.parametrize("index", [-1, 1, True])
    def test_invalid_cursor_is_not_a_return(self, state, index):
        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [_make_inst("LLIL_RET")], index)

        assert exc.value.code == "unsupported_il"

    def test_rejects_malformed_untaken_edge(self, state):
        cond = _make_inst("LLIL_CONST", size=1, constant=1)
        branch = _make_inst("LLIL_IF", condition=cond, true=1, false=2)

        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [branch, _make_inst("LLIL_RET")], 0)

        assert exc.value.code == "unsupported_il"

    def test_compares_using_signed_operand_width(self, state):
        lhs = _make_inst("LLIL_CONST", size=4, constant=0x80000000)
        rhs = _make_inst("LLIL_CONST", size=4, constant=0)
        cond = _make_inst("LLIL_CMP_SLT", operands=[lhs, rhs], size=4)
        branch = _make_inst("LLIL_IF", condition=cond, true=1, false=2)
        ret = _make_inst("LLIL_RET")

        assert StrictLLILAdapter().step(state, [branch, ret, ret], 0).next_index == 1

    def test_rejects_comparison_with_conflicting_operand_widths(self, state):
        lhs = _make_inst("LLIL_CONST", size=1, constant=0x80)
        rhs = _make_inst("LLIL_CONST", size=4, constant=0)
        cond = _make_inst("LLIL_CMP_SLT", operands=[lhs, rhs], size=4)
        branch = _make_inst("LLIL_IF", condition=cond, true=1, false=1)

        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [branch, _make_inst("LLIL_RET")], 0)

        assert exc.value.code == "unsupported_il"

    @pytest.mark.parametrize("source", ["register", "memory"])
    @pytest.mark.parametrize("symbolic", [False, True])
    def test_reports_undeclared_reads_even_when_result_is_discarded(self, state, source, symbolic):
        if symbolic:
            pytest.importorskip("z3")
            from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

            state = State(bv=state.bv, domain=SymbolicDomain())
        if source == "register":
            value = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        else:
            addr = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)
            value = _make_inst("LLIL_LOAD", src=addr, size=8)
        zero = _make_inst("LLIL_CONST", size=8, constant=0)
        rhs = _make_inst("LLIL_AND", operands=[value, zero], size=8)
        write = _make_inst("LLIL_SET_REG", dest=SimpleNamespace(name="rax"), src=rhs, size=8)
        adapter = StrictLLILAdapter()
        program = [write, _make_inst("LLIL_RET")]

        assert adapter.step(state, program, 0) == StepResult()
        assert state.domain.try_concretize(state.get_reg("rax")) == 0
        assert [code for code, _ in adapter.notices] == ["undeclared_symbolic_read"]
        assert adapter.step(state, program, 1).is_return
        assert adapter.notices == []

    def test_partial_register_write_reports_undefined_preserved_bits(self, state):
        source = _make_inst("LLIL_CONST", size=1, constant=0x7B)
        write = _make_inst("LLIL_SET_REG", dest=SimpleNamespace(name="al"), src=source, size=1)
        adapter = StrictLLILAdapter()

        adapter.step(state, [write], 0)

        assert state.get_reg("al") == 0x7B
        assert [code for code, _ in adapter.notices] == ["undeclared_symbolic_read"]

    def test_concrete_access_uses_stored_bytes_without_resolver(self, state):
        def resolve(*_args):
            pytest.fail("a concrete address does not need specialization")

        addr = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)
        value = _make_inst("LLIL_CONST", constant=0xCAFE, size=2)
        store = _make_inst("LLIL_STORE", dest=addr, src=value, size=2)
        load = _make_inst("LLIL_LOAD", src=addr, size=2)
        read = _make_inst("LLIL_SET_REG", dest=SimpleNamespace(name="ax"), src=load, size=2)
        state.set_reg("rax", 0x12340000)
        adapter = StrictLLILAdapter(resolve_address=resolve)

        adapter.step(state, [store, read], 0)
        adapter.step(state, [store, read], 1)

        assert state.get_reg("rax") == 0x1234CAFE
        assert adapter.notices == []

    def test_only_successful_symbolic_address_resolution_is_reported(self):
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        state = State(bv=_x86_bv(), domain=SymbolicDomain())
        pointer = state.domain.undef(8)
        state.set_reg("rax", pointer)
        addr = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        value = _make_inst("LLIL_CONST", constant=0xCAFE, size=2)
        store = _make_inst("LLIL_STORE", dest=addr, src=value, size=2)

        def resolve(active_state, address_value):
            assert active_state is state
            assert address_value.expr.eq(pointer.expr)
            return 0x2000

        adapter = StrictLLILAdapter(resolve_address=resolve)
        adapter.step(state, [store], 0)
        assert state.domain.try_concretize(state.load(0x2000, 2)) == 0xCAFE
        assert [code for code, _ in adapter.notices] == ["address_specialized"]

        adapter = StrictLLILAdapter()
        with pytest.raises(UnsupportedILError) as exc:
            adapter.step(state, [store], 0)
        assert exc.value.code == "underconstrained_pointer"
        assert adapter.notices == []

    def test_only_symbolic_mode_forks_and_pending_fork_is_reset(self):
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        state = State(bv=_x86_bv(), domain=SymbolicDomain())
        state.set_reg("rax", state.domain.undef(8))
        cond = _make_inst("LLIL_REG", src=SimpleNamespace(name="rax"), size=8)
        branch = _make_inst("LLIL_IF", condition=cond, true=1, false=2)
        ret = _make_inst("LLIL_RET")
        program = [branch, ret, ret]

        with pytest.raises(UnsupportedILError):
            StrictLLILAdapter().step(state, program, 0)

        adapter = StrictLLILAdapter(symbolic_branches=True)
        assert adapter.step(state, program, 0) == StepResult()
        pred, yes, no = adapter.pending_fork
        assert pred.expr.eq(state.get_reg("rax").expr)
        assert (yes, no) == (1, 2)
        assert adapter.step(state, program, 1).is_return
        assert adapter.pending_fork is None

    def test_return_rejects_unsupported_destination(self, state):
        destination = _make_inst("LLIL_UNIMPL", size=8)
        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [_make_inst("LLIL_RET", dest=destination)], 0)

        assert exc.value.code == "unsupported_il"

    def test_return_pop_reads_saved_slot_and_adjusts_stack(self):
        state = State(bv=_x86_stack_bv(), domain=ConcreteDomain())
        state.push_call(0, return_address=0xCAFE)
        state.set_reg("rsp", 0x2000)
        state.store(0x2000, 0xCAFE, 8)
        pop = _make_inst("LLIL_POP", size=8)
        adapter = StrictLLILAdapter()

        assert adapter.step(state, [_make_inst("LLIL_RET", dest=pop)], 0).is_return
        assert state.get_reg("rsp") == 0x2008
        assert adapter.notices == []

    def test_unresolved_call_does_not_fall_through(self, state):
        target = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)

        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter().step(state, [_make_inst("LLIL_CALL", dest=target)], 0)

        assert exc.value.code == "unresolved_call"

    def test_local_call_descends_and_pushes_the_return_address(self, state):
        callee = SimpleNamespace(name="local", low_level_il=[_make_inst("LLIL_RET")])
        state.bv.get_function_at = lambda addr: callee if addr == 0x2000 else None
        target = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)
        adapter = StrictLLILAdapter()
        _give_stack(state)

        result = adapter.step(state, [_make_inst("LLIL_CALL", dest=target)], 0)

        assert result.call_target is callee.low_level_il
        assert adapter.notices == []
        assert state.regs["rsp"] == 0x6FF8
        assert state.load(0x6FF8, 8) == result.return_address

    def test_opaque_summary_is_reported_without_running_it(self, state):
        def summary(*_args):
            pytest.fail("strict execution must not run opaque summary effects")

        registry = ProcedureRegistry()
        registry.register(ProcedureSummary("hooked", 0, summary))
        state.bv.get_function_at = lambda _addr: SimpleNamespace(name="hooked")
        target = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)

        with pytest.raises(UnsupportedILError) as exc:
            StrictLLILAdapter(registry).step(state, [_make_inst("LLIL_CALL", dest=target)], 0)

        assert exc.value.code == "summary_approximation"

    def test_unexpected_binary_view_failure_propagates(self, state):
        def broken_view(_addr):
            raise IndexError("internal function lookup failed")

        state.bv.get_function_at = broken_view
        target = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)

        with pytest.raises(IndexError, match="internal function lookup failed"):
            StrictLLILAdapter().step(state, [_make_inst("LLIL_CALL", dest=target)], 0)

    def test_unexpected_image_failure_is_not_an_unmapped_read(self, state):
        def broken_read(_addr, _size):
            raise RuntimeError("image read failed")

        state.bv.read = broken_read
        addr = _make_inst("LLIL_CONST_PTR", constant=0x2000, size=8)
        load = _make_inst("LLIL_LOAD", src=addr, size=8)
        write = _make_inst("LLIL_SET_REG", dest=SimpleNamespace(name="rax"), src=load, size=8)
        adapter = StrictLLILAdapter()

        with pytest.raises(RuntimeError, match="image read failed"):
            adapter.step(state, [write], 0)

        assert adapter.notices == []
        assert "rax" not in state.regs
