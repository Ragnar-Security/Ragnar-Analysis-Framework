"""Unit tests for `core.il_adapter.mlil.MLILAdapter`.

These tests use the same fake-instruction pattern as
`test_llil_adapter.py`: each "instruction" is a `SimpleNamespace` whose
`operation.name` matches an `MLIL_*` opcode, and a "function" is a
list of fake instructions the adapter subscripts directly.

MLIL is meaningfully simpler than LLIL for our purposes — there is no
sub-register width propagation to verify (MLIL_SET_VAR is a plain
write), no PUSH/POP, and no ADC/SBB. We focus on the bits MLIL adds
relative to LLIL (MUL, shifts, sign/zero extends, division) plus an
explicit anti-regression check on CMP_NE vs CMP_E (mirroring the LLIL
adapter's regression test).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _var(name: str, size: int = 8) -> SimpleNamespace:
    """Mimic BN's `Variable` shape for MLIL_VAR / MLIL_SET_VAR."""
    return SimpleNamespace(name=name, size=size)


def _bv() -> SimpleNamespace:
    """Minimal BV-shaped fake. MLIL doesn't need an arch.regs table for
    propagation (there is none), but State needs `bv` to look up
    fallback register sizes on uninitialized reads."""
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))


@pytest.fixture
def state() -> State[int]:
    return State(bv=_bv(), domain=ConcreteDomain())


@pytest.fixture
def adapter() -> MLILAdapter[int]:
    return MLILAdapter()


def _fn(instructions: list) -> list:
    """Function = list of fake instructions; adapter subscripts directly."""
    return instructions


# ----------------------------------------------------------------------
# Value-producing opcodes
# ----------------------------------------------------------------------
class TestEvalValueOps:
    def test_const(self, state, adapter):
        inst = _make_inst("MLIL_CONST", constant=0x42, size=4)
        assert adapter._eval(state, inst) == 0x42

    def test_const_ptr(self, state, adapter):
        inst = _make_inst("MLIL_CONST_PTR", constant=0xDEAD, size=8)
        assert adapter._eval(state, inst) == 0xDEAD

    def test_var_reads_state(self, state, adapter):
        # MLIL named variables are frame-scoped; the adapter reads
        # them via get_scoped_reg, so seed via the matching scoped accessor.
        state.set_scoped_reg("var_4", 0xCAFE)
        inst = _make_inst("MLIL_VAR", src=_var("var_4"), size=8)
        assert adapter._eval(state, inst) == 0xCAFE

    def test_var_unknown_returns_domain_undef(self, state, adapter):
        inst = _make_inst("MLIL_VAR", src=_var("var_unknown"), size=8)
        # ConcreteDomain.undef == 0
        assert adapter._eval(state, inst) == 0

    def test_add_recurses(self, state, adapter):
        lhs = _make_inst("MLIL_CONST", constant=3, size=4)
        rhs = _make_inst("MLIL_CONST", constant=4, size=4)
        inst = _make_inst("MLIL_ADD", operands=[lhs, rhs], size=4)
        assert adapter._eval(state, inst) == 7

    def test_sub(self, state, adapter):
        lhs = _make_inst("MLIL_CONST", constant=10, size=4)
        rhs = _make_inst("MLIL_CONST", constant=3, size=4)
        inst = _make_inst("MLIL_SUB", operands=[lhs, rhs], size=4)
        assert adapter._eval(state, inst) == 7

    def test_mul(self, state, adapter):
        # MLIL exposes MUL natively (LLIL didn't); verify the wiring.
        lhs = _make_inst("MLIL_CONST", constant=6, size=4)
        rhs = _make_inst("MLIL_CONST", constant=7, size=4)
        inst = _make_inst("MLIL_MUL", operands=[lhs, rhs], size=4)
        assert adapter._eval(state, inst) == 42

    def test_and_or_xor(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=0b1100, size=4)
        b = _make_inst("MLIL_CONST", constant=0b1010, size=4)
        assert adapter._eval(
            state, _make_inst("MLIL_AND", operands=[a, b], size=4)
        ) == 0b1000
        assert adapter._eval(
            state, _make_inst("MLIL_OR", operands=[a, b], size=4)
        ) == 0b1110
        assert adapter._eval(
            state, _make_inst("MLIL_XOR", operands=[a, b], size=4)
        ) == 0b0110

    def test_load_reads_state_memory(self, state, adapter):
        state.store(0x1000, 0xABCD, 4)
        addr = _make_inst("MLIL_CONST_PTR", constant=0x1000, size=8)
        inst = _make_inst("MLIL_LOAD", src=addr, size=4)
        assert adapter._eval(state, inst) == 0xABCD


class TestShifts:
    """MLIL has LSL / LSR / ASR — LLIL did not surface these to the adapter."""

    def test_lsl(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=1, size=4)
        b = _make_inst("MLIL_CONST", constant=4, size=4)
        inst = _make_inst("MLIL_LSL", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 16

    def test_lsr(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=0xF0, size=4)
        b = _make_inst("MLIL_CONST", constant=4, size=4)
        inst = _make_inst("MLIL_LSR", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 0x0F

    def test_asr_negative_sign_extends(self, state, adapter):
        # 0xFFFFFFFF is -1 signed at 4 bytes; ASR by 1 should stay -1.
        a = _make_inst("MLIL_CONST", constant=0xFFFFFFFF, size=4)
        b = _make_inst("MLIL_CONST", constant=1, size=4)
        inst = _make_inst("MLIL_ASR", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 0xFFFFFFFF


class TestDivision:
    def test_divu(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=100, size=4)
        b = _make_inst("MLIL_CONST", constant=7, size=4)
        inst = _make_inst("MLIL_DIVU", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 14

    def test_divs_negative(self, state, adapter):
        # -10 / 3 == -3 (truncated toward zero, C99). -10 at 4 bytes
        # is 0xFFFFFFF6.
        a = _make_inst("MLIL_CONST", constant=0xFFFFFFF6, size=4)
        b = _make_inst("MLIL_CONST", constant=3, size=4)
        inst = _make_inst("MLIL_DIVS", operands=[a, b], size=4)
        # -3 as a 4-byte unsigned: 0xFFFFFFFD.
        assert adapter._eval(state, inst) == 0xFFFFFFFD

    def test_modu(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=100, size=4)
        b = _make_inst("MLIL_CONST", constant=7, size=4)
        inst = _make_inst("MLIL_MODU", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 2

    def test_mods_negative(self, state, adapter):
        # -10 % 3 == -1 (C99 sign-of-dividend). -1 as 4-byte unsigned:
        # 0xFFFFFFFF.
        a = _make_inst("MLIL_CONST", constant=0xFFFFFFF6, size=4)
        b = _make_inst("MLIL_CONST", constant=3, size=4)
        inst = _make_inst("MLIL_MODS", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 0xFFFFFFFF

    def test_divu_by_zero_returns_undef(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=100, size=4)
        b = _make_inst("MLIL_CONST", constant=0, size=4)
        inst = _make_inst("MLIL_DIVU", operands=[a, b], size=4)
        assert adapter._eval(state, inst) == 0  # undef -> 0 in ConcreteDomain


class TestUnary:
    def test_neg(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=5, size=4)
        inst = _make_inst("MLIL_NEG", operands=[a], size=4)
        # -5 as a 4-byte unsigned: 0xFFFFFFFB.
        assert adapter._eval(state, inst) == 0xFFFFFFFB

    def test_not(self, state, adapter):
        a = _make_inst("MLIL_CONST", constant=0x0F, size=4)
        inst = _make_inst("MLIL_NOT", operands=[a], size=4)
        assert adapter._eval(state, inst) == 0xFFFFFFF0


class TestWidthConversions:
    def test_sx_negative(self, state, adapter):
        # Sign-extend 0xFF (a single byte) to 4 bytes; should yield
        # 0xFFFFFFFF (since the high bit is set).
        src = _make_inst("MLIL_CONST", constant=0xFF, size=1)
        # The MLIL_SX instruction's `inst.src.size` is the source width;
        # `inst.size` is the dest width.
        src.size = 1
        inst = _make_inst("MLIL_SX", src=src, size=4)
        assert adapter._eval(state, inst) == 0xFFFFFFFF

    def test_sx_positive(self, state, adapter):
        # Sign-extend 0x7F (positive byte) to 4 bytes; stays 0x7F.
        src = _make_inst("MLIL_CONST", constant=0x7F, size=1)
        src.size = 1
        inst = _make_inst("MLIL_SX", src=src, size=4)
        assert adapter._eval(state, inst) == 0x7F

    def test_zx_zero_extends(self, state, adapter):
        # Zero-extend 0xFF (a byte) to 4 bytes; should yield 0x000000FF.
        src = _make_inst("MLIL_CONST", constant=0xFF, size=1)
        src.size = 1
        inst = _make_inst("MLIL_ZX", src=src, size=4)
        assert adapter._eval(state, inst) == 0xFF


# ----------------------------------------------------------------------
# Comparisons — including the CMP_NE bug-fix anti-regression check
# ----------------------------------------------------------------------
class TestComparisons:
    def _cmp(self, adapter, state, op_name, a, b, size=4):
        lhs = _make_inst("MLIL_CONST", constant=a, size=size)
        rhs = _make_inst("MLIL_CONST", constant=b, size=size)
        return adapter._eval(
            state, _make_inst(op_name, operands=[lhs, rhs], size=size)
        )

    def test_cmp_e_true(self, state, adapter):
        assert self._cmp(adapter, state, "MLIL_CMP_E", 5, 5) is True

    def test_cmp_e_false(self, state, adapter):
        assert self._cmp(adapter, state, "MLIL_CMP_E", 5, 6) is False

    def test_cmp_ne_is_inverse_of_cmp_e(self, state, adapter):
        # Anti-regression: the legacy LLIL emulator implemented CMP_NE
        # as `==`. The new MLIL adapter must route to `cmp_ne` so the
        # bug doesn't get re-introduced on the MLIL path.
        for a, b in [(0, 0), (1, 2), (-1 & 0xFFFFFFFF, 0xFFFFFFFF)]:
            assert (
                self._cmp(adapter, state, "MLIL_CMP_NE", a, b)
                is not self._cmp(adapter, state, "MLIL_CMP_E", a, b)
            )

    def test_cmp_ne_explicit_true_false(self, state, adapter):
        assert self._cmp(adapter, state, "MLIL_CMP_NE", 5, 5) is False
        assert self._cmp(adapter, state, "MLIL_CMP_NE", 5, 6) is True

    def test_signed_compares(self, state, adapter):
        assert self._cmp(
            adapter, state, "MLIL_CMP_SLT", 0xFFFFFFFF, 1
        ) is True
        assert self._cmp(
            adapter, state, "MLIL_CMP_SGT", 0xFFFFFFFF, 1
        ) is False

    def test_unsigned_compares(self, state, adapter):
        assert self._cmp(adapter, state, "MLIL_CMP_ULT", 1, 2) is True
        assert self._cmp(adapter, state, "MLIL_CMP_UGT", 1, 2) is False
        assert self._cmp(adapter, state, "MLIL_CMP_ULE", 2, 2) is True
        assert self._cmp(adapter, state, "MLIL_CMP_UGE", 2, 2) is True


# ----------------------------------------------------------------------
# Effects
# ----------------------------------------------------------------------
class TestSetVar:
    def test_writes_to_state_regs(self, state, adapter):
        src = _make_inst("MLIL_CONST", constant=0x1234, size=8)
        inst = _make_inst(
            "MLIL_SET_VAR",
            dest=_var("var_4"),
            src=src,
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        # MLIL named vars are frame-scoped: read via the scoped accessor.
        assert state.get_scoped_reg("var_4") == 0x1234
        assert state._scoped_key("var_4") in state.regs

    def test_does_not_propagate_sub_registers(self, state, adapter):
        # MLIL_SET_VAR must NOT trigger LLIL-style sub-register
        # propagation — MLIL hides those semantics. We verify by writing
        # to `rax` (a name that *would* trigger propagation under
        # LLILAdapter on an x86 arch) and confirming `eax` is left
        # untouched even when the arch table knows about it.
        state.bv = SimpleNamespace(
            arch=SimpleNamespace(
                name="x86_64",
                regs={
                    "rax": SimpleNamespace(full_width_reg="rax", offset=0, size=8),
                    "eax": SimpleNamespace(full_width_reg="rax", offset=0, size=4),
                },
            )
        )
        src = _make_inst("MLIL_CONST", constant=0xDEADBEEFCAFEBABE, size=8)
        inst = _make_inst(
            "MLIL_SET_VAR",
            dest=_var("rax"),
            src=src,
            size=8,
        )
        adapter.step(state, _fn([inst]), 0)
        # MLIL `rax` here is a per-function named variable, frame-scoped.
        assert state.get_scoped_reg("rax") == 0xDEADBEEFCAFEBABE
        # Critical: `eax` must NOT have been touched (no sub-register prop).
        assert state._scoped_key("eax") not in state.regs
        assert "eax" not in state.regs

    def test_skips_write_when_rhs_unimplemented(self, state, adapter):
        bogus = _make_inst("MLIL_DOESNOTEXIST", size=8)
        inst = _make_inst(
            "MLIL_SET_VAR",
            dest=_var("var_4"),
            src=bogus,
            size=8,
        )
        adapter.step(state, _fn([inst]), 0)
        assert state._scoped_key("var_4") not in state.regs


class TestStore:
    def test_writes_to_memory(self, state, adapter):
        addr = _make_inst("MLIL_CONST_PTR", constant=0x2000, size=8)
        val = _make_inst("MLIL_CONST", constant=0xCAFE, size=4)
        inst = _make_inst("MLIL_STORE", dest=addr, src=val, size=4)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        assert state.load(0x2000, 4) == 0xCAFE


class TestControlFlow:
    def test_goto_returns_next_index(self, state, adapter):
        inst = _make_inst("MLIL_GOTO", dest=42)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=42)

    def test_if_true_branch(self, state, adapter):
        cond = _make_inst("MLIL_CONST", constant=1, size=4)
        inst = _make_inst("MLIL_IF", condition=cond, true=10, false=20)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=10)

    def test_if_false_branch(self, state, adapter):
        cond = _make_inst("MLIL_CONST", constant=0, size=4)
        inst = _make_inst("MLIL_IF", condition=cond, true=10, false=20)
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(next_index=20)

    def test_if_from_cmp(self, state, adapter):
        lhs = _make_inst("MLIL_CONST", constant=5, size=4)
        rhs = _make_inst("MLIL_CONST", constant=5, size=4)
        cond = _make_inst("MLIL_CMP_E", operands=[lhs, rhs], size=4)
        inst = _make_inst("MLIL_IF", condition=cond, true=10, false=20)
        result = adapter.step(state, _fn([inst]), 0)
        assert result.next_index == 10

    def test_ret(self, state, adapter):
        inst = _make_inst("MLIL_RET")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(is_return=True)

    def test_noret(self, state, adapter):
        inst = _make_inst("MLIL_NORET")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult(is_return=True)

    def test_tailcall_signals_return(self, adapter):
        callee_marker = object()

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs={})

            def get_function_at(self, addr):
                return callee_marker

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst("MLIL_TAILCALL", dest=dest, size=8)
        result = adapter.step(state, _fn([inst]), 0)
        assert result.is_return is True
        assert result.call_target is None


class TestCalls:
    def test_call_with_known_target_blackboxed(self, adapter):
        # MLIL black-boxes un-summarised callees by design — descent is
        # LLIL-only.  A known, un-summarised target resolves (get_function_at
        # returns the callee) but the adapter falls through rather than pushing
        # a frame.  call_target must be None; the call is a no-op at MLIL.
        callee_mlil_marker = object()
        callee = SimpleNamespace(medium_level_il=callee_mlil_marker, name="cl")

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs={})

            def get_function_at(self, addr):
                if addr == 0x4000:
                    return callee
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        # MLIL_CALL carries params and output; the adapter ignores them
        # for now. Include them so a future regression on this
        # behaviour is harder to introduce silently.
        inst = _make_inst(
            "MLIL_CALL",
            dest=dest,
            params=[],
            output=SimpleNamespace(dest=[]),
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        # MLIL black-boxes: no descent into callee (call_target must be None).
        assert result.call_target is None
        assert result.is_return is False
        assert result == StepResult()

    def test_call_with_callee_lacking_mlil_falls_through(self, adapter):
        # Thunks / externs may not have MLIL; the adapter should warn
        # and fall through rather than push an unwalkable frame.
        callee = SimpleNamespace(name="extern_no_il")  # no medium_level_il

        class _BV:
            arch = SimpleNamespace(name="x86_64", regs={})

            def get_function_at(self, addr):
                return callee

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst(
            "MLIL_CALL",
            dest=dest,
            params=[],
            output=SimpleNamespace(dest=[]),
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()

    def test_call_with_unknown_target_falls_through(self, adapter):
        class _BV:
            arch = SimpleNamespace(name="x86_64", regs={})

            def get_function_at(self, addr):
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst(
            "MLIL_CALL",
            dest=dest,
            params=[],
            output=SimpleNamespace(dest=[]),
            size=8,
        )
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()


class TestProcedureInterception:
    """Verify procedure-summary wiring in `visit_mlil_call`.

    Mirrors `test_llil_adapter.TestProcedureInterception`. The MLIL
    adapter has no arch-regs table for its tests (MLIL hides
    sub-register propagation), so we use a minimal `_BV` with an
    aarch64-shaped arch name so the procedure helpers can locate the
    return register (`x0`).
    """

    def _intercepting_setup(self, name_attr: str):
        callee_il = SimpleNamespace(name=f"{name_attr}_mlil")
        callee = SimpleNamespace(name=name_attr, symbol=None, medium_level_il=callee_il)

        class _BV:
            arch = SimpleNamespace(name="aarch64", regs={})

            def get_function_at(self, addr):
                if addr == 0x4000:
                    return callee
                return None

        state = State(bv=_BV(), domain=ConcreteDomain())
        dest = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        inst = _make_inst(
            "MLIL_CALL",
            dest=dest,
            params=[],
            output=[],
            size=8,
        )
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
            return s.domain.const(0x77, 8)

        reg.register(ProcedureSummary("my_lib_fn", 0, summary))
        adapter = MLILAdapter(registry=reg)

        state, inst, callee, callee_il = self._intercepting_setup("my_lib_fn")
        result = adapter.step(state, _fn([inst]), 0)
        assert result.call_target is None
        assert result == StepResult()
        assert applied == [callee]
        # Return value landed in aarch64 return register x0.
        assert state.regs["x0"] == 0x77

    def test_no_matching_summary_falls_back_to_blackbox(self):
        # MLIL black-boxes un-summarised callees — descent is LLIL-only.
        # When no summary matches, MLIL falls through (StepResult()) rather
        # than pushing a frame (call_target).
        from ragnar_analysis_framework.core.procedures import ProcedureRegistry

        adapter = MLILAdapter(registry=ProcedureRegistry())
        state, inst, callee, callee_il = self._intercepting_setup("totally_unknown")
        result = adapter.step(state, _fn([inst]), 0)
        assert result.call_target is None
        assert result == StepResult()

    def test_default_registry_intercepts_libc(self):
        adapter = MLILAdapter()
        state, inst, callee, callee_il = self._intercepting_setup("puts")
        result = adapter.step(state, _fn([inst]), 0)
        assert result.call_target is None
        # puts returns 0 → x0 (aarch64 return reg) was written.
        assert state.regs.get("x0") == 0

    def test_constructor_registry_kwarg_overrides_default(self):
        # An empty registry overrides the default (which has puts).
        # With no matching summary, MLIL black-boxes the callee (falls through).
        from ragnar_analysis_framework.core.procedures import ProcedureRegistry

        adapter = MLILAdapter(registry=ProcedureRegistry())
        state, inst, callee, callee_il = self._intercepting_setup("puts")
        result = adapter.step(state, _fn([inst]), 0)
        # No summary → black-box (not descended).
        assert result.call_target is None
        assert result == StepResult()


class TestUnimplementedOpcode:
    def test_unknown_op_returns_default_step_result(
        self, state, adapter, capsys
    ):
        inst = _make_inst("MLIL_DOES_NOT_EXIST")
        result = adapter.step(state, _fn([inst]), 0)
        assert result == StepResult()
        captured = capsys.readouterr()
        assert "unimplemented opcode" in captured.err


class TestOutOfRangeIndex:
    def test_out_of_range_index_signals_return(self, state, adapter):
        prog = _fn(
            [
                _make_inst("MLIL_RET"),
                _make_inst("MLIL_RET"),
            ]
        )
        result = adapter.step(state, prog, len(prog) + 5)
        assert result == StepResult(is_return=True)


# ----------------------------------------------------------------------
# Engine integration — end-to-end sanity check on the MLIL adapter
# ----------------------------------------------------------------------
class TestEngineIntegration:
    def test_set_var_const_then_return(self, state, adapter):
        from ragnar_analysis_framework.core.engine import Engine

        src = _make_inst("MLIL_CONST", constant=0x99, size=8)
        prog = _fn(
            [
                _make_inst(
                    "MLIL_SET_VAR",
                    dest=_var("var_4"),
                    src=src,
                    size=8,
                ),
                _make_inst("MLIL_RET"),
            ]
        )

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
        # var_4 is a frame-scoped MLIL var; the run starts and ends in
        # the top frame (scope 0), so read it back via the scoped accessor.
        assert state.get_scoped_reg("var_4") == 0x99


# ----------------------------------------------------------------------
# Symbolic-domain store/load: the address-concretization fix (MLIL).
# Parallels TestSymbolicStoreLoad in test_llil_adapter.py.
# ----------------------------------------------------------------------
@pytest.mark.skipif(
    importlib.util.find_spec("z3") is None,
    reason="z3-solver not installed (symbex extra)",
)
class TestSymbolicStoreLoad:
    def _setup(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        return State(bv=_bv(), domain=SymbolicDomain()), MLILAdapter()

    def _concrete_symbolic_addr_inst(self, base: int, offset: int):
        lhs = _make_inst("MLIL_CONST_PTR", constant=base, size=8)
        rhs = _make_inst("MLIL_CONST", constant=offset, size=8)
        return _make_inst("MLIL_SUB", operands=[lhs, rhs], size=8)

    def test_store_then_load_concrete_symbolic_address_roundtrips(self):
        import z3

        state, adapter = self._setup()
        addr = self._concrete_symbolic_addr_inst(0x7FFF_F000, 0x18)
        val = _make_inst("MLIL_CONST", constant=0xCAFE, size=4)
        store = _make_inst("MLIL_STORE", dest=addr, src=val, size=4)
        assert adapter.step(state, _fn([store]), 0) == StepResult()
        assert state.memory != {}, "store must have landed in memory"

        load = _make_inst(
            "MLIL_LOAD",
            src=self._concrete_symbolic_addr_inst(0x7FFF_F000, 0x18),
            size=4,
        )
        loaded = adapter._eval(state, load)
        simplified = z3.simplify(loaded.expr)
        assert z3.is_bv_value(simplified)
        assert simplified.as_long() == 0xCAFE

    def test_store_to_genuinely_symbolic_address_noops(self):
        state, adapter = self._setup()
        sym_var = _make_inst("MLIL_VAR", src=_var("idx"), size=8)
        base = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        addr = _make_inst("MLIL_ADD", operands=[base, sym_var], size=8)
        val = _make_inst("MLIL_CONST", constant=0xDEAD, size=4)
        store = _make_inst("MLIL_STORE", dest=addr, src=val, size=4)
        assert adapter.step(state, _fn([store]), 0) == StepResult()
        assert state.memory == {}, "symbolic-address store must no-op"

    def test_load_from_genuinely_symbolic_address_returns_undef(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

        state, adapter = self._setup()
        sym_var = _make_inst("MLIL_VAR", src=_var("idx"), size=8)
        base = _make_inst("MLIL_CONST_PTR", constant=0x4000, size=8)
        addr = _make_inst("MLIL_ADD", operands=[base, sym_var], size=8)
        load = _make_inst("MLIL_LOAD", src=addr, size=4)
        loaded = adapter._eval(state, load)
        assert isinstance(loaded, SymbolicValue)
        assert loaded.size == 4
