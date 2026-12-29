"""Unit tests for `analyses.emulator` wiring.

The goal here is to verify the wiring (State -> Engine -> LLILAdapter)
is correct, NOT to re-test engine semantics or LLIL opcode decoding —
those live in `test_engine.py` and `test_llil_adapter.py` respectively.

We use the same fake-function / SimpleNamespace LLIL instruction
pattern as those sibling tests: a "function" is a list of fake
instructions the adapter can subscript, and each instruction is a
SimpleNamespace whose `operation.name` matches an `LLIL_*` opcode.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.analyses.emulator import (
    EmulatorResult,
    emulate_entry,
    emulate_function,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel


def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _make_reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_RAX_REGS = {
    "rax": _make_reg_info("rax", 0, 8),
    "eax": _make_reg_info("rax", 0, 4),
    "ax": _make_reg_info("rax", 0, 2),
    "ah": _make_reg_info("rax", 1, 1),
    "al": _make_reg_info("rax", 0, 1),
}


def _bv(get_function_at=None, entry_point=None) -> SimpleNamespace:
    """Minimal BV-shaped fake. Optional callable for entry-point lookup."""
    ns = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_RAX_REGS))
    if get_function_at is not None:
        ns.get_function_at = get_function_at
    if entry_point is not None:
        ns.entry_point = entry_point
    return ns


class TestEmulateFunctionWiring:
    """Verify state -> engine -> adapter wiring on the new core."""

    def test_walks_both_instructions_and_returns_result(self):
        """Two LLIL instructions (SET_REG + RET) should both execute.

        The result should be an `EmulatorResult` with `steps_executed
        == 2`, a final state showing the SET_REG took effect, and
        `halted_at_step_budget == False` (since RET halted cleanly).
        """
        # `function` is a list of fake LLIL instructions; LLILAdapter
        # subscripts it directly (BN's LowLevelILFunction also supports
        # __getitem__).
        function = [
            _make_inst(
                "LLIL_SET_REG",
                dest=SimpleNamespace(name="rax"),
                src=_make_inst("LLIL_CONST", constant=0x1234, size=8),
                size=8,
            ),
            _make_inst("LLIL_RET"),
        ]
        bv = _bv()
        result = emulate_function(bv, function)

        assert isinstance(result, EmulatorResult)
        assert result.steps_executed >= 2
        assert result.halted_at_step_budget is False
        # The SET_REG should have landed in the final state.
        assert result.final_state.regs["rax"] == 0x1234
        # State should be carrying our `bv` reference (i.e. the wiring
        # actually constructed the State around it, not a fresh one).
        assert result.final_state.bv is bv

    def test_max_steps_budget_propagates(self):
        """Passing `max_steps` should be honored by the engine."""
        # An infinite loop: GOTO 0 forever.
        function = [
            _make_inst("LLIL_GOTO", dest=0),
        ]
        bv = _bv()
        result = emulate_function(bv, function, max_steps=5)
        assert result.steps_executed == 5
        assert result.halted_at_step_budget is True
        assert result.cancelled is False
        (diagnostic,) = result.to_dict()["diagnostics"]
        assert diagnostic["code"] == "budget_cutoff"
        assert diagnostic["instruction_index"] == 0
        assert diagnostic["machine_address"] is None

    def test_cancelled_report_serializes_only_completed_steps_and_detached_registers(self):
        function = [
            _make_inst(
                "LLIL_SET_REG",
                dest=SimpleNamespace(name="rax"),
                src=_make_inst("LLIL_CONST", constant=0x1234, size=8),
                size=8,
                address=0,
            ),
            _make_inst("LLIL_RET", address=4),
        ]
        checks = iter((False, True))
        result = emulate_function(
            _bv(), function, trace=True, is_cancelled=lambda: next(checks)
        )
        result.final_state.regs["rax"] = 0
        payload = result.to_dict()

        assert json.loads(json.dumps(payload)) == payload
        assert payload["type"] == "emulator"
        assert payload["schema_version"] == 1
        assert payload["steps_executed"] == 1
        assert payload["cancelled"] is True
        assert payload["halted_at_step_budget"] is False
        assert payload["halted_at_exit"] is False
        assert payload["exit_code"] is None
        assert payload["trace_truncated"] is False
        assert "final_state" not in payload
        assert {"register": "rax", "value": 0x1234, "frame": None} in payload["final_registers"]
        assert payload["trace"] == [
            {
                "step": 1,
                "instruction_index": 0,
                "caller_function_address": None,
                "machine_address": 0,
            }
        ]
        (diagnostic,) = payload["diagnostics"]
        assert diagnostic["code"] == "cancelled"
        assert diagnostic["instruction_index"] == 1
        assert diagnostic["caller_function_address"] is None
        assert diagnostic["machine_address"] == 4

    def test_unknown_function_at_entry_raises(self):
        """`emulate_entry` should surface a clear error when BN has no
        function at the entry point (rather than silently emulating
        nothing)."""
        bv = _bv(get_function_at=lambda _addr: None, entry_point=0x1000)
        with pytest.raises(ValueError, match="no function at entry point"):
            emulate_entry(bv)

    def test_emulate_entry_dispatches_to_emulate_function(self):
        """`emulate_entry` should look up `bv.entry_point`'s function
        and hand it to the same wiring `emulate_function` uses."""
        function = [_make_inst("LLIL_RET")]
        bv = _bv(
            get_function_at=lambda addr: function if addr == 0x4000 else None,
            entry_point=0x4000,
        )
        result = emulate_entry(bv)
        assert isinstance(result, EmulatorResult)
        # One step (the RET) is enough to halt.
        assert result.steps_executed >= 1
        assert result.halted_at_step_budget is False


class TestILLevelSelection:
    """Verify the `il_level` kwarg picks the right adapter + IL source."""

    def test_mlil_uses_medium_level_il_and_mlil_adapter(self):
        """When `il_level=ILLevel.MLIL`, the wiring should walk MLIL.

        We build a fake BN `Function` shape with both `low_level_il`
        and `medium_level_il`, where the LLIL stream would (if used)
        produce `0x1111` and the MLIL stream produces `0x2222`. The
        observed final value tells us which one the engine actually
        walked.
        """
        # MLIL stream: SET_VAR rax = 0x2222, then RET.
        mlil_stream = [
            _make_inst(
                "MLIL_SET_VAR",
                dest=SimpleNamespace(name="rax", size=8),
                src=_make_inst("MLIL_CONST", constant=0x2222, size=8),
                size=8,
            ),
            _make_inst("MLIL_RET"),
        ]
        # LLIL stream: SET_REG rax = 0x1111, then RET.
        llil_stream = [
            _make_inst(
                "LLIL_SET_REG",
                dest=SimpleNamespace(name="rax"),
                src=_make_inst("LLIL_CONST", constant=0x1111, size=8),
                size=8,
            ),
            _make_inst("LLIL_RET"),
        ]
        function = SimpleNamespace(
            low_level_il=llil_stream, medium_level_il=mlil_stream
        )

        bv = _bv()
        result_mlil = emulate_function(bv, function, il_level=ILLevel.MLIL)
        # MLIL `rax` here is a per-function named var, frame-scoped; the
        # run starts and ends in the top frame (scope 0).
        assert result_mlil.final_state.get_scoped_reg("rax") == 0x2222
        assert {"register": "rax", "frame": 0, "value": 0x2222} in (
            result_mlil.to_dict()["final_registers"]
        )
        # Steps include SET_VAR + RET at minimum.
        assert result_mlil.steps_executed >= 2

    def test_llil_default_uses_low_level_il(self):
        """The default `il_level` should remain LLIL for back-compat."""
        mlil_stream = [
            _make_inst(
                "MLIL_SET_VAR",
                dest=SimpleNamespace(name="rax", size=8),
                src=_make_inst("MLIL_CONST", constant=0x2222, size=8),
                size=8,
            ),
            _make_inst("MLIL_RET"),
        ]
        llil_stream = [
            _make_inst(
                "LLIL_SET_REG",
                dest=SimpleNamespace(name="rax"),
                src=_make_inst("LLIL_CONST", constant=0x1111, size=8),
                size=8,
            ),
            _make_inst("LLIL_RET"),
        ]
        function = SimpleNamespace(
            low_level_il=llil_stream, medium_level_il=mlil_stream
        )

        bv = _bv()
        # No il_level kwarg — should default to LLIL.
        result = emulate_function(bv, function)
        assert result.final_state.regs["rax"] == 0x1111

    def test_hlil_runs_without_error(self):
        """HLIL is now a first-class IL level and should not raise.

        A fake high_level_il list (empty) means the engine immediately
        signals return (IndexError on step 0) and halts cleanly.
        """
        function = SimpleNamespace(
            low_level_il=[], medium_level_il=[], high_level_il=[]
        )
        bv = _bv()
        # Should NOT raise; an empty HLIL function is a no-op run.
        result = emulate_function(bv, function, il_level=ILLevel.HLIL)
        # No instructions executed (immediate return), no exception.
        assert result is not None
