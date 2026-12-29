"""LLIL operations that AArch64 firmware uses: narrowing, wide multiply, flags, intrinsics."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.state import State

_REGS = {
    "x0": SimpleNamespace(full_width_reg="x0", offset=0, size=8),
    "w0": SimpleNamespace(full_width_reg="x0", offset=0, size=4),
    "x1": SimpleNamespace(full_width_reg="x1", offset=0, size=8),
}


def _inst(op: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(operation=SimpleNamespace(name=op), **fields)


def _const(value: int, size: int) -> SimpleNamespace:
    return _inst("LLIL_CONST", constant=value, size=size)


def _named(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


@pytest.fixture
def state() -> State[int]:
    bv = SimpleNamespace(arch=SimpleNamespace(name="aarch64", regs=_REGS))
    return State(bv=bv, domain=ConcreteDomain())


def test_byte_store_keeps_the_low_byte(state: State[int]) -> None:
    low = _inst("LLIL_LOW_PART", src=_const(0x12345678, 4), size=1)
    # Check the value itself: a one-byte store would hide a missing truncation.
    assert LLILAdapter()._eval(state, low) == 0x78
    store = _inst("LLIL_STORE", dest=_const(0x1000, 8), src=low, size=1)
    LLILAdapter().step(state, [store], 0)
    assert state.memory[0x1000] == 0x78


@pytest.mark.parametrize(
    ("op", "expected_high"),
    [("LLIL_MULU_DP", 0x2), ("LLIL_MULS_DP", 0xFFFFFFFFFFFFFFFF)],
)
def test_high_half_of_a_wide_multiply(state: State[int], op: str, expected_high: int) -> None:
    # Unsigned: (2**64 - 1) * 3 has high half 2.  Signed: -1 * 3 has high half -1.
    product = _inst(op, operands=[_const(0xFFFFFFFFFFFFFFFF, 8), _const(3, 8)], size=8)
    shifted = _inst("LLIL_LSR", operands=[product, _const(64, 1)], size=16)
    high = _inst("LLIL_LOW_PART", src=shifted, size=8)
    LLILAdapter().step(state, [_inst("LLIL_SET_REG", dest=_named("x0"), src=high, size=8)], 0)
    assert state.regs["x0"] == expected_high


@pytest.mark.parametrize(("lhs", "target"), [(10, 5), (11, 9)])
def test_branch_on_a_stored_flag(state: State[int], lhs: int, target: int) -> None:
    compare = _inst("LLIL_CMP_E", operands=[_const(lhs, 4), _const(10, 4)], size=4)
    program = [
        _inst("LLIL_SET_FLAG", dest=_named("z"), src=compare, size=0),
        _inst("LLIL_IF", condition=_inst("LLIL_FLAG", src=_named("z"), size=0), true=5, false=9),
    ]
    adapter = LLILAdapter()
    adapter.step(state, program, 0)
    assert adapter.step(state, program, 1).next_index == target


def test_not_of_a_flag_is_boolean(state: State[int]) -> None:
    flag = _inst("LLIL_FLAG", src=_named("z"), size=0)
    condition = _inst("LLIL_NOT", operands=[flag], size=0)
    program = [_inst("LLIL_IF", condition=condition, true=5, false=9)]
    for value, target in ((0, 5), (1, 9)):
        state.regs["flag:z"] = value
        assert LLILAdapter().step(state, program, 0).next_index == target


def test_comparing_two_flags_uses_their_values(state: State[int]) -> None:
    operands = [_inst("LLIL_FLAG", src=_named(name), size=0) for name in ("n", "v")]
    condition = _inst("LLIL_CMP_E", operands=operands, size=0)
    state.regs.update({"flag:n": 1, "flag:v": 0})
    program = [_inst("LLIL_IF", condition=condition, true=5, false=9)]
    assert LLILAdapter().step(state, program, 0).next_index == 9


class ILFlag(SimpleNamespace):
    """Named like BN's flag type, which the adapter recognizes by name."""


def test_intrinsic_outputs_do_not_keep_old_values(state: State[int]) -> None:
    state.set_reg("x0", 7)
    state.regs.update({"temp0": 7, "flag:z": 1})
    outputs = [_named("x0"), _named("temp0"), ILFlag(name="z")]
    types = [SimpleNamespace(width=8), SimpleNamespace(width=16), SimpleNamespace(width=0)]
    intrinsic = SimpleNamespace(name="_ReadMSR", outputs=types)
    adapter = LLILAdapter()
    adapter.step(state, [_inst("LLIL_INTRINSIC", output=outputs, intrinsic=intrinsic, size=0)], 0)
    assert (state.regs["x0"], state.regs["temp0"], state.regs["flag:z"]) == (0, 0, 0)
    assert adapter.unmodeled_intrinsics == {"_ReadMSR": 1}


def test_skipped_opcodes_are_counted(state: State[int]) -> None:
    adapter = LLILAdapter()
    unknown = _inst("LLIL_NOT_A_REAL_OP", size=8)
    adapter.step(state, [_inst("LLIL_SET_REG", dest=_named("x1"), src=unknown, size=8)], 0)
    assert adapter.unimplemented == {"LLIL_NOT_A_REAL_OP": 1}
