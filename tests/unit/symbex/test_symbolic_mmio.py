"""Devices, flags and width conversions under symbolic and concolic values."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter  # noqa: E402
from ragnar_analysis_framework.core.sim.mmio import PL011, MMIOAccessError  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402
from ragnar_analysis_framework.symbex.domain.concolic import (  # noqa: E402
    ConcolicDomain,
    ConcolicValue,
)
from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.symbex.driver import _SymbexAdapter  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory  # noqa: E402

BASE = 0x3F201000


def _inst(op: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(operation=SimpleNamespace(name=op), **fields)


def _const(value: int, size: int) -> SimpleNamespace:
    return _inst("LLIL_CONST", constant=value, size=size)


def _reg(name: str) -> SimpleNamespace:
    return _inst("LLIL_REG", src=SimpleNamespace(name=name), size=8)


def _state(rx: bytes = b"") -> tuple[State[Any], PL011, Any]:
    state: State[Any] = State(bv=None, domain=SymbolicDomain())
    state.mem = PagedSymbolicMemory()
    uart = PL011(BASE, rx=rx)
    state.mmio.map(uart)
    pointer = z3.BitVec("p", 64)
    state.regs["p"] = SymbolicValue(pointer, 8)
    return state, uart, pointer


def _programs() -> list[SimpleNamespace]:
    load = _inst("LLIL_LOAD", src=_reg("p"), size=4)
    return [
        _inst("LLIL_SET_REG", dest=SimpleNamespace(name="x"), src=load, size=4),
        _inst("LLIL_STORE", dest=_reg("p"), src=_const(1, 4), size=4),
    ]


@pytest.mark.parametrize("program", _programs(), ids=["load", "store"])
def test_symbolic_address_that_can_reach_a_device_is_rejected(program: Any) -> None:
    state, uart, pointer = _state(b"A")
    state.solver.add(z3.Or(pointer == BASE, pointer == 0x1000))
    with pytest.raises(MMIOAccessError, match="may reach the device"):
        _SymbexAdapter(LLILAdapter()).step(state, [program], 0)
    assert uart.rx == [ord("A")] and uart.tx == []


@pytest.mark.parametrize("program", _programs(), ids=["load", "store"])
def test_symbolic_address_that_cannot_reach_a_device_is_allowed(program: Any) -> None:
    state, _, pointer = _state()
    state.solver.add(z3.ULT(pointer, 0x1000))
    _SymbexAdapter(LLILAdapter()).step(state, [program], 0)


def test_store_destination_is_evaluated_once() -> None:
    state, uart, _ = _state(b"AB")
    destination = _inst("LLIL_LOAD", src=_const(BASE, 8), size=8)
    store = _inst("LLIL_STORE", dest=destination, src=_const(1, 1), size=1)
    _SymbexAdapter(LLILAdapter()).step(state, [store], 0)
    assert uart.rx == [ord("B")]
    assert state.memory[ord("A")] == 1


def test_unwritten_flag_is_one_stable_boolean() -> None:
    state, _, _ = _state()
    flag = _inst("LLIL_FLAG", src=SimpleNamespace(name="z"), size=0)
    adapter = LLILAdapter()
    first, second = adapter._eval(state, flag).expr, adapter._eval(state, flag).expr
    inverse = adapter._eval(state, _inst("LLIL_NOT", operands=[flag], size=0)).expr
    solver = z3.Solver()
    assert solver.check(first != second) == z3.unsat
    assert solver.check(z3.ULT(1, first)) == z3.unsat
    assert solver.check(inverse != 1 - first) == z3.unsat


def _concolic(value: int, size: int) -> ConcolicValue:
    return ConcolicValue(value, z3.BitVec("v", size * 8), size)


@pytest.mark.parametrize("convert", ["zext", "sext"])
def test_concolic_narrowing_also_narrows_the_shadow(convert: str) -> None:
    domain = ConcolicDomain()
    low = getattr(domain, convert)(_concolic(0x178, 4), 4, 1)
    assert (low.concrete, low.symbolic.size()) == (0x78, 8)
    domain.cmp_eq(low, domain.const(0x78, 1), 1)


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [("LLIL_MULU_DP", 2**64 - 1, 2), ("LLIL_MULS_DP", 2**64 - 1, 2**64 - 1)],
)
def test_concolic_high_half_agrees_with_its_shadow(op: str, value: int, expected: int) -> None:
    state: State[Any] = State(bv=None, domain=ConcolicDomain())
    state.regs["a"] = _concolic(value, 8)
    product = _inst(op, operands=[_reg("a"), _const(3, 8)], size=8)
    shifted = _inst("LLIL_LSR", operands=[product, _const(64, 1)], size=16)
    high = LLILAdapter()._eval(state, _inst("LLIL_LOW_PART", src=shifted, size=8))
    assert high.concrete == expected
    shadow = z3.simplify(z3.substitute(high.symbolic, (z3.BitVec("v", 64), z3.BitVecVal(value, 64))))
    assert shadow.as_long() == expected
