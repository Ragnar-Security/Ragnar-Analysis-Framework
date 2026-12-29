"""Unit tests for memory-mapped devices and the PL011 model."""

from __future__ import annotations

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.sim.mmio import PL011, MMIOAccessError
from ragnar_analysis_framework.core.state import State

BASE = 0x3F201000


def _state(rx: bytes = b"") -> tuple[State[int], PL011]:
    state: State[int] = State(bv=None, domain=ConcreteDomain())
    uart = PL011(BASE, rx=rx)
    state.mmio.map(uart)
    return state, uart


def test_receive_flag_follows_the_queue() -> None:
    state, _ = _state(b"A")
    # Literal values from the PL011 manual: RXFE is bit 4 and TXFE is bit 7.
    assert state.load(BASE + 0x18, 4) == 0x80
    assert state.load(BASE + 0x00, 4) == ord("A")
    assert state.load(BASE + 0x18, 4) == 0x90


def test_transmit_is_logged_and_does_not_reach_memory() -> None:
    state, uart = _state()
    state.store(BASE + PL011.DR, 0x1234_5648, 4)
    state.store(BASE + PL011.DR, ord("i"), 1)
    assert uart.output == b"Hi"
    assert len(state.memory) == 0


def test_addresses_outside_the_device_use_memory() -> None:
    state, uart = _state(b"A")
    state.store(BASE - 4, 0xDEADBEEF, 4)
    assert state.load(BASE - 4, 4) == 0xDEADBEEF
    assert uart.tx == []


@pytest.mark.parametrize("addr", [BASE - 1, BASE + 0xFFF])
def test_access_across_a_device_edge_is_rejected(addr: int) -> None:
    state, _ = _state(b"A")
    with pytest.raises(MMIOAccessError, match="crosses the edge"):
        state.load(addr, 2)
    with pytest.raises(MMIOAccessError, match="crosses the edge"):
        state.store(addr, 0, 2)
    assert len(state.memory) == 0


def test_snapshot_separates_device_types_and_ignores_flag_writes() -> None:
    class OtherDevice(PL011):
        pass

    state, _ = _state()
    other: State[int] = State(bv=None, domain=ConcreteDomain())
    other.mmio.map(OtherDevice(BASE))
    assert state.mmio.snapshot() != other.mmio.snapshot()

    same, _ = _state()
    same.store(BASE + 0x18, 1, 4)
    assert state.mmio.snapshot() == same.mmio.snapshot()


def test_overlapping_devices_are_rejected() -> None:
    state, _ = _state()
    with pytest.raises(ValueError, match="overlaps"):
        state.mmio.map(PL011(BASE + 0x800))


def test_forks_do_not_share_queued_input() -> None:
    state, uart = _state(b"AB")
    child: State[int] = State(bv=None, domain=ConcreteDomain())
    state.clone_plugins(child)
    assert child.load(BASE, 4) == ord("A")
    child.store(BASE, ord("x"), 4)
    assert uart.rx == [ord("A"), ord("B")]
    assert uart.tx == []
