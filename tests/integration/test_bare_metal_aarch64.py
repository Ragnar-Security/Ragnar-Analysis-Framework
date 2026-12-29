"""Run a raw Raspberry Pi 3 image from its reset vector.

The image is built from ``tests/fixtures/sources/uart_lock``. It prints a
prompt, reads a line from a PL011 UART and compares it with an encoded code.
The expected transcripts match QEMU's ``raspi3b``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

bn = pytest.importorskip("binaryninja")

IMAGE = Path(__file__).parent.parent / "fixtures" / "raw-aarch64" / "uart_lock.img"
BASE = 0x80000
UART = 0x3F201000
CODE = b"blue-owl"
PROMPT = b"Lockbox\r\nCode: "


@pytest.fixture(scope="module")
def firmware():
    options = {"loader.imageBase": BASE, "loader.platform": "aarch64"}
    bv = bn.load(str(IMAGE), options=options)
    if bv is None:
        pytest.skip("Binary Ninja could not load the raw image")
    if bv.get_function_at(BASE) is None:
        bv.create_user_function(BASE)
        bv.update_analysis_and_wait()
    yield bv
    bv.file.close()


def _run(bv, text: bytes) -> bytes:
    from ragnar_analysis_framework.analyses.emulator import emulate_function
    from ragnar_analysis_framework.core.sim.mmio import PL011

    uart = PL011(UART, rx=text)
    result = emulate_function(bv, bv.get_function_at(BASE), max_steps=20_000, devices=[uart])
    assert result.unimplemented == {}
    return uart.output


@pytest.mark.parametrize(
    ("typed", "reply"),
    [
        (CODE, b"Open\r\n"),
        (b"blue-owx", b"Denied\r\n"),
        (b"", b"Denied\r\n"),
    ],
)
def test_emulated_transcript(firmware, typed: bytes, reply: bytes) -> None:
    assert _run(firmware, typed + b"\r") == PROMPT + typed + b"\r\n" + reply


def test_symbolic_input_recovers_the_code(firmware) -> None:
    pytest.importorskip("z3")
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.sim.mmio import PL011
    from ragnar_analysis_framework.symbex.project import Project

    def printed(text: bytes):
        return lambda sim_state: text in sim_state.state.mmio.devices[0].output

    project = Project(firmware)
    state = project.factory.blank_state(il=ILLevel.LLIL)
    rx = project.factory.symbolic_bytes("rx", 12)
    state.mmio.map(PL011(UART, rx=rx))
    manager = project.factory.simulation_manager(
        state, firmware.get_function_at(BASE), max_loop_iters=200, max_depth=256
    )
    manager.explore(find=printed(b"Open"), avoid=printed(b"Denied"))

    assert manager.unimplemented == {}
    found = manager.stashes["found"][0].state
    used = len(rx) - len(found.mmio.devices[0].rx)
    answer = found.solver.eval_bytes(rx[:used])
    assert answer[:-1] == CODE
    assert _run(firmware, answer) == PROMPT + CODE + b"\r\nOpen\r\n"
