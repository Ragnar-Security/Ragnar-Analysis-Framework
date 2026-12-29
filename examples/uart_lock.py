#!/usr/bin/env python
"""Recover the code of a bare-metal lock from its UART, then check it.

    uv run --extra symbex python examples/uart_lock.py

``uart_lock.img`` is a raw AArch64 image with no header. It loads at 0x80000,
reads a code from the PL011 UART of a Raspberry Pi 3 and prints ``Open`` or
``Denied``. The script starts at the first instruction, feeds symbolic bytes to
a modeled UART and searches for the path that prints ``Open``. It then runs the
image concretely with the recovered bytes to confirm them.
"""

from __future__ import annotations

from pathlib import Path

IMAGE = Path(__file__).resolve().parents[1] / "tests/fixtures/raw-aarch64/uart_lock.img"
BASE = 0x80000
UART = 0x3F201000
# The most input bytes the search supplies.
MAX_INPUT = 16


def main() -> int:
    try:
        import binaryninja
        import z3  # noqa: F401
    except ImportError as exc:
        print(f"uart_lock: skipped. It needs Binary Ninja and z3 ({exc}).")
        return 0

    from ragnar_analysis_framework import ILLevel, Project
    from ragnar_analysis_framework.analyses.emulator import emulate_function
    from ragnar_analysis_framework.core.sim.mmio import PL011

    options = {"loader.imageBase": BASE, "loader.platform": "aarch64"}
    bv = binaryninja.load(str(IMAGE), options=options)
    if bv is None:
        print(f"uart_lock: could not load {IMAGE}")
        return 1
    with bv:
        # A raw image has no symbols, so define the entry point by hand.
        if bv.get_function_at(BASE) is None:
            bv.create_user_function(BASE)
            bv.update_analysis_and_wait()
        entry = bv.get_function_at(BASE)

        project = Project(bv)
        state = project.factory.blank_state(il=ILLevel.LLIL)
        rx = project.factory.symbolic_bytes("rx", MAX_INPUT)
        state.mmio.map(PL011(UART, rx=rx))
        manager = project.factory.simulation_manager(
            state, entry, max_loop_iters=200, max_depth=256
        )
        # The goals are what the program prints, so no code addresses are needed.
        manager.explore(
            find=lambda s: b"Open" in s.state.mmio.devices[0].output,
            avoid=lambda s: b"Denied" in s.state.mmio.devices[0].output,
        )
        if not manager.found:
            print("uart_lock: no input reached Open")
            return 1

        found = manager.found[0].state
        # Only the bytes the program consumed are part of the answer.
        used = len(rx) - len(found.mmio.devices[0].rx)
        code = found.solver.eval_bytes(rx[:used])
        print(f"code     : {code!r}")

        uart = PL011(UART, rx=code)
        emulate_function(bv, entry, max_steps=20_000, devices=[uart])
        print(f"output   : {uart.output.decode(errors='replace').strip()!r}")
        if b"Open" not in uart.output:
            print("uart_lock: the concrete run did not confirm the code")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
