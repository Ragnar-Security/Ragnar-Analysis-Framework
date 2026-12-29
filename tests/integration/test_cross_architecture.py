"""Compare the analyses with real execution on every supported architecture.

``tests/fixtures/sources/cross`` has the test programs.  ``expected.json`` has
the results that QEMU gave for them, so these tests do not need QEMU.

Binary Ninja lifts some instructions wrongly or not at all.  The functions that
this affects are listed below with the reason.  Each of them must still fail in
the listed way for one named input, and reaching the step limit does not count.
Set ``CROSS_ALL_INPUTS=1`` to compare all 24 inputs, which takes several minutes.
If one starts to work, for example after a Binary Ninja update, remove it here
and update the table in ``docs/architectures.md``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

from ragnar_analysis_framework.core.il_adapter.base import ILLevel

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("binaryninja") is None, reason="needs Binary Ninja"
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "cross"
CASES = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
ARCHITECTURES = (
    "arm", "thumb", "i386", "mips", "mipsel", "mips64", "mips64el",
    "ppc", "ppc64", "ppc64le", "x86-64", "aarch64",
)
ALL_INPUTS = os.environ.get("CROSS_ALL_INPUTS") == "1"
PROGRAMS = [f"{name}-{level}" for name in ARCHITECTURES for level in ("O0", "O2")]

# Reason, programs, and functions with a failing input: `name:position in CASES`.
# The runs in the first two tables report the problem.  No LLIL result is wrong
# without a report.
LLIL_REPORTED = [
    ("sbcs has the wrong overflow flag",
     "arm-O0 arm-O2 thumb-O0 thumb-O2",
     "compare_64:2"),
    ("jae after add ecx, -1 is inverted",
     "i386-O2",
     "divide_64:20"),
    ("clz does not write its result",
     "mips-O0 mips-O2 mipsel-O0 mipsel-O2 mips64-O0 mips64-O2 mips64el-O0 mips64el-O2",
     "leading_zeros:20"),
    ("swl and swr are opaque intrinsics",
     "mips-O2 mipsel-O2 mips64-O2 mips64el-O2",
     "unaligned_memory:20"),
    ("subfe and subfze read an inverted carry",
     "ppc-O0",
     "negate_64:20"),
    ("subfe and subfze read an inverted carry",
     "ppc-O0 ppc-O2",
     "compare_signed:20 compare_unsigned:20"),
    ("the instruction is not lifted",
     "ppc64-O0 ppc64-O2 ppc64le-O0 ppc64le-O2",
     "multiply_high:20 multiply_64:20"),
    ("the instruction is not lifted",
     "ppc64-O0 ppc64le-O0",
     "multiply_high_signed:20 extend_to_64:20"),
    ("the instruction is not lifted",
     "ppc64-O2",
     "compare_64:2"),
    ("the instruction is not lifted",
     "ppc64le-O0",
     "divide_signed:10 remainder_signed:9"),
    ("the instruction is not lifted",
     "ppc64le-O2",
     "count_bits:20"),
    ("record forms are only reported",
     "ppc64-O2",
     "divide_signed:20 remainder_signed:20"),
    ("cmpw compares 64 bits",
     "ppc64le-O0",
     "compare_signed:1 compare_unsigned:20"),
]

MLIL_REPORTED = [
    ("the second return register is lost",
     "arm-O0 thumb-O0 i386-O0 mips-O0 mipsel-O0",
     "shift_left_64:20 shift_right_64:2 shift_right_signed_64:20 add_64:20 "
     "subtract_64:20 multiply_64:20 compare_64:20 negate_64:20 swap_bytes_64:20 "
     "many_arguments:20"),
    ("the second return register is lost",
     "arm-O0 arm-O2 thumb-O0 thumb-O2 i386-O0 i386-O2 mips-O0 mips-O2 mipsel-O0 "
     "mipsel-O2 ppc-O0 ppc-O2",
     "divide_64:20"),
    ("the second return register is lost",
     "arm-O0 thumb-O0 i386-O0 mips-O0 mipsel-O0 mips64-O0 mips64-O2 mips64el-O0 "
     "mips64el-O2 x86-64-O0 x86-64-O2 aarch64-O0 aarch64-O2",
     "record_access:20"),
    ("smmul shifts a 64-bit product at 32 bits",
     "arm-O0 arm-O2",
     "divide_by_constants:20"),
    ("smmul shifts a 64-bit product at 32 bits",
     "arm-O2",
     "multiply_high_signed:20"),
    ("sxtb shifts by a negative count",
     "arm-O0 arm-O2",
     "extend_signed:20"),
    ("sbcs has the wrong overflow flag",
     "arm-O2 thumb-O2",
     "compare_64:2"),
    ("calls lose arguments",
     "arm-O2 thumb-O2 mips-O2 mipsel-O2 mips64-O2 mips64el-O2 ppc64-O2 ppc64le-O2 "
     "aarch64-O2",
     "call_through_table:20"),
    ("calls lose arguments",
     "ppc64-O0 ppc64le-O0",
     "shift_left_64:20 shift_right_64:20 shift_right_signed_64:20 divide_signed:20 "
     "remainder_signed:20 add_64:20 subtract_64:20 compare_64:20 negate_64:20 "
     "divide_64:20 swap_bytes_64:20 unaligned_memory:20 tail_call:20"),
    ("calls lose arguments",
     "ppc64-O0 ppc64-O2 ppc64le-O0 ppc64le-O2",
     "many_arguments:20 record_access:20"),
    ("clz does not write its result",
     "mips-O0 mips-O2 mipsel-O0 mipsel-O2 mips64-O0 mips64-O2 mips64el-O0 mips64el-O2",
     "leading_zeros:20"),
    ("swl and swr are opaque intrinsics",
     "mips-O2 mipsel-O2 mips64-O2 mips64el-O2",
     "unaligned_memory:20"),
    ("dsrlv is decoded as paddw",
     "mips64-O0 mips64-O2 mips64el-O0 mips64el-O2",
     "shift_right_64:20 divide_64:20"),
    ("subfe and subfze read an inverted carry",
     "ppc-O0",
     "negate_64:20"),
    ("subfe and subfze read an inverted carry",
     "ppc-O0 ppc-O2",
     "compare_signed:20 compare_unsigned:20"),
    ("the instruction is not lifted",
     "ppc64-O0 ppc64-O2 ppc64le-O0 ppc64le-O2",
     "multiply_high:20 multiply_64:20"),
    ("the instruction is not lifted",
     "ppc64-O0 ppc64le-O0",
     "multiply_high_signed:20 extend_to_64:20"),
    ("the instruction is not lifted",
     "ppc64-O2",
     "compare_64:2"),
    ("the instruction is not lifted",
     "ppc64le-O2",
     "count_bits:20"),
    ("record forms are only reported",
     "ppc64-O2",
     "divide_signed:20 remainder_signed:20"),
    ("cntlzw has its operands exchanged",
     "ppc64-O2",
     "compare_unsigned:20"),
    ("srdi shifts by the wrong count",
     "ppc64le-O0 ppc64le-O2",
     "compare_unsigned:20"),
    ("srdi shifts by the wrong count",
     "ppc64le-O2",
     "compare_signed:0"),
]

# Nothing in the result shows that these are wrong, except that
# ``return_value`` is ``None`` for a function without a return value.
MLIL_SILENT = [
    ("the function has no return value",
     "arm-O2 thumb-O2 ppc-O2 aarch64-O2",
     "remainder_unsigned:20"),
    ("a narrowed big-endian load keeps its offset",
     "mips-O0 mips64-O0 ppc-O0 ppc64-O0",
     "mixed_width_memory:20"),
    ("a narrowed big-endian load keeps its offset",
     "mips-O0 mips64-O0 ppc-O0",
     "unaligned_memory:20"),
    ("a narrowed big-endian load keeps its offset",
     "ppc-O0",
     "record_access:20"),
    ("a narrowed big-endian load keeps its offset",
     "ppc64-O0",
     "shift_left:20 shift_right:20 shift_right_signed:20 rotate_left:20 "
     "rotate_right:20 multiply_low:20 divide:20 remainder_unsigned:20 extend_signed:20 "
     "extend_unsigned:20 swap_bytes:20 compare_signed:20 compare_unsigned:20 clamp:3 "
     "dispatch:6 greatest_divisor:20 nested_loops:20 call_through_table:20 "
     "global_state:20 checksum:20"),
    ("a 64-bit parameter has a 32-bit type",
     "mips64-O0",
     "shift_left_64:20 shift_right_signed_64:20 add_64:20 subtract_64:20 negate_64:20 "
     "extend_to_64:20 swap_bytes_64:20"),
    ("dmult gives a 32-bit product",
     "mips64-O0 mips64el-O0",
     "multiply_high_signed:20"),
    ("dmult gives a 32-bit product",
     "mips64-O0 mips64-O2 mips64el-O0 mips64el-O2",
     "multiply_64:20"),
    ("sraw uses 5 bits of the count",
     "ppc-O0 ppc-O2",
     "shift_right_signed_64:0"),
    ("cmpw compares 64 bits",
     "ppc64le-O0",
     "compare_signed:1"),
    ("isel copies 32 bits",
     "ppc64le-O2",
     "divide_64:20"),
]


def _limits(program: str, level: ILLevel) -> dict[str, tuple[int, str]]:
    """Return the failing input and the outcome for each function that fails."""
    tables = (
        [(LLIL_REPORTED, "reported")] if level is ILLevel.LLIL
        else [(MLIL_REPORTED, "reported"), (MLIL_SILENT, "wrong")]
    )
    return {
        name: (int(case), outcome)
        for table, outcome in tables
        for _, programs, functions in table
        if program in programs.split()
        for name, case in (item.split(":") for item in functions.split())
    }


_VIEWS: dict[str, Any] = {}


def _load(program: str):
    if program in _VIEWS:
        return _VIEWS[program]
    import binaryninja

    binaryninja.disable_default_log()
    view = binaryninja.load(str(FIXTURES / f"{program}.elf"))
    assert view is not None
    _VIEWS[program] = view
    return view


@pytest.fixture(scope="module", autouse=True)
def _close_views():
    yield
    while _VIEWS:
        _VIEWS.popitem()[1].file.close()


def _function(view, name: str):
    for symbol in view.get_symbols_by_name(name):
        function = view.get_function_at(symbol.address)
        if function is not None:
            return function
    raise AssertionError(f"no function {name}")


def _outcome(program: str, name: str, case: list, level: ILLevel, max_steps: int) -> str:
    """Run one call: "right", "wrong", "reported" as incomplete, or "timeout"."""
    from ragnar_analysis_framework.analyses.emulator import emulate_function

    view = _load(program)
    arguments, expected, *others = case
    if others:
        expected = others[0].get(program, expected)
    if program.startswith("mips64"):
        # The n64 ABI sign-extends 32-bit arguments.
        arguments = [(value ^ 0x8000_0000) - 0x8000_0000 for value in arguments]
    result = emulate_function(
        view, _function(view, name), args=arguments, il_level=level,
        enter_calls=True, max_steps=max_steps,
    )
    if result.halted_at_step_budget:
        return "timeout"
    if (
        result.unimplemented or result.unmodeled_intrinsics or result.skipped_calls
        or result.suspect_lifts
    ):
        return "reported"
    value = result.return_value
    return "right" if value is not None and value & 0xFFFF_FFFF == expected else "wrong"


def _matches(program: str, name: str, case: list, level: ILLevel, max_steps: int) -> bool:
    return _outcome(program, name, case, level, max_steps) == "right"


@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("level", [ILLevel.LLIL, ILLevel.MLIL], ids=lambda level: level.value)
def test_emulation_matches_qemu(program, level):
    limits = _limits(program, level)
    names = set(CASES)
    if ALL_INPUTS:
        chosen: Any = range(24)
    elif program.endswith("O2"):
        # Case 9 is an edge case and case 20 is random.
        chosen = (9, 20) if level is ILLevel.LLIL else (20,)
    else:
        # -O0 programs run longer, and this one takes up to 3,000 steps.
        chosen = (20,)
        names.remove("divide_64")
        limits.pop("divide_64", None)
    outcomes = {
        (name, i): _outcome(program, name, CASES[name][i], level, 20_000)
        for name in CASES if name in names and name not in limits
        for i in chosen
    }
    assert {key: outcome for key, outcome in outcomes.items() if outcome != "right"} == {}
    known = {
        name: (case, _outcome(program, name, CASES[name][case], level, 20_000))
        for name, (case, _) in limits.items()
    }
    assert known == limits


# ----------------------------------------------------------------------
# Password check on a UART
# ----------------------------------------------------------------------
UART = 0x1000_9000


def _reply(program: str, typed: bytes) -> bytes:
    from ragnar_analysis_framework.analyses.emulator import emulate_entry
    from ragnar_analysis_framework.core.sim.mmio import PL011

    uart = PL011(UART, rx=typed)
    result = emulate_entry(
        _load(program), max_steps=1_300 if program.endswith("O2") else 5_000, devices=[uart]
    )
    assert not (
        result.unimplemented or result.unmodeled_intrinsics or result.skipped_calls
        or result.suspect_lifts
    )
    return uart.output


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
@pytest.mark.parametrize("program", [f"{name}-O2" for name in ARCHITECTURES])
def test_password_is_found_from_the_entry_point(program):
    from ragnar_analysis_framework.core.sim.mmio import PL011
    from ragnar_analysis_framework.symbex.project import Project

    def printed(text: bytes):
        return lambda path: text in path.state.mmio.devices[0].output

    project = Project(_load(program))
    state = project.factory.entry_state(il=ILLevel.LLIL)
    received = project.factory.symbolic_bytes("rx", 12)
    state.mmio.map(PL011(UART, rx=received))
    manager = project.factory.simulation_manager(
        state, max_loop_iters=200, max_depth=256
    )
    manager.explore(find=printed(b"Access granted"), avoid=printed(b"Access denied"))

    assert not (
        manager.unimplemented or manager.unmodeled_intrinsics or manager.skipped_calls
        or manager.suspect_lifts
    )
    found = manager.stashes["found"][0].state
    used = len(received) - len(found.mmio.devices[0].rx)
    answer = found.solver.eval_bytes(received[:used])
    assert answer == b"over-easy\r"
    assert _reply(program, answer).startswith(b"Password: Access granted\r\n")
    assert _reply(program, b"over-lazy\r").startswith(b"Password: Access denied\r\n")


# ----------------------------------------------------------------------
# Taint
# ----------------------------------------------------------------------
def _tainted_arguments(program: str, caller: str, callee: str, count: int, source: int):
    """Taint one argument of ``caller``; return the tainted arguments of ``callee``."""
    from ragnar_analysis_framework.analyses.taint import (
        TaintSink, TaintSource, analyze_function, argument_names,
    )

    view = _load(program)
    function = _function(view, caller)
    names = argument_names(view, _function(view, callee), count)
    report = analyze_function(
        view, function,
        sources=[TaintSource(argument_names(view, function, 2)[source], "input")],
        sinks=[TaintSink(callee, names)],
    )
    assert not (report.skipped_calls or report.unchecked_sinks)
    hit, = report.hits
    return {names.index(name) for name, labels in hit.tainted_args if labels}


@pytest.mark.parametrize("program", [p for p in PROGRAMS if "64" in p])
def test_taint_reaches_register_and_stack_arguments(program):
    # The 64-bit conventions give each of the 12 parameters one place.
    assert _tainted_arguments(program, "many_arguments", "take_many", 12, 0) == {
        0, 2, 3, 4, 7, 8, 10, 11
    }
    assert _tainted_arguments(program, "many_arguments", "take_many", 12, 1) == {
        1, 3, 5, 6, 7, 8, 9, 10
    }


@pytest.mark.parametrize("program", [p for p in PROGRAMS if "64" not in p])
def test_taint_reaches_the_arguments_of_a_tail_call(program):
    # `tail_call(a, b)` ends with `finish(b + 1, a ^ 255)`.
    from_a = _tainted_arguments(program, "tail_call", "finish", 2, 0)
    from_b = _tainted_arguments(program, "tail_call", "finish", 2, 1)
    assert from_a and from_b
    assert from_a.isdisjoint(from_b)


@pytest.mark.parametrize("source", [0, 1])
def test_taint_on_i386_uses_the_stack(source):
    # Both functions take all of their arguments on the stack.
    from ragnar_analysis_framework.analyses.taint import argument_names

    view = _load("i386-O0")
    assert argument_names(view, _function(view, "tail_call"), 2) == ("stack:0", "stack:1")
    reached = _tainted_arguments("i386-O0", "tail_call", "finish", 2, source)
    assert reached == {1 - source}
