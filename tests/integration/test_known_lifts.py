"""Instructions that Binary Ninja lifts wrongly.

The corrected ones are compared with QEMU, from ``instructions.json``.  The
others must be reported, and only when they matter.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.analyses.emulator import emulate_function
from ragnar_analysis_framework.core.arch import resolve_call_abi
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.il_adapter.strict_llil import (
    StrictLLILAdapter,
    UnsupportedILError,
)
from ragnar_analysis_framework.core.state import State

bn = pytest.importorskip("binaryninja")

RECORDED = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "cross" / "instructions.json").read_text()
)
# Platform, return instruction, source registers and destination register.
TARGETS = {
    "aarch64": ("linux-aarch64", "c0035fd6", ("x1", "x2"), "x0"),
    "arm": ("linux-armv7", "1eff2fe1", ("r1", "r2"), "r0"),
    "mips64": ("linux-mips64", "03e0000800000000", ("$a0", "$a1"), "$v0"),
    "mips64el": ("linux-mipsn32el", "0800e00300000000", ("$a0", "$a1"), "$v0"),
    "ppc": ("linux-ppc32", "4e800020", ("r4", "r5"), "r3"),
    "ppc64": ("linux-ppc64", "4e800020", ("r4", "r5"), "r3"),
    "ppc64le": ("linux-ppc64_le", "2000804e", ("r4", "r5"), "r3"),
}
START = 0x100


@pytest.fixture
def load():
    views = []

    def open_code(platform: str, code: str):
        view = bn.BinaryView.new(bytes(START) + bytes.fromhex(code))
        views.append(view)
        view.platform = bn.Platform[platform]
        view.create_user_function(START)
        view.update_analysis_and_wait()
        return view

    yield open_code
    for view in views:
        view.file.close()


def _run(view, registers: dict[str, int], domain=None):
    domain = domain or ConcreteDomain()
    state = State(bv=view, domain=domain)
    for name, value in registers.items():
        state.set_reg(name, domain.const(value, view.arch.regs[name].size))
    adapter = LLILAdapter()
    Engine(state, adapter).run_function(
        view.get_function_at(START).low_level_il, max_steps=500
    )
    return state, adapter


@pytest.mark.parametrize("target", TARGETS)
def test_corrected_instructions_match_qemu(load, target):
    platform, ret, (first, second), destination = TARGETS[target]
    for text, code, rows in RECORDED[target]:
        view = load(platform, code + ret)
        for a, b, old, expected in rows:
            state, adapter = _run(view, {first: a, second: b, destination: old})
            assert (text, hex(state.get_reg(destination))) == (text, hex(expected))
            assert not (adapter.suspect_lifts or adapter.unimplemented)


@pytest.mark.parametrize("target", ["aarch64", "ppc64"])
def test_corrected_instructions_are_right_for_symbols(load, target):
    z3 = pytest.importorskip("z3")
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain, SymbolicValue

    platform, ret, (first, second), destination = TARGETS[target]
    for text, code, rows in RECORDED[target]:
        if "cmp" in text:
            continue
        view = load(platform, code + ret)
        state = State(bv=view, domain=SymbolicDomain())
        symbols = z3.BitVecs("a b old", 64)
        for name, symbol in zip((first, second, destination), symbols):
            state.set_reg(name, SymbolicValue(symbol, 8))
        Engine(state, LLILAdapter()).run_function(
            view.get_function_at(START).low_level_il, max_steps=500
        )
        result = state.get_reg(destination).expr
        for *values, expected in rows:
            known = [(s, z3.BitVecVal(v, 64)) for s, v in zip(symbols, values)]
            value = z3.simplify(z3.substitute(result, *known))
            assert (text, value.as_long()) == (text, expected)


@pytest.mark.parametrize("level", [ILLevel.LLIL, ILLevel.MLIL, ILLevel.HLIL])
def test_aarch64_shift_counts_wrap_at_every_level(load, level):
    # lsl w0, w0, w1; ret
    view = load("linux-aarch64", "0020c11a c0035fd6")
    result = emulate_function(view, view.get_function_at(START), args=(3, 33), il_level=level)
    assert result.return_value == 6
    assert result.suspect_lifts == {}


# Platform, code, registers, and the report that they cause.
REPORTS = [
    # sbcs r0, r1, r2; blt +8; bx lr; bx lr
    ("linux-armv7", "0200d1e0 000000ba 1eff2fe1 1eff2fe1", {}, "sbcs at 0x100"),
    ("linux-thumb2", "8841 00db 7047 7047", {}, "sbcs at 0x100"),
    # dsrlv $v0, $a0, $a1 does not exist on a 32-bit processor.
    ("linux-mips", "00a41016 03e00008 00000000", {}, "dsrlv at 0x100"),
    # clz $v0, $a0
    ("linux-mips", "70821020 03e00008 00000000", {"$a0": 1}, "clz at 0x100"),
    # subfic r3, r4, 0; subfze r5, r6
    ("linux-ppc32", "20640000 7ca60190 4e800020", {}, "subfze at 0x104"),
    # addic r3, r4, -1; subfe r5, r6, r7
    ("linux-ppc32", "3064ffff 7ca63910 4e800020", {}, "subfe at 0x104"),
    # subfic r3, r4, 0; subfe r5, r6, r7
    ("linux-ppc32", "20640000 7ca63910 4e800020", {}, None),
    # subfc r3, r4, r5; adde r5, r6, r7
    ("linux-ppc32", "7c642810 7ca63914 4e800020", {}, "adde at 0x104"),
    # addc r3, r4, r5; adde r5, r6, r7
    ("linux-ppc32", "7c642814 7ca63914 4e800020", {}, None),
    # ld r3, 8(r4)
    ("linux-ppc64", "e8640008 4e800020", {"r4": 0x1_0000_0000}, "ld at 0x100"),
    ("linux-ppc64", "e8640008 4e800020", {"r4": 0x1000}, None),
    # Record forms: sraw., cntlzw., and., srdi. 8, adde.
    ("linux-ppc32", "7c832e31 4e800020", {}, "sraw. at 0x100"),
    ("linux-ppc64", "7c830035 4e800020", {}, "cntlzw. at 0x100"),
    ("linux-ppc64", "7c832839 4e800020", {}, "and. at 0x100"),
    ("linux-ppc64", "7883c203 4e800020", {}, "srdi. at 0x100"),
    ("linux-ppc64", "7c642915 4e800020", {}, "adde. at 0x100"),
    # clrldi. r3, r4, 32, which BN lifts correctly
    ("linux-ppc64", "78830021 4e800020", {}, None),
    # ld r3, 8(r4): the carry into the upper half, and a borrow from it
    ("linux-ppc64", "e8640008 4e800020", {"r4": 0xFFFF_FFFC}, "ld at 0x100"),
    ("linux-ppc64", "e864fff8 4e800020", {"r4": 0x1_0000_0000}, None),
    # 32-bit operands: nand and andc r3, r4, r5; rlwnm r3, r4, r5, 0, 30;
    # srad r3, r4, r5
    ("linux-ppc64", "7c832bb8 4e800020", {"r4": 1 << 32}, "nand at 0x100"),
    ("linux-ppc64", "7c832878 4e800020", {"r4": 1 << 32}, "andc at 0x100"),
    ("linux-ppc64", "7c832878 4e800020", {"r4": 1}, None),
    ("linux-ppc64", "5c83283c 4e800020", {"r3": 1 << 32}, "rlwnm at 0x100"),
    ("linux-ppc64", "5c83283c 4e800020", {"r3": 1}, None),
    ("linux-ppc64", "7c832e34 4e800020", {"r5": 64}, "srad at 0x100"),
    ("linux-ppc64", "7c832e34 4e800020", {"r5": 63}, None),
    # One load or store of r3 with update: r4 += r5, or r4 += 16
    ("linux-ppc64", "e8640011 4e800020", {}, "ldu at 0x100"),
    ("linux-ppc64", "7c64286a 4e800020", {}, "ldux at 0x100"),
    ("linux-ppc64", "7c64296a 4e800020", {}, "stdux at 0x100"),
    ("linux-ppc64", "8c640010 4e800020", {"r4": 0x1_0000_0000}, "lbzu at 0x100"),
    ("linux-ppc64", "8c640010 4e800020", {"r4": 0x1000}, None),
    ("linux-ppc32", "7c64286e 4e800020", {}, "lwzux at 0x100"),
    ("linux-ppc32", "7c6428ee 4e800020", {}, "lbzux at 0x100"),
    ("linux-ppc32", "7c642a6e 4e800020", {}, "lhzux at 0x100"),
    ("linux-ppc32", "7c642aee 4e800020", {}, "lhaux at 0x100"),
    ("linux-ppc32", "84640010 4e800020", {}, None),
    # add ecx, 5; jae; ret; ret
    ("linux-x86_64", "83c105 7301 c3 c3", {}, "carry of add at 0x103"),
    ("linux-x86", "83c1fb 7201 c3 c3", {}, "carry of add at 0x103"),
    # add ecx, 5; cmovae r8w, ax
    ("linux-x86_64", "83c105 6644 0f43c0 c3", {}, "carry of add at 0x103"),
    # sub ecx, 5; jae
    ("linux-x86_64", "83e905 7301 c3 c3", {}, None),
    # add ecx, 5; je
    ("linux-x86_64", "83c105 7401 c3 c3", {}, None),
]


@pytest.mark.parametrize(("platform", "code", "registers", "report"), REPORTS)
def test_other_wrong_lifts_are_reported(load, platform, code, registers, report):
    _, adapter = _run(load(platform, code), registers)
    assert set(adapter.suspect_lifts) == ({report} if report else set())


@pytest.mark.parametrize(("left", "is_reported"), [(1, False), (0x1_0000_0001, True)])
def test_ppc64_word_comparison_is_reported_only_if_it_differs(load, left, is_reported):
    # cmpw r3, r4; crmove cr5lt, lt; isel r3, r3, r4, 20; blr
    view = load("linux-ppc64", "7c032000 4e800382 7c63251e 4e800020")
    _, adapter = _run(view, {"r3": left, "r4": 2})
    assert bool(adapter.suspect_lifts) is is_reported


@pytest.mark.parametrize("level", [ILLevel.LLIL, ILLevel.MLIL])
@pytest.mark.parametrize(
    ("left", "right", "overflows"),
    [(0, -(2**63), 1), (-1, -(2**63), 0), (-(2**63), 1, 1), (5, 7, 0)],
)
def test_overflow_of_a_subtraction(load, level, left, right, overflows):
    # xor eax, eax; cmp rdi, rsi; seto al; ret
    view = load("linux-x86_64", "31c0 4839f7 0f90c0 c3")
    result = emulate_function(
        view, view.get_function_at(START), args=(left, right), il_level=level
    )
    assert result.return_value == overflows


@pytest.mark.parametrize("level", [ILLevel.LLIL, ILLevel.MLIL])
def test_overflow_with_the_smallest_constant_is_reported(load, level):
    # cmp edi, 0x80000000; seto al; ret
    view = load("linux-x86_64", "81ff00000080 0f90c0 c3")
    result = emulate_function(view, view.get_function_at(START), args=(0,), il_level=level)
    assert list(result.suspect_lifts) == ["overflow of a constant at 0x100"]


def test_mlil_reports_what_it_cannot_correct(load):
    # sxtb r0, r0; bx lr
    view = load("linux-armv7", "7000afe6 1eff2fe1")
    result = emulate_function(
        view, view.get_function_at(START), args=(0x80,), il_level=ILLevel.MLIL
    )
    assert list(result.suspect_lifts) == ["sxtb at 0x100"]


# ----------------------------------------------------------------------
# Other IL and other code for the same address
# ----------------------------------------------------------------------
class _OtherLift(tuple):
    """The IL of a function, with other instructions at one address."""

    __hash__ = object.__hash__


def _expression(name: str, size: int, *operands, **fields):
    return SimpleNamespace(
        operation=SimpleNamespace(name=name), size=size, operands=list(operands),
        address=START, **fields,
    )


def test_stdu_that_updates_its_base_is_not_corrected_again(load):
    # stdu r1, -112(r1); blr
    view = load("linux-ppc64", "f821ff91 4e800020")
    store = view.get_function_at(START).low_level_il[0]
    sp = SimpleNamespace(name="r1")
    update = _expression("LLIL_SET_REG", 8, sp, store.dest, dest=sp, src=store.dest)
    state = State(bv=view, domain=ConcreteDomain())
    state.set_reg("r1", 0x1000)
    adapter = LLILAdapter()
    lifted = _OtherLift([store, update])
    adapter.step(state, lifted, 0)
    adapter.step(state, lifted, 1)
    assert state.get_reg("r1") == 0x1000 - 112
    assert adapter.suspect_lifts == {"stdu at 0x100": 1}


def test_other_il_for_a_known_instruction_runs_as_it_is(load):
    # neg r3, r4; blr.  The IL here gives another result, to show that it runs.
    view = load("linux-ppc64", "7c6400d0 4e800020")
    destination = SimpleNamespace(name="r3")
    value = _expression("LLIL_CONST", 8, 5, constant=5)
    lifted = _OtherLift([
        _expression("LLIL_SET_REG", 8, destination, value, dest=destination, src=value)
    ])
    state = State(bv=view, domain=ConcreteDomain())
    adapter = LLILAdapter()
    adapter.step(state, lifted, 0)
    assert state.get_reg("r3") == 5
    assert adapter.suspect_lifts == {"neg at 0x100": 1}


@pytest.mark.parametrize(
    ("platform", "code", "patch", "registers", "destination", "results"),
    [
        # addi r3, r4, 1 becomes addi r3, r4, 2.
        ("linux-ppc64", "38640001 4e800020", "38640002", {"r4": 10}, "r3", (11, 12)),
        # lsl x0, x1, x2 becomes udiv x0, x1, x2.
        ("linux-aarch64", "2020c29a c0035fd6", "2008c29a", {"x1": 130, "x2": 65}, "x0", (260, 2)),
    ],
    ids=["addi", "lsl"],
)
def test_patched_code_is_decoded_again(
    load, platform, code, patch, registers, destination, results
):
    view = load(platform, code)
    adapter = LLILAdapter()
    seen = []
    for change in (None, patch):
        if change is not None:
            view.write(START, bytes.fromhex(change))
            view.update_analysis_and_wait()
        state = State(bv=view, domain=ConcreteDomain())
        for name, value in registers.items():
            state.set_reg(name, value)
        adapter.step(state, view.get_function_at(START).low_level_il, 0)
        seen.append(state.get_reg(destination))
    assert tuple(seen) == results


def test_record_form_reports_a_missing_condition(load):
    # cmpwi r3, 0; cntlzw. r3, r4; beq +8; blr; blr
    view = load("linux-ppc64", "2c030000 7c830035 41820008 4e800020 4e800020")
    _, adapter = _run(view, {"r3": 0, "r4": 0x80_0000})
    assert list(adapter.suspect_lifts) == ["cntlzw. at 0x104"]


def test_zero_register_is_zero_in_a_correction(load):
    pytest.importorskip("z3")
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

    # dsrlv $v0, $a0, $zero; jr $ra; nop
    view = load("linux-mips64", "00041016 03e00008 00000000")
    state, _ = _run(view, {"$a0": 0x1234_5678_9ABC}, SymbolicDomain())
    assert state.domain.try_concretize(state.get_reg("$v0")) == 0x1234_5678_9ABC


def test_addition_of_the_smallest_constant_is_not_reported(load):
    # xor eax, eax; add edi, 0x80000000; seto al; ret
    view = load("linux-x86_64", "31c0 81c700000080 0f90c0 c3")
    result = emulate_function(view, view.get_function_at(START), args=(0x8000_0000,))
    assert result.return_value == 1
    assert result.suspect_lifts == {}


def test_strict_execution_refuses_a_wrong_lift(load):
    # It does not model the temporary register that BN always uses here.
    view = load("linux-x86_64", "83c105 7301 c3 c3")
    state = State(bv=view, domain=ConcreteDomain())
    state.set_reg("rcx", 0)
    with pytest.raises(UnsupportedILError):
        Engine(state, StrictLLILAdapter()).run_function(
            view.get_function_at(START).low_level_il, max_steps=10
        )


def test_stdu_updates_the_stack_pointer(load):
    # stdu r1, -112(r1); addi r1, r1, 112; blr
    view = load("linux-ppc64", "f821ff91 38210070 4e800020")
    function = view.get_function_at(START)
    result = emulate_function(view, function, max_steps=1)
    sp = resolve_call_abi(result.final_state).sp_reg
    after = result.final_state.regs[sp]
    before = emulate_function(view, function).final_state.regs[sp]
    assert before - after == 112
    assert result.final_state.load(after, 8) == before
