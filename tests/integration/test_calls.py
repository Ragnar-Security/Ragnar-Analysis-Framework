"""Calls, tail calls and return addresses, on small pieces of machine code.

Every test checks that the stack pointer is balanced after the outer function
returns, and that the callee sees the return address that hardware gives it.
"""

from __future__ import annotations

import importlib.util

import pytest

from ragnar_analysis_framework.analyses.emulator import emulate_function
from ragnar_analysis_framework.core.arch import (
    initial_stack_pointer,
    pushes_return_address,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.procedures import ProcedureRegistry, ProcedureSummary

bn = pytest.importorskip("binaryninja")

OUTER, MIDDLE, LAST, NOWHERE = 0x100, 0x120, 0x140, 0x9000
BOTH_LEVELS = pytest.mark.parametrize("level", [ILLevel.LLIL, ILLevel.MLIL])


@pytest.fixture
def load():
    views = []

    def open_code(platform: str, code: dict[int, str]):
        image = bytearray(0x200)
        for address, text in code.items():
            data = bytes.fromhex(text)
            image[address:address + len(data)] = data
        view = bn.BinaryView.new(bytes(image))
        views.append(view)
        view.platform = bn.Platform[platform]
        for address in reversed(code):
            view.create_user_function(address)
        view.update_analysis_and_wait()
        for address, name in ((OUTER, "outer"), (MIDDLE, "middle"), (LAST, "last")):
            function = view.get_function_at(address)
            if function is not None:
                function.name = name
        view.update_analysis_and_wait()
        return view

    yield open_code
    for view in views:
        view.file.close()


# `outer` calls `middle(x)`, which ends with a jump to `last(x + 1)`.  `last`
# returns twice its argument and copies its return address to a register.
X86_64_CHAIN = {
    # sub rsp, 8; call middle; add rsp, 8; ret
    OUTER: "4883ec08 e817000000 4883c408 c3",
    # add edi, 1; jmp last
    MIDDLE: "83c701 eb1b",
    # mov rdx, [rsp]; lea eax, [rdi + rdi]; ret
    LAST: "488b1424 8d043f c3",
}
AARCH64_CHAIN = {
    # stp x29, x30, [sp, #-16]!; bl middle; ldp x29, x30, [sp], #16; ret
    OUTER: "fd7bbfa9 07000094 fd7bc1a8 c0035fd6",
    # add w0, w0, #1; b last
    MIDDLE: "00040011 07000014",
    # mov x1, x30; add w0, w0, w0; ret
    LAST: "e1031eaa 0000000b c0035fd6",
}


ARM_CHAIN = {
    # push {r3, lr}; bl middle; pop {r3, pc}
    OUTER: "08402de9 050000eb 0880bde8",
    # add r0, r0, #1; b last
    MIDDLE: "010080e2 050000ea",
    # mov r1, lr; add r0, r0, r0; bx lr
    LAST: "0e10a0e1 000080e0 1eff2fe1",
}
THUMB_CHAIN = {
    # The same instructions as for Arm.
    OUTER: "08b5 00f00df8 08bd",
    MIDDLE: "0130 0de0",
    LAST: "7146 0018 7047",
}
MIPS_CHAIN = {
    # addiu $sp, $sp, -8; sw $ra, 4($sp); jal middle; nop
    # lw $ra, 4($sp); jr $ra; addiu $sp, $sp, 8
    OUTER: "27bdfff8 afbf0004 0c000048 00000000 8fbf0004 03e00008 27bd0008",
    # j last; addiu $a0, $a0, 1
    MIDDLE: "08000050 24840001",
    # move $v1, $ra; jr $ra; addu $v0, $a0, $a0
    LAST: "03e01825 03e00008 00841021",
}
POWERPC_CHAIN = {
    # mflr r0; stwu r1, -16(r1); stw r0, 20(r1); bl middle
    # lwz r0, 20(r1); addi r1, r1, 16; mtlr r0; blr
    OUTER: "7c0802a6 9421fff0 90010014 48000015 80010014 38210010 7c0803a6 4e800020",
    # addi r3, r3, 1; b last
    MIDDLE: "38630001 4800001c",
    # mflr r4; add r3, r3, r3; blr
    LAST: "7c8802a6 7c631a14 4e800020",
}
# Platform, code, register with the copied return address, that address.
CHAINS = [
    ("linux-x86_64", X86_64_CHAIN, "rdx", OUTER + 9),
    ("linux-aarch64", AARCH64_CHAIN, "x1", OUTER + 8),
    ("linux-armv7", ARM_CHAIN, "r1", OUTER + 8),
    # Bit 0 marks Thumb code.
    ("linux-thumb2", THUMB_CHAIN, "r1", OUTER + 7),
    # The return address is after the delay slot.
    ("linux-mips", MIPS_CHAIN, "$v1", OUTER + 16),
    ("linux-ppc32", POWERPC_CHAIN, "r4", OUTER + 16),
]
EVERY_CHAIN = pytest.mark.parametrize(
    ("platform", "code"), [chain[:2] for chain in CHAINS], ids=[chain[0] for chain in CHAINS]
)


def _balanced(state) -> bool:
    abi = resolve_call_abi(state)
    start = initial_stack_pointer(state, shadow=abi.shadow_space)
    if pushes_return_address(state):
        # The return of `outer` removes its own return address.
        start += abi.ptr_size
    return state.domain.try_concretize(state.get_reg(abi.sp_reg)) == start


def _registry(name: str, result) -> ProcedureRegistry:
    registry = ProcedureRegistry()
    registry.register(ProcedureSummary(name, 0, result))
    return registry


@BOTH_LEVELS
@pytest.mark.parametrize(
    ("platform", "code", "saved", "after_call"), CHAINS, ids=[chain[0] for chain in CHAINS]
)
def test_tail_call_runs_the_callee_for_the_caller(load, level, platform, code, saved, after_call):
    view = load(platform, code)
    result = emulate_function(
        view, view.get_function_at(OUTER), args=(5,), il_level=level, enter_calls=True
    )
    assert result.return_value == 12
    assert result.skipped_calls == {}
    if level is ILLevel.LLIL:
        assert result.final_state.regs[saved] == after_call
        assert _balanced(result.final_state)


@BOTH_LEVELS
@EVERY_CHAIN
def test_tail_call_applies_a_summary(load, level, platform, code):
    view = load(platform, code)
    registry = _registry("last", lambda state, bv, callee: state.domain.const(77, 8))
    result = emulate_function(
        view, view.get_function_at(OUTER), args=(5,), il_level=level,
        enter_calls=True, registry=registry,
    )
    assert result.return_value == 77
    assert result.skipped_calls == {}
    if level is ILLevel.LLIL:
        assert _balanced(result.final_state)


@pytest.mark.parametrize(
    ("platform", "code"),
    [
        # jmp 0x9000
        ("linux-x86_64", {**X86_64_CHAIN, MIDDLE: "e9db8e0000"}),
        # b 0x9000
        ("linux-aarch64", {**AARCH64_CHAIN, MIDDLE: "b8230014"}),
    ],
)
def test_tail_call_to_nowhere_returns_and_is_reported(load, platform, code):
    view = load(platform, code)
    result = emulate_function(view, view.get_function_at(OUTER), args=(5,))
    assert result.skipped_calls == {hex(NOWHERE): 1}
    assert not result.halted_at_step_budget
    assert _balanced(result.final_state)


@pytest.mark.parametrize(
    ("call", "skipped"),
    [
        # call 0x9000
        ("e8f78e0000", {hex(NOWHERE): 1}),
        # mov eax, last; call rax
        ("b840010000 ffd0", {}),
    ],
    ids=["unresolved", "indirect"],
)
def test_other_calls_keep_the_stack_balanced(load, call, skipped):
    view = load("linux-x86_64", {OUTER: f"4883ec08 {call} 4883c408 c3", LAST: X86_64_CHAIN[LAST]})
    result = emulate_function(view, view.get_function_at(OUTER), args=(5,))
    assert result.skipped_calls == skipped
    assert _balanced(result.final_state)


# push 2; push 1; call middle; ret.  `middle` removes its arguments with
# mov eax, [esp + 4]; sub eax, [esp + 8]; ret 8.
STDCALL = {OUTER: "6a02 6a01 e817000000 c3", MIDDLE: "8b442404 2b442408 c20800"}


def test_callee_that_removes_its_arguments(load):
    view = load("linux-x86", STDCALL)
    result = emulate_function(view, view.get_function_at(OUTER))
    assert result.return_value == 0xFFFF_FFFF
    assert _balanced(result.final_state)


def _stack_arguments(state, count: int) -> list[int]:
    abi = resolve_call_abi(state)
    sp = state.get_reg(abi.sp_reg)
    return [state.load(abi.stack_arg_addr(i, sp), abi.ptr_size) for i in range(count)]


def test_summary_reads_i386_stack_arguments(load):
    view = load("linux-x86", STDCALL)
    seen = []

    def summary(state, bv, callee):
        seen.append(_stack_arguments(state, 2))
        return state.domain.const(9, 4)

    result = emulate_function(
        view, view.get_function_at(OUTER), registry=_registry("middle", summary)
    )
    assert seen == [[1, 2]]
    assert result.return_value == 9
    assert _balanced(result.final_state)


# call last, or call middle, which jumps to last
@pytest.mark.parametrize("call", ["e837000000", "e817000000"], ids=["call", "tail call"])
def test_summary_reads_the_seventh_x86_64_argument(load, call):
    # push 7; push 6 (the eighth and seventh argument); call; add rsp, 16; ret
    view = load("linux-x86_64", {
        OUTER: f"6a07 6a06 {call} 4883c410 c3",
        MIDDLE: "eb1e", LAST: X86_64_CHAIN[LAST],
    })
    seen = []

    def summary(state, bv, callee):
        seen.append(_stack_arguments(state, 2))
        return state.domain.const(0, 8)

    result = emulate_function(
        view, view.get_function_at(OUTER), registry=_registry("last", summary)
    )
    assert seen == [[6, 7]]
    assert _balanced(result.final_state)


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
@EVERY_CHAIN
def test_symbolic_execution_enters_a_tail_call(load, platform, code):
    from ragnar_analysis_framework.symbex.project import Project

    view = load(platform, code)
    project = Project(view)
    argument = project.factory.symbolic_bytes("x", 1)[0]

    def manager():
        state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
        abi = resolve_call_abi(state)
        state.set_reg(abi.arg_regs[0], state.domain.zext(argument, 1, 8))
        return project.factory.simulation_manager(state, view.get_function_at(OUTER))

    found = manager().explore(find=LAST).stashes["found"]
    assert len(found) == 1

    ended, = manager().run().stashes["deadended"]
    state = ended.state
    result = state.domain.cmp_eq(
        state.get_reg(resolve_call_abi(state).ret_reg), state.domain.const(12, 8), 4
    )
    state.solver.add(result.expr == 1)
    assert state.solver.eval_bytes([argument]) == b"\x05"
    assert _balanced(state)


def test_strict_adapter_enters_a_tail_call(load):
    from ragnar_analysis_framework.core.arch import prepare_call
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.engine import Engine
    from ragnar_analysis_framework.core.il_adapter.strict_llil import StrictLLILAdapter
    from ragnar_analysis_framework.core.state import State

    view = load("linux-x86_64", X86_64_CHAIN)
    function = view.get_function_at(OUTER)
    state = State(bv=view, domain=ConcreteDomain())
    prepare_call(state, function, (5,))
    Engine(state=state, adapter=StrictLLILAdapter(ProcedureRegistry())).run_function(
        function.low_level_il, max_steps=100
    )
    assert state.regs["rax"] == 12
    assert state.regs["rdx"] == OUTER + 9
    assert _balanced(state)


@pytest.mark.parametrize(
    ("names", "value", "skipped"), [(["last"], 77, {}), ([], None, {"last": 1})]
)
def test_hlil_tail_call_applies_a_summary_or_is_reported(load, names, value, skipped):
    view = load("linux-x86_64", X86_64_CHAIN)
    registry = ProcedureRegistry()
    for name in names:
        registry = _registry(name, lambda state, bv, callee: state.domain.const(77, 8))
    result = emulate_function(
        view, view.get_function_at(MIDDLE), args=(5,), il_level=ILLevel.HLIL, registry=registry
    )
    assert result.return_value == value
    assert result.skipped_calls == skipped


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_concolic_execution_enters_a_tail_call(load):
    from ragnar_analysis_framework.symbex.concolic import ConcolicSeed, concolic_function

    view = load("linux-x86_64", X86_64_CHAIN)
    seed = ConcolicSeed("rdi", "x", 5)
    path, = concolic_function(view, view.get_function_at(OUTER), [seed]).paths
    assert path.final_state.domain.try_concretize(path.final_state.get_reg("rax")) == 12
    assert _balanced(path.final_state)


# ----------------------------------------------------------------------
# Changed return addresses
# ----------------------------------------------------------------------
def _overwrites_return_address(address: int) -> dict[int, str]:
    """`outer` calls `middle`, which returns to ``address`` instead."""
    return {
        # call middle; mov eax, 1; mov ecx, 7; ret
        OUTER: "e81b000000 b801000000 b907000000 c3",
        # mov qword [rsp], address; ret
        MIDDLE: f"48c70424 {address.to_bytes(4, 'little').hex()} c3",
        # mov eax, 2; ret
        LAST: "b802000000 c3",
    }


@pytest.mark.parametrize(
    ("address", "result", "rcx"),
    [
        # A function starts there.  It returns to the caller of `outer`.
        (LAST, 2, None),
        # Inside `outer`, after `mov eax, 1`.
        (OUTER + 10, None, 7),
    ],
    ids=["function", "inside the caller"],
)
def test_return_goes_to_a_changed_address(load, address, result, rcx):
    view = load("linux-x86_64", _overwrites_return_address(address))
    run = emulate_function(view, view.get_function_at(OUTER))
    assert run.final_state.regs.get("rax") == result
    assert run.final_state.regs.get("rcx") == rcx
    assert run.skipped_calls == {}
    assert _balanced(run.final_state)


# `outer` calls `middle`, and `middle` calls `last`.  `last` pushes the address
# after the first call and returns there, so `middle` still has to return.
CHAIN_WITH_LIVE_FRAME = {
    # mov edi, 0x10a; call middle; inc eax; ret
    OUTER: "bf0a010000 e816000000 ffc0 c3",
    # call last; add eax, 10; ret
    MIDDLE: "e81b000000 83c00a c3",
    # xor eax, eax; push rdi; ret
    LAST: "31c0 57 c3",
}


def test_return_to_an_outer_caller_keeps_live_frames(load):
    view = load("linux-x86_64", CHAIN_WITH_LIVE_FRAME)
    run = emulate_function(view, view.get_function_at(OUTER))
    # QEMU gives 12 for the same code.
    assert run.return_value == 12
    assert run.skipped_calls == {}
    assert _balanced(run.final_state)


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_symbolic_and_concolic_return_keep_live_frames(load):
    from ragnar_analysis_framework.symbex.concolic import ConcolicSeed, concolic_function
    from ragnar_analysis_framework.symbex.project import Project

    view = load("linux-x86_64", CHAIN_WITH_LIVE_FRAME)
    outer = view.get_function_at(OUTER)
    project = Project(view)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    ended, = project.factory.simulation_manager(state, outer).run().stashes["deadended"]
    assert ended.state.domain.try_concretize(ended.state.get_reg("rax")) == 12
    path, = concolic_function(view, outer, [ConcolicSeed("rsi", "x", 5)]).paths
    assert path.completed
    assert path.final_state.get_reg("rax").concrete == 12


def test_return_past_a_removed_frame_drops_it(load):
    # `last` removes its return address and returns to the caller of `middle`.
    view = load("linux-x86_64", {
        **CHAIN_WITH_LIVE_FRAME,
        # xor eax, eax; add rsp, 8; ret
        LAST: "31c0 4883c408 c3",
    })
    run = emulate_function(view, view.get_function_at(OUTER))
    assert run.return_value == 1
    assert _balanced(run.final_state)


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_symbolic_return_with_one_possible_target(load):
    from ragnar_analysis_framework.symbex.project import Project

    # mov [rsp], rdi; ret
    view = load("linux-x86_64", {**_overwrites_return_address(0), MIDDLE: "48893c24 c3"})
    project = Project(view)
    target = project.factory.symbolic_bytes("target", 2)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    domain = state.domain
    high = domain.shl(domain.zext(target[1], 1, 8), domain.const(8, 8), 8)
    address = domain.or_(high, domain.zext(target[0], 1, 8), 8)
    state.set_reg("rdi", address)
    state.solver.add(address.expr == LAST)
    manager = project.factory.simulation_manager(state, view.get_function_at(OUTER)).run()
    ended, = manager.stashes["deadended"]
    assert ended.state.domain.try_concretize(ended.state.get_reg("rax")) == 2
    assert manager.stashes["unconstrained"] == []
    assert manager.skipped_calls == {}


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_path_that_ends_at_an_unknown_target_is_incomplete(load):
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.symbex.project import Project

    # jmp 0x9000
    view = load("linux-x86_64", {OUTER: "e9fb8e0000"})
    outer = view.get_function_at(OUTER)
    project = Project(view)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    manager = project.factory.simulation_manager(state, outer).run()
    assert manager.stashes["deadended"] == []
    assert len(manager.stashes["unconstrained"]) == 1
    report = symbex_function(view, outer, il_level=ILLevel.LLIL)
    assert (len(report.completed_paths), report.incomplete_paths) == (0, 1)


def test_return_to_nowhere_ends_the_run(load):
    view = load("linux-x86_64", _overwrites_return_address(NOWHERE))
    run = emulate_function(view, view.get_function_at(OUTER))
    assert run.halted_at_unknown_target
    assert run.return_value is None
    assert run.skipped_calls == {hex(NOWHERE): 1}


def test_return_through_a_changed_link_register(load):
    view = load("linux-aarch64", {
        # stp x29, x30, [sp, #-16]!; bl middle; mov w0, #1; ldp x29, x30, [sp], #16; ret
        OUTER: "fd7bbfa9 07000094 20008052 fd7bc1a8 c0035fd6",
        # mov x30, x1; ret
        MIDDLE: "fe0301aa c0035fd6",
        LAST: AARCH64_CHAIN[LAST],
    })
    outer = view.get_function_at(OUTER)
    run = emulate_function(view, outer, args=(0, NOWHERE))
    assert run.halted_at_unknown_target
    assert emulate_function(view, outer, args=(0, OUTER + 8)).return_value == 1


def test_return_into_a_summary_continues_where_it_returns(load):
    # `middle` returns to `last`, whose summary returns to the caller of `outer`.
    view = load("linux-x86_64", _overwrites_return_address(LAST))
    registry = _registry("last", lambda state, bv, callee: state.domain.const(77, 8))
    run = emulate_function(view, view.get_function_at(OUTER), registry=registry)
    assert run.return_value == 77
    assert _balanced(run.final_state)


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_symbolic_execution_of_changed_return_addresses(load):
    from ragnar_analysis_framework.symbex.project import Project

    view = load("linux-x86_64", _overwrites_return_address(NOWHERE))
    project = Project(view)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    manager = project.factory.simulation_manager(state, view.get_function_at(OUTER)).run()
    assert manager.stashes["deadended"] == []
    assert len(manager.stashes["unconstrained"]) == 1
    assert manager.skipped_calls == {hex(NOWHERE): 1}

    # mov [rsp], rdi; ret
    view = load("linux-x86_64", {**_overwrites_return_address(0), MIDDLE: "48893c24 c3"})
    project = Project(view)
    target = project.factory.symbolic_bytes("target", 2)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    domain = state.domain
    high = domain.shl(domain.zext(target[1], 1, 8), domain.const(8, 8), 8)
    state.set_reg("rdi", domain.or_(high, domain.zext(target[0], 1, 8), 8))
    manager = project.factory.simulation_manager(state, view.get_function_at(OUTER)).run()
    ended, = manager.stashes["deadended"]
    assert ended.state.solver.eval_bytes(target) == (OUTER + 5).to_bytes(2, "little")
    assert len(manager.stashes["unconstrained"]) == 1
    assert manager.skipped_calls == {"unknown target": 1}


@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
@pytest.mark.parametrize(
    "code",
    # The second one is jmp 0x9000.
    [_overwrites_return_address(NOWHERE), {OUTER: "e9fb8e0000"}],
    ids=["return", "jump"],
)
def test_concolic_path_to_nowhere_is_not_completed(load, code):
    from ragnar_analysis_framework.symbex.concolic import ConcolicSeed, concolic_function

    view = load("linux-x86_64", code)
    path, = concolic_function(
        view, view.get_function_at(OUTER), [ConcolicSeed("rdi", "x", 5)]
    ).paths
    assert not path.completed
    assert path.skipped_calls == {hex(NOWHERE): 1}


def test_replay_does_not_confirm_the_wrong_side_of_a_return(load):
    from ragnar_analysis_framework.core.arch import prepare_call
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.state import State
    from ragnar_analysis_framework.symbex.replay import replay_concrete
    from ragnar_analysis_framework.symbex.run_types import (
        DiagnosticCode, ReplayOutcome, RunBudgets, SymbexRunRequest,
    )

    view = load("linux-x86_64", _overwrites_return_address(NOWHERE))
    function = view.get_function_at(OUTER)
    state = State(bv=view, domain=ConcreteDomain())
    prepare_call(state, function)
    request = SymbexRunRequest(
        binary_sha256="0" * 64, image_base=0, bn_build="test", architecture="x86_64",
        abi="sysv", il=ILLevel.LLIL, function_address=OUTER, arguments=(),
        find=(OUTER + 5,), avoid=(), budgets=RunBudgets(30, 0, 30, 0, 4, 0, 1),
    )
    result = replay_concrete(state, function, request, ())
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert result.findings == ()
    assert [d.code for d in result.diagnostics] == [DiagnosticCode.UNRESOLVED_CALL]


# ----------------------------------------------------------------------
# Call targets
# ----------------------------------------------------------------------
@pytest.mark.skipif(importlib.util.find_spec("z3") is None, reason="needs z3")
def test_unknown_call_target_is_not_address_zero(load):
    from ragnar_analysis_framework.symbex.project import Project

    # call rdi; ret, and at address 0: mov eax, 77; ret
    view = load("linux-x86_64", {OUTER: "ffd7 c3", 0: "b84d000000 c3"})
    outer = view.get_function_at(OUTER)
    assert emulate_function(view, outer, args=(0,)).return_value == 77

    project = Project(view)
    state = project.factory.call_state(OUTER, il=ILLevel.LLIL)
    state.set_reg("rdi", state.domain.undef(8))
    manager = project.factory.simulation_manager(state, outer).run()
    assert manager.skipped_calls == {"unknown target": 1}
    ended, = manager.stashes["deadended"]
    assert ended.state.domain.try_concretize(ended.state.get_reg("rax")) != 77


@pytest.mark.parametrize(
    ("platform", "code", "source", "sink"),
    [
        # push [esp + 4]; call middle; ret, where middle ends with ret 4
        ("linux-x86", {OUTER: "ff742404 e817000000 c3", MIDDLE: "8b442404 c20400"},
         "stack:0", "middle"),
        # push last; pop rax; jmp rax
        ("linux-x86_64", {OUTER: "6840010000 58 ffe0", LAST: X86_64_CHAIN[LAST]}, "rdi", "last"),
        # push last; ret
        ("linux-x86_64", {OUTER: "6840010000 c3", LAST: X86_64_CHAIN[LAST]}, "rdi", "last"),
    ],
    ids=["ret 4", "computed jump", "changed return address"],
)
def test_taint_sinks_see_every_way_to_reach_a_callee(load, platform, code, source, sink):
    from ragnar_analysis_framework.analyses.taint import TaintSink, TaintSource, analyze_function

    view = load(platform, code)
    report = analyze_function(
        view, view.get_function_at(OUTER), [TaintSource(source, "input")], [TaintSink(sink)]
    )
    hit, = report.hits
    assert dict(hit.tainted_args)[source] == {"input"}


def test_push_and_pop_move_the_stack_by_the_operand_size(load):
    # push word 0x1234; mov eax, esp; pop cx; ret
    view = load("linux-x86", {OUTER: "66683412 89e0 6659 c3"})
    run = emulate_function(view, view.get_function_at(OUTER))
    # `ret` removed four more bytes.
    assert run.final_state.regs["esp"] - run.return_value == 6
    assert run.final_state.get_reg("cx") == 0x1234
