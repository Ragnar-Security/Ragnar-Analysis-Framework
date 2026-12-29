"""The replay seed binds only caller-supplied inputs at the declared ABI locations."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex import _replay_state
from ragnar_analysis_framework.symbex._replay_state import InvalidReplayRequest, prepare_replay
from ragnar_analysis_framework.symbex.project import Project
from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg,
    RunBudgets,
    SolvedInput,
    SymbolicBuffer,
    SymbolicScalar,
    SymbexRunRequest,
)
from ragnar_analysis_framework.symbex.simos import STACK_TOP


BASE = 0x400000
ADDRESS = BASE + 0x20
IMAGE_END = BASE + 0x1000
BUFFER = 0x800000
LIMIT = 1 << 64
ELF = b'\x7fELF\x02\x01\x01' + b'\0' * 9 + b'\x02\0\x3e\0\x01' + b'\0' * 43
BUDGETS = RunBudgets(50, 0, 8, 8, 0, 0, 500)
INPUTS = (SolvedInput('tag', b'\x00\xff'), SolvedInput('day', 255))
SYSV_REGS = ('rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9')


class RawView:
    start = 0

    def __init__(self, data):
        self.data = data
        self.length = len(data)

    def read(self, addr, size):
        return self.data[addr:addr + size]


class ImageView:
    def __init__(self):
        self.view_type = 'ELF'
        self.image_base = BASE
        self.arch = SimpleNamespace(name='x86_64', address_size=8, stack_pointer='rsp')
        convention = SimpleNamespace(name='sysv', int_arg_regs=SYSV_REGS, int_return_reg='rax')
        self.platform = SimpleNamespace(name='linux-x86_64', default_calling_convention=convention)
        self.entry_point = BASE
        self.function = SimpleNamespace(start=ADDRESS, arch=self.arch, platform=self.platform)
        self.functions = [SimpleNamespace(start=BASE), self.function]
        self.parent_view = RawView(ELF)
        self.segments = [SimpleNamespace(start=BASE, end=IMAGE_END)]

    def get_functions_at(self, addr):
        return [fn for fn in self.functions if fn.start == addr]

    def get_function_at(self, addr):
        return next(iter(self.get_functions_at(addr)), None)


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setattr(_replay_state, '_bn_build', lambda: '5000')
    bv = ImageView()
    request = SymbexRunRequest(
        binary_sha256=sha256(ELF).hexdigest(), image_base=BASE, bn_build='5000',
        architecture='x86_64', abi='sysv', il=ILLevel.LLIL, function_address=ADDRESS,
        arguments=(SymbolicBuffer(5, 'tag', 2, BUFFER), ConcreteArg(0, LIMIT - 1),
                   SymbolicScalar(2, 'day', 8)),
        find=(ADDRESS + 1,), avoid=(ADDRESS + 2,), budgets=BUDGETS,
    )
    return Project(bv), request


def test_seeds_exact_function_sparse_registers_bytes_and_fresh_stack(replay):
    project, request = replay
    state, fn = prepare_replay(project, request, INPUTS)

    assert fn is project.bv.function
    assert isinstance(state.domain, ConcreteDomain)
    assert state.get_reg('rdi') == LIMIT - 1
    assert state.get_reg('rdx') == 255
    assert state.get_reg('r9') == BUFFER
    assert 'rsi' not in state.regs
    assert 'rcx' not in state.regs
    assert (state.memory[BUFFER], state.memory[BUFFER + 1]) == (0, 255)
    assert BUFFER + 2 not in state.memory
    sp = state.get_reg('rsp')
    assert sp == STACK_TOP - 8 and sp % 16 == 8
    assert all(state.memory[sp + byte] == 0 for byte in range(8))
    assert not state.call_stack

    state.memory[BUFFER] = 42
    state.set_reg('rdx', 0)
    fresh, _ = prepare_replay(project, request, tuple(reversed(INPUTS)))
    assert fresh.memory[BUFFER] == 0 and fresh.get_reg('rdx') == 255


@pytest.mark.parametrize('address', [ADDRESS + 1, ADDRESS])
def test_requires_unique_exact_function_start(replay, address):
    project, request = replay
    project.bv.functions.append(SimpleNamespace(start=ADDRESS))
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, replace(request, function_address=address), INPUTS)


@pytest.mark.parametrize('changes', [
    {'binary_sha256': 'a' * 64}, {'image_base': BASE + 1}, {'bn_build': '5001'},
    {'architecture': 'x86'}, {'abi': 'win64'}, {'il': ILLevel.MLIL},
    {'find': ()}, {'find': (LIMIT,)}, {'avoid': (-1,)},
    {'function_address': -1},
])
def test_rejects_invalid_request_identity_and_selectors(replay, changes):
    project, request = replay
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, replace(request, **changes), INPUTS)


@pytest.mark.parametrize('change', [
    {'max_steps': -1}, {'max_forks': True}, {'max_loop_iters': -1}, {'max_depth': -1},
    {'max_call_depth': -1}, {'max_solver_queries': -1}, {'solver_timeout_ms': 0},
    {'solver_timeout_ms': 2**32 - 1},
])
def test_rejects_invalid_budgets(replay, change):
    project, request = replay
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, replace(request, budgets=replace(BUDGETS, **change)), INPUTS)


def test_hashes_current_image_bytes_not_cached_or_named_file(replay):
    project, request = replay
    prepare_replay(project, request, INPUTS)
    project.bv.parent_view.data = ELF[:-1] + b'\x01'
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, request, INPUTS)


def test_rejects_truncated_raw_read_even_if_the_prefix_matches(replay):
    project, request = replay
    project.bv.parent_view.length += 1
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, request, INPUTS)


@pytest.mark.parametrize('changes', [(4, 1), (5, 2), (7, 9), (18, 0xB7)])
def test_rejects_raw_bytes_inconsistent_with_elf_linux_x64(replay, changes):
    project, request = replay
    offset, byte = changes
    data = ELF[:offset] + bytes((byte,)) + ELF[offset + 1:]
    project.bv.parent_view = RawView(data)
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, replace(request, binary_sha256=sha256(data).hexdigest()), INPUTS)


@pytest.mark.parametrize('field,value', [
    ('view_type', 'PE'), ('platform', SimpleNamespace(name='windows-x86_64')),
    ('arch', SimpleNamespace(name='x86_64', address_size=4)),
])
def test_rejects_incompatible_loaded_view_metadata(replay, field, value):
    project, request = replay
    setattr(project.bv, field, value)
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, request, INPUTS)


@pytest.mark.parametrize('override', [
    SimpleNamespace(name='win64', int_arg_regs=('rcx', 'rdx', 'r8', 'r9'), int_return_reg='rax'),
    SimpleNamespace(name='sysv', int_arg_regs=tuple(reversed(SYSV_REGS)), int_return_reg='rax'),
    SimpleNamespace(name='sysv', int_arg_regs=SYSV_REGS, int_return_reg='rdx'),
    SimpleNamespace(name='sysv', int_arg_regs=SYSV_REGS, int_return_reg='rax',
                    stack_reserved_for_arg_regs=True),
    SimpleNamespace(name='sysv'),
])
def test_rejects_incompatible_or_unverifiable_function_convention(replay, override):
    project, request = replay
    project.bv.function.calling_convention = override
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, request, INPUTS)


@pytest.mark.parametrize(('arg', 'extra', 'reason'), [
    (ConcreteArg(-1, 1), (), 'slot'),
    (ConcreteArg(6, 1), (), 'slot'),
    (ConcreteArg(True, 1), (), 'slot'),
    (ConcreteArg(3, -1), (), 'uint64'),
    (ConcreteArg(3, LIMIT), (), 'uint64'),
    (ConcreteArg(3, True), (), 'uint64'),
    (SymbolicScalar(3, '', 8), (), 'input name'),
    (SymbolicScalar(3, 'day', 8), (), 'input name'),
    (SymbolicScalar(3, 'new', 0), (SolvedInput('new', 0),), 'width'),
    (SymbolicScalar(3, 'new', 65), (SolvedInput('new', 0),), 'width'),
    (SymbolicBuffer(3, 'new', 0, BUFFER - 1), (SolvedInput('new', b''),), 'address range'),
])
def test_rejects_invalid_argument_declarations(replay, arg, extra, reason):
    project, request = replay
    updated = replace(request, arguments=request.arguments + (arg,))
    with pytest.raises(InvalidReplayRequest, match=reason):
        prepare_replay(project, updated, INPUTS + extra)


def test_rejects_duplicate_slots(replay):
    project, request = replay
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, replace(request, arguments=request.arguments + (ConcreteArg(2, 1),)),
                       INPUTS)


@pytest.mark.parametrize(('bits', 'value'), [(1, 1), (64, LIMIT - 1)])
def test_accepts_unsigned_scalar_width_boundaries(replay, bits, value):
    project, request = replay
    updated = replace(request, arguments=(SymbolicScalar(0, 'scalar', bits),))
    state, _ = prepare_replay(project, updated, (SolvedInput('scalar', value),))
    assert state.get_reg('rdi') == value


def test_accepts_explicit_concrete_only_replay(replay):
    project, request = replay
    updated = replace(request, arguments=(ConcreteArg(4, 0x100000001),))
    state, _ = prepare_replay(project, updated, ())
    assert state.get_reg('r8') == 0x100000001


@pytest.mark.parametrize('inputs', [
    INPUTS[:1], INPUTS + (SolvedInput('extra', 1),), INPUTS + (INPUTS[1],),
    (INPUTS[0], SolvedInput('day', -1)), (INPUTS[0], SolvedInput('day', 256)),
    (INPUTS[0], SolvedInput('day', True)), (INPUTS[0], SolvedInput('day', b'\xff')),
    (SolvedInput('tag', b'\xff'), INPUTS[1]), (SolvedInput('tag', b'\x00\xff\x00'), INPUTS[1]),
    (SolvedInput('tag', bytearray(b'\x00\xff')), INPUTS[1]),
])
def test_rejects_missing_surplus_duplicate_or_mistyped_values(replay, inputs):
    project, request = replay
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(project, request, inputs)


@pytest.mark.parametrize('address', [
    BUFFER + 1, IMAGE_END - 1, STACK_TOP - 8, STACK_TOP - 256, LIMIT - 1, -1,
])
def test_rejects_overlapping_or_out_of_bounds_buffers(replay, address):
    project, request = replay
    args = request.arguments + (SymbolicBuffer(4, 'other', 2, address),)
    with pytest.raises(InvalidReplayRequest):
        prepare_replay(
            project, replace(request, arguments=args), INPUTS + (SolvedInput('other', b'ab'),),
        )


def test_accepts_touching_ranges_and_last_address(replay):
    project, request = replay
    args = (
        SymbolicBuffer(0, 'outside', 2, IMAGE_END),
        SymbolicBuffer(1, 'adjacent', 1, IMAGE_END + 2),
        SymbolicBuffer(2, 'last', 1, LIMIT - 1),
    )
    inputs = (SolvedInput('outside', b'ab'), SolvedInput('adjacent', b'c'),
              SolvedInput('last', b'z'))
    state, _ = prepare_replay(project, replace(request, arguments=args), inputs)
    assert state.get_reg('rdi') == IMAGE_END
    assert state.get_reg('rsi') == IMAGE_END + 2
    assert state.get_reg('rdx') == LIMIT - 1
    assert state.memory[IMAGE_END + 2] == ord('c')
    assert state.memory[LIMIT - 1] == ord('z')
    assert LIMIT not in state.memory
