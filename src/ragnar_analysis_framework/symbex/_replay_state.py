"""Validate a function replay request and seed a fresh concrete call frame."""
from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, TypeGuard

from ragnar_analysis_framework.core.arch import endianness_of
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.identity import binary_sha256, raw_backing
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.state import State
from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg,
    RunBudgets,
    SolvedInput,
    SymbolicBuffer,
    SymbolicScalar,
    SymbexRunRequest,
)
from ragnar_analysis_framework.symbex.simos import STACK_TOP

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function

    from ragnar_analysis_framework.symbex.project import Project
    from ragnar_analysis_framework.symbex.simos import CallingConvention


_ADDRESS_LIMIT = 1 << 64
# Reserve the same amount below the entry SP as the symbolic driver stack hint.
_STACK_WINDOW = 1 << 20


class InvalidReplayRequest(ValueError):
    """The replay request, view, or supplied input bindings are incompatible."""


def _uint(value: object, limit: int = _ADDRESS_LIMIT) -> TypeGuard[int]:
    return type(value) is int and 0 <= value < limit


def _name(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _validate_request(request: SymbexRunRequest) -> None:
    if request.architecture != 'x86_64' or request.abi != 'sysv':
        raise InvalidReplayRequest('Replay requires the x86_64 SysV ABI')
    if request.il is not ILLevel.LLIL:
        raise InvalidReplayRequest('Replay requires LLIL')
    if not _uint(request.image_base) or not _uint(request.function_address):
        raise InvalidReplayRequest('Image base and function address must fit uint64')
    if not request.find:
        raise InvalidReplayRequest('Replay requires a nonempty find set')
    if any(not _uint(addr) for addresses in (request.find, request.avoid) for addr in addresses):
        raise InvalidReplayRequest('Find and avoid addresses must be unsigned 64-bit integers')
    if not isinstance(request.budgets, RunBudgets):
        raise InvalidReplayRequest('Replay requires run budgets')
    for field in fields(RunBudgets):
        value = getattr(request.budgets, field.name)
        if field.name == 'solver_timeout_ms':
            if not _uint(value, (1 << 32) - 1) or value == 0:
                raise InvalidReplayRequest('Solver timeout must be a finite positive millisecond count')
        elif type(value) is not int or value < 0:
            raise InvalidReplayRequest(f'{field.name} must be a nonnegative integer')


def _bn_build() -> str:
    from binaryninja import core_build_id

    return str(core_build_id())


def _image_identity(bv: BinaryView) -> tuple[str, int, str]:
    """Return the digest of the view's raw backing bytes, effective base, and BN build ID."""
    try:
        raw = raw_backing(bv)
        header = raw.read(raw.start, 64)
        if not isinstance(header, bytes) or len(header) != 64:
            raise ValueError('Raw image is missing a complete ELF64 header')
        if (not header.startswith(b'\x7fELF\x02\x01\x01')
                or header[7] not in (0, 3) or header[18:20] != b'\x3e\0'):
            raise ValueError('Raw image is not a little-endian Linux x86-64 ELF')
        digest = binary_sha256(bv)
    except ValueError as exc:
        raise InvalidReplayRequest(str(exc)) from exc
    return digest, bv.image_base, _bn_build()


def _validate_arch(arch, label: str) -> None:
    if (
        getattr(arch, 'name', None) != 'x86_64'
        or getattr(arch, 'address_size', 8) != 8
        or getattr(arch, 'stack_pointer', 'rsp') != 'rsp'
    ):
        raise InvalidReplayRequest(f'{label} must use the x86_64 architecture')


def _validate_convention(convention, cc: CallingConvention, label: str) -> None:
    if convention is None:
        return
    regs = getattr(convention, 'int_arg_regs', None)
    if (
        getattr(convention, 'name', 'sysv') != 'sysv'
        or not isinstance(regs, (list, tuple))
        or tuple(regs) != cc.arg_regs
        or getattr(convention, 'int_return_reg', None) != cc.ret_reg
        or getattr(convention, 'stack_reserved_for_arg_regs', False)
        or getattr(convention, 'stack_adjusted_on_return', False)
    ):
        raise InvalidReplayRequest(f'{label} calling convention is not x86_64 SysV')
    arch = getattr(convention, 'arch', None)
    if arch is not None:
        _validate_arch(arch, label)


def _select_function(project: Project, address: int) -> Function:
    bv = project.bv
    if getattr(bv, 'view_type', None) != 'ELF':
        raise InvalidReplayRequest('Replay requires an ELF BinaryView')
    platform = getattr(bv, 'platform', None)
    if getattr(platform, 'name', None) != 'linux-x86_64':
        raise InvalidReplayRequest('Replay requires the Linux x86_64 platform')
    _validate_arch(getattr(bv, 'arch', None), 'BinaryView')
    if getattr(bv, 'address_size', 8) != 8:
        raise InvalidReplayRequest('Replay requires a 64-bit BinaryView')

    lookup = getattr(bv, 'get_functions_at', None)
    # get_function_at() prefers one platform and would hide ambiguous starts.
    if lookup is None:
        raise InvalidReplayRequest('BinaryView does not support exact function lookup')
    matches = [fn for fn in lookup(address) if fn.start == address]
    if len(matches) != 1:
        raise InvalidReplayRequest(f'Expected one exact function at {address:#x}; got {len(matches)}')
    function = matches[0]
    fn_platform = getattr(function, 'platform', None)
    if fn_platform is not None and getattr(fn_platform, 'name', None) != platform.name:
        raise InvalidReplayRequest('Function platform does not match the Linux x86_64 view')
    fn_arch = getattr(function, 'arch', None)
    if fn_arch is not None:
        _validate_arch(fn_arch, 'Function')
    cc = project.simos.cc
    _validate_convention(getattr(platform, 'default_calling_convention', None), cc, 'Platform')
    _validate_convention(getattr(function, 'calling_convention', None), cc, 'Function')
    return function


def _overlaps(start: int, end: int, other_start: int, other_end: int) -> bool:
    return start < other_end and other_start < end


def _image_ranges(bv: BinaryView) -> list[tuple[int, int]]:
    segments = getattr(bv, 'segments', None)
    if segments is None:
        raise InvalidReplayRequest('BinaryView does not expose loaded image segments')
    ranges = []
    for segment in segments:
        start, end = segment.start, segment.end
        if not _uint(start) or not _uint(end, _ADDRESS_LIMIT + 1) or end < start:
            raise InvalidReplayRequest('BinaryView has an invalid segment range')
        if start < end:
            ranges.append((start, end))
    return ranges


def _bind_inputs(
    request: SymbexRunRequest,
    inputs: tuple[SolvedInput, ...],
    reserved: list[tuple[int, int]],
    slot_count: int,
) -> list[tuple[int, int, bytes | None]]:
    values: dict[str, int | bytes] = {}
    for item in inputs:
        if not isinstance(item, SolvedInput) or not _name(item.name):
            raise InvalidReplayRequest('Every supplied value must be a named SolvedInput')
        if item.name in values:
            raise InvalidReplayRequest(f'Duplicate supplied input: {item.name!r}')
        values[item.name] = item.value

    bindings: list[tuple[int, int, bytes | None]] = []
    slots: set[int] = set()
    names: set[str] = set()
    for arg in request.arguments:
        if not isinstance(arg, (ConcreteArg, SymbolicScalar, SymbolicBuffer)):
            raise InvalidReplayRequest('Unknown argument declaration')
        if not _uint(arg.slot, slot_count) or arg.slot in slots:
            raise InvalidReplayRequest(f'Argument slot {arg.slot!r} is invalid or duplicated')
        slots.add(arg.slot)

        if isinstance(arg, ConcreteArg):
            if not _uint(arg.value):
                raise InvalidReplayRequest(f'Concrete argument {arg.slot} must fit uint64')
            bindings.append((arg.slot, arg.value, None))
            continue

        if not _name(arg.name) or arg.name in names:
            raise InvalidReplayRequest(f'Symbolic input name {arg.name!r} is invalid or duplicated')
        names.add(arg.name)
        if arg.name not in values:
            raise InvalidReplayRequest(f'Missing supplied input: {arg.name!r}')
        value = values.pop(arg.name)
        if isinstance(arg, SymbolicScalar):
            if type(arg.bits) is not int or not 1 <= arg.bits <= 64:
                raise InvalidReplayRequest(f'Scalar {arg.name!r} width must be 1 to 64 bits')
            if not _uint(value, 1 << arg.bits):
                raise InvalidReplayRequest(f'Scalar {arg.name!r} must fit unsigned {arg.bits} bits')
            bindings.append((arg.slot, value, None))
            continue

        if (
            not _uint(arg.address)
            or type(arg.length) is not int
            or not 0 < arg.length <= _ADDRESS_LIMIT - arg.address
        ):
            raise InvalidReplayRequest(f'Buffer {arg.name!r} has an invalid 64-bit address range')
        if not isinstance(value, bytes) or len(value) != arg.length:
            raise InvalidReplayRequest(f'Buffer {arg.name!r} requires exactly {arg.length} bytes')
        end = arg.address + arg.length
        if any(_overlaps(arg.address, end, lo, hi) for lo, hi in reserved):
            raise InvalidReplayRequest(
                f'Buffer {arg.name!r} overlaps the image, stack, or another buffer',
            )
        reserved.append((arg.address, end))
        bindings.append((arg.slot, arg.address, value))

    if values:
        raise InvalidReplayRequest(f'Undeclared supplied inputs: {sorted(values)!r}')
    return bindings


def prepare_replay(
    project: Project,
    request: SymbexRunRequest,
    inputs: tuple[SolvedInput, ...],
) -> tuple[State[int], Function]:
    """Bind exactly the supplied values to SysV registers and buffers without executing IL."""
    _validate_request(request)
    function = _select_function(project, request.function_address)
    bv = project.bv
    actual = _image_identity(bv)
    if actual != (request.binary_sha256, request.image_base, request.bn_build):
        raise InvalidReplayRequest('Request digest, image base, or Binary Ninja build does not match')

    cc = project.simos.cc
    sp = STACK_TOP - cc.ptr_size
    stack_start = sp - _STACK_WINDOW
    reserved = _image_ranges(bv)
    if any(_overlaps(stack_start, STACK_TOP, lo, hi) for lo, hi in reserved):
        raise InvalidReplayRequest('Loaded image overlaps the reserved replay stack')
    reserved.append((stack_start, STACK_TOP))
    bindings = _bind_inputs(request, inputs, reserved, len(cc.arg_regs))

    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    if endianness_of(state) != 'little':
        raise InvalidReplayRequest('Replay requires a little-endian BinaryView')
    cc.set_stack_pointer(state, sp)
    # The outer return pops a mapped slot; no caller frame is executed.
    state.store(sp, 0, cc.ptr_size)
    memory = state.memory
    for slot, reg_value, data in bindings:
        cc.set_arg(state, slot, reg_value)
        if data is not None:
            for offset, byte in enumerate(data):
                memory[reg_value + offset] = byte
    return state, function
