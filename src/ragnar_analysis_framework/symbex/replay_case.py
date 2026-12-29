"""Versioned interchange for one explicit replay, shared by the CLI and sidebar."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ._replay_state import _bind_inputs, _image_identity, _validate_request
from .run_types import ConcreteArg, RunBudgets, SolvedInput, SymbolicBuffer, SymbolicScalar, SymbexRunRequest

DEFAULT_BUDGETS = RunBudgets(max_steps=4096, max_forks=32, max_loop_iters=64, max_depth=32,
                            max_call_depth=8, max_solver_queries=64, solver_timeout_ms=500)
_ARGUMENT_TYPES = {'concrete': ConcreteArg, 'scalar': SymbolicScalar, 'buffer': SymbolicBuffer}


@dataclass(frozen=True)
class ReplayCase:
    request: SymbexRunRequest
    inputs: tuple[SolvedInput, ...]

    def __post_init__(self) -> None:
        # Offline checks only. The runner independently checks the actual view, ABI and memory map.
        _validate_request(self.request)
        _bind_inputs(self.request, self.inputs, reserved=[], slot_count=6)
        by_name = {item.name: item for item in self.inputs}
        # Imported names must survive the line-based CLI/sidebar argument syntax.
        if any(':' in name or name.splitlines() != [name] for name in by_name):
            raise ValueError('replay input names cannot contain colons or line breaks')
        object.__setattr__(self, 'inputs', tuple(by_name[arg.name] for arg in self.request.arguments
                                                 if not isinstance(arg, ConcreteArg)))


def dump_case(case: ReplayCase) -> str:
    values = {v.name: v.value.hex() if isinstance(v.value, bytes) else v.value for v in case.inputs}
    return json.dumps({'schema_version': 1, 'request': case.request.to_dict(), 'inputs': values},
                      indent=2, sort_keys=True) + '\n'


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate replay document key: {key}')
        result[key] = value
    return result


def load_case(text: str) -> ReplayCase:
    """Decode a saved case without consulting or rebinding to the currently open view."""
    data = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or set(data) != {'schema_version', 'request', 'inputs'}:
        raise ValueError('expected a replay case with schema_version, request and inputs')
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('unsupported replay case schema_version')
    raw, values = data['request'], data['inputs']
    if not isinstance(raw, dict) or not isinstance(values, dict):
        raise ValueError('request and inputs must be JSON objects')
    if not isinstance(raw.get('arguments'), list):
        raise ValueError('arguments must be a list of replay declarations')
    try:
        declarations = []
        for entry in raw['arguments']:
            factory = _ARGUMENT_TYPES[entry['kind']]
            declarations.append(factory(**{k: v for k, v in entry.items() if k != 'kind'}))
        for key in ('find', 'avoid'):
            if not isinstance(raw[key], list) or not all(type(addr) is int for addr in raw[key]):
                raise ValueError(f'{key} must be a list of machine addresses')
        request = SymbexRunRequest(**{**raw, 'il': ILLevel(raw['il']), 'arguments': tuple(declarations),
                                      'budgets': RunBudgets(**raw['budgets'])})
        buffers = {arg.name for arg in declarations if isinstance(arg, SymbolicBuffer)}
        bindings = tuple(SolvedInput(k, bytes.fromhex(v) if k in buffers else v)
                         for k, v in values.items())
        return ReplayCase(request, bindings)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'malformed replay case: {exc}') from exc


def _parse_argument(text: str):
    parts = text.split(':')
    try:
        slot = int(parts[0], 0)
        if len(parts) == 3 and parts[1] == 'int':
            return ConcreteArg(slot, int(parts[2], 0)), None
        if len(parts) == 5:
            _, kind, name, width_or_address, value = parts
            if kind == 'scalar':
                return SymbolicScalar(slot, name, int(width_or_address, 0)), SolvedInput(name, int(value, 0))
            if kind == 'buffer':
                content = bytes.fromhex(value)
                return SymbolicBuffer(slot, name, len(content), int(width_or_address, 0)), SolvedInput(name, content)
    except ValueError as exc:
        raise ValueError(f'invalid replay argument {text!r}: {exc}') from exc
    raise ValueError('use SLOT:int:VALUE, SLOT:scalar:NAME:BITS:VALUE or SLOT:buffer:NAME:ADDRESS:HEX')


def build_case(bv, *, function: str | int, find: Sequence[int], avoid: Sequence[int] = (),
               arguments: Sequence[str] = (), budgets: RunBudgets = DEFAULT_BUDGETS) -> ReplayCase:
    """Bind a new case to this image; imports must use load_case instead."""
    if isinstance(function, str):
        matches = bv.get_functions_by_name(function)
        if len(matches) != 1:
            raise ValueError(f'{function!r} matched {len(matches)} functions; specify the exact start address')
        function = matches[0].start
    args, inputs = [], []
    for text in arguments:
        arg, binding = _parse_argument(text)
        args.append(arg)
        if binding is not None:
            inputs.append(binding)
    digest, base, build = _image_identity(bv)
    request = SymbexRunRequest(binary_sha256=digest, image_base=base, bn_build=build,
                               architecture='x86_64', abi='sysv', il=ILLevel.LLIL,
                               function_address=function, arguments=tuple(args),
                               find=tuple(find), avoid=tuple(avoid), budgets=budgets)
    return ReplayCase(request, tuple(inputs))
