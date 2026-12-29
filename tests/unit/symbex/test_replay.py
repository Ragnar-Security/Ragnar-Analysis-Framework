"""BN-free tests at the concrete replay boundary, with real engine stepping."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.procedures import ProcedureRegistry, ProcedureSummary
from ragnar_analysis_framework.core.state import State
from ragnar_analysis_framework.symbex.replay import replay_concrete
from ragnar_analysis_framework.symbex.run_types import (
    Certainty,
    DiagnosticCode,
    ReplayOutcome,
    RunBudgets,
    RunStatus,
    SolvedInput,
    StopReason,
    SymbolicScalar,
    SymbexRunRequest,
)

_ENTRY = 0x1000
_GOAL = 0x1008
_HELPER = 0x2000


def _inst(op, address=None, **fields):
    return SimpleNamespace(operation=SimpleNamespace(name=f'LLIL_{op}'), address=address, **fields)


def _reg(name):
    return _inst('REG', src=SimpleNamespace(name=name), size=8)


def _set(address, value):
    return _inst('SET_REG', address, dest=SimpleNamespace(name='rax'), src=value, size=8)


def _const(value):
    return _inst('CONST', constant=value, size=8)


def _call():
    return _inst('CALL', _ENTRY, dest=_inst('CONST_PTR', constant=_HELPER, size=8))


class _LLIL(list):
    pass


def _function(*instructions, name='entry', start=_ENTRY):
    il = _LLIL(instructions)
    function = SimpleNamespace(name=name, start=start, low_level_il=il)
    il.source_function = function
    return function


def _state(**registers):
    regs = {name: SimpleNamespace(size=8, full_width_reg=name, offset=0)
            for name in ('rax', 'rbx', 'rsp')}
    arch = SimpleNamespace(address_size=8, regs=regs, stack_pointer='rsp', link_reg=None)
    registers.setdefault('rsp', 0x7000)
    return State(bv=SimpleNamespace(arch=arch), domain=ConcreteDomain(), regs=registers)


def _request(*, find=(_GOAL,), avoid=(), steps=1000, visits=1000, calls=4, arguments=()):
    return SymbexRunRequest(
        binary_sha256='0' * 64, image_base=_ENTRY, bn_build='unit', architecture='x86_64',
        abi='sysv', il=ILLevel.LLIL, function_address=_ENTRY, arguments=arguments,
        find=find, avoid=avoid,
        budgets=RunBudgets(steps, 0, visits, 0, calls, 0, 1),
    )


@pytest.mark.parametrize('value', [0, 3])
def test_only_supplied_value_is_replayed_and_goal_instruction_is_not_executed(value):
    cond = _inst('CMP_E', operands=[_reg('rax'), _const(3)], size=8)
    function = _function(
        _inst('IF', _ENTRY, condition=cond, true=2, false=1),
        _inst('RET', _ENTRY + 4),
        _set(_GOAL, _const(99)),
    )
    state = _state(rax=value)
    model = (SolvedInput('day', value),)
    result = replay_concrete(
        state, function, _request(arguments=(SymbolicScalar(0, 'day', 64),)), model,
    )

    assert state.regs['rax'] == value
    assert (result.progress.forks, result.progress.solver_queries) == (0, 0)
    assert result.stop_reason == StopReason.REPLAY_FINISHED
    assert not result.search_complete
    if value == 3:
        assert result.status == RunStatus.FOUND
        assert result.replay_outcome == ReplayOutcome.MATCHED
        assert result.progress.steps == 1
        finding, = result.findings
        assert (finding.target_address, finding.model, finding.certainty) == (
            _GOAL, model, Certainty.CONFIRMED,
        )
    else:
        assert result.status == RunStatus.INCOMPLETE
        assert result.replay_outcome == ReplayOutcome.MISMATCH
        assert (result.progress.steps, result.progress.deadended) == (2, 1)
        assert result.findings == ()


def test_undeclared_read_before_avoid_is_not_a_clean_mismatch():
    function = _function(_set(_ENTRY, _reg('rax')), _inst('NOP', _HELPER))
    result = replay_concrete(_state(), function, _request(avoid=(_HELPER,)), ())

    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert result.progress.avoided == 1
    assert [d.code for d in result.diagnostics] == [DiagnosticCode.UNDECLARED_SYMBOLIC_READ]


def test_avoid_takes_precedence_over_find_at_the_same_entry_instruction():
    state = _state(rax=1)
    function = _function(_set(_ENTRY, _const(2)))
    result = replay_concrete(state, function, _request(find=(_ENTRY,), avoid=(_ENTRY,)), ())

    assert state.regs['rax'] == 1
    assert result.findings == ()
    assert result.replay_outcome == ReplayOutcome.MISMATCH
    assert (result.progress.steps, result.progress.avoided) == (0, 1)
    diagnostic, = result.diagnostics
    assert (diagnostic.code, diagnostic.machine_address) == (DiagnosticCode.REPLAY_MISMATCH, _ENTRY)


def test_entry_goal_can_be_observed_without_any_step_budget():
    function = _function(_inst('UNIMPL', _ENTRY))
    result = replay_concrete(_state(), function, _request(find=(_ENTRY,), steps=0, visits=0), ())

    assert result.replay_outcome == ReplayOutcome.MATCHED
    assert (result.progress.steps, result.progress.found, result.progress.unsupported) == (0, 1, 0)


def test_goal_already_reached_at_step_budget_boundary_counts_as_observed():
    function = _function(_inst('NOP', _ENTRY), _inst('UNIMPL', _GOAL))
    result = replay_concrete(_state(), function, _request(steps=1), ())

    assert result.replay_outcome == ReplayOutcome.MATCHED
    assert (result.progress.steps, result.progress.unsupported, result.progress.cutoff) == (1, 0, 0)


def test_cancellation_before_initial_step_wins_over_entry_goal():
    snapshots = []
    function = _function(_inst('NOP', _ENTRY))
    result = replay_concrete(
        _state(), function, _request(find=(_ENTRY,)), (),
        is_cancelled=lambda: True, on_progress=snapshots.append,
    )

    assert result.status == RunStatus.CANCELLED
    assert result.replay_outcome == ReplayOutcome.NOT_RUN
    assert (result.progress.steps, result.progress.cancelled) == (0, 1)
    assert result.findings == ()
    assert snapshots == [result.progress]


def test_cancellation_between_steps_wins_over_newly_reached_goal():
    state = _state(rax=1)
    function = _function(_set(_ENTRY, _const(2)), _inst('NOP', _GOAL))
    result = replay_concrete(
        state, function, _request(), (), is_cancelled=lambda: state.regs['rax'] == 2,
    )

    assert result.stop_reason == StopReason.CANCELLED
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.cancelled) == (1, 1)
    assert result.findings == ()


@pytest.mark.parametrize(('steps', 'visits'), [(2, 10), (10, 2)])
def test_step_and_loop_budgets_are_inconclusive_not_mismatch(steps, visits):
    function = _function(_inst('GOTO', _ENTRY, dest=0))
    result = replay_concrete(_state(), function, _request(steps=steps, visits=visits), ())

    assert result.stop_reason == StopReason.BUDGET_LIMIT
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.cutoff) == (2, 1)
    assert result.findings == ()
    diagnostic, = result.diagnostics
    assert (diagnostic.code, diagnostic.il_index) == (DiagnosticCode.BUDGET_CUTOFF, 0)


def test_call_budget_prevents_entry_into_callee():
    state = _state()
    callee = _function(_inst('RET', _HELPER), name='local', start=_HELPER)
    state.bv.get_function_at = {callee.start: callee}.get
    function = _function(_call(), _inst('RET', _GOAL))
    result = replay_concrete(state, function, _request(find=(_HELPER,), calls=0), ())

    assert result.stop_reason == StopReason.BUDGET_LIMIT
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.cutoff) == (1, 1)
    assert not state.call_stack
    assert result.findings == ()


def test_local_call_uses_independent_loop_scope_and_saves_the_return_address():
    state = _state()
    callee = _function(_inst('RET', _HELPER, dest=_inst('POP', size=8)), name='local', start=_HELPER)
    state.bv.get_function_at = {callee.start: callee}.get
    result = replay_concrete(
        state, _function(_call(), _inst('NOP', _GOAL)), _request(visits=1), (),
    )

    assert result.replay_outcome == ReplayOutcome.MATCHED
    assert result.progress.steps == 2
    finding, = result.findings
    assert finding.certainty == Certainty.CONFIRMED
    assert finding.diagnostics == ()
    assert result.diagnostics == ()
    assert state.regs['rsp'] == 0x7000


def test_registered_summary_is_refused_even_when_callee_has_llil():
    def forbidden(*_args):
        pytest.fail('opaque procedure summaries must not be invoked')

    state = _state()
    callee = _function(_inst('RET', _HELPER), name='hooked', start=_HELPER)
    state.bv.get_function_at = {callee.start: callee}.get
    registry = ProcedureRegistry()
    registry.register(ProcedureSummary('hooked', 0, forbidden))
    result = replay_concrete(
        state, _function(_call(), _inst('NOP', _GOAL)), _request(), (), registry=registry,
    )

    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.unsupported) == (1, 1)
    assert result.findings == ()
    diagnostic, = result.diagnostics
    assert diagnostic.code == DiagnosticCode.SUMMARY_APPROXIMATION


def test_unsupported_instruction_preserves_notices_from_earlier_operands():
    rhs = _inst('ADD', size=8, operands=[_reg('rbx'), _inst('UNIMPL', size=8)])
    function = _function(_set(_ENTRY, rhs), _inst('RET', _GOAL))
    result = replay_concrete(_state(), function, _request(), ())

    assert result.status == RunStatus.INCOMPLETE
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.unsupported, result.progress.errored) == (1, 1, 0)
    assert result.findings == ()
    assert [(d.code, d.path_id, d.function_address, d.il_index, d.machine_address)
            for d in result.diagnostics] == [
        (DiagnosticCode.UNDECLARED_SYMBOLIC_READ, 0, _ENTRY, 0, _ENTRY),
        (DiagnosticCode.UNSUPPORTED_IL, 0, _ENTRY, 0, _ENTRY),
    ]


def test_unexpected_binary_view_error_is_not_classified_as_unsupported():
    def broken_lookup(_address):
        raise RuntimeError('backend disconnected')

    state = _state()
    state.bv.get_function_at = broken_lookup
    result = replay_concrete(state, _function(_call()), _request(), ())

    assert result.status == RunStatus.ERROR
    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.steps, result.progress.unsupported, result.progress.errored) == (1, 0, 1)
    diagnostic, = result.diagnostics
    assert diagnostic.code == DiagnosticCode.EXECUTION_ERROR
    assert 'backend disconnected' in diagnostic.message


def test_progress_is_batched_then_reports_an_immutable_terminal_snapshot():
    snapshots = []
    straight_line = [_inst('NOP', _ENTRY) for _ in range(150)]
    function = _function(*straight_line, _inst('NOP', _GOAL))
    result = replay_concrete(_state(), function, _request(), (), on_progress=snapshots.append)

    assert 1 < len(snapshots) < 150
    assert [p.steps for p in snapshots] == sorted({p.steps for p in snapshots})
    assert all(p.active == 1 and p.found == 0 for p in snapshots[:-1])
    assert snapshots[-1] == result.progress
    assert (result.progress.steps, result.progress.active, result.progress.found) == (150, 0, 1)
    with pytest.raises(FrozenInstanceError):
        snapshots[0].active = 2


def test_missing_cursor_address_cannot_certify_a_later_hit():
    function = _function(_inst('NOP'), _inst('NOP', _GOAL))
    result = replay_concrete(_state(), function, _request(), ())

    assert result.replay_outcome == ReplayOutcome.INCONCLUSIVE
    assert (result.progress.unsupported, result.progress.found) == (1, 0)
    assert result.findings == ()
