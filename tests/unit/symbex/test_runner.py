"""Public runner: one explicit input set, fresh concrete state and no solver."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg, RunBudgets, SolvedInput, SymbolicScalar, SymbexRunRequest,
)
from ragnar_analysis_framework.symbex.runner import run_symbex


def inst(op, **attrs):
    return NS(operation=NS(name='LLIL_' + op), **attrs)


@pytest.fixture
def example(monkeypatch):
    from ragnar_analysis_framework.symbex import _replay_state
    from ragnar_analysis_framework.symbex.project import Project

    digest = '1' * 64
    monkeypatch.setattr(_replay_state, '_image_identity', lambda bv: (digest, 0x1000, '5000'))
    regs = {r: NS(size=8, full_width_reg=r, offset=0)
            for r in ('rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9', 'rax', 'rsp')}
    arch = NS(name='x86_64', address_size=8, stack_pointer='rsp', regs=regs)
    cc = NS(name='sysv', int_arg_regs=['rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9'], int_return_reg='rax')
    platform = NS(name='linux-x86_64', default_calling_convention=cc)
    decision = inst('CMP_E', size=8, operands=[inst('REG', src=NS(name='rdi'), size=8),
                                               inst('CONST', size=8, constant=3)])
    fn = NS(start=0x1000, name='weekday', arch=arch, platform=platform, calling_convention=cc,
            low_level_il=[inst('IF', condition=decision, true=1, false=2, address=0x1000),
                          inst('NOP', address=0x1001), inst('NOP', address=0x1002)])
    bv = NS(view_type='ELF', platform=platform, arch=arch, image_base=0x1000, start=0x1000,
            entry_point=0x1000, address_size=8, functions=[fn],
            segments=[NS(start=0x1000, end=0x1100)],
            get_functions_at=lambda addr: [fn] if addr == fn.start else [])
    request = SymbexRunRequest(binary_sha256=digest, bn_build='5000',
                              image_base=0x1000, architecture='x86_64', abi='sysv', il=ILLevel.LLIL,
                              function_address=fn.start, find=(0x1001,), avoid=(0x1002,),
                              arguments=(SymbolicScalar(0, 'day', 8),),
                              budgets=RunBudgets(8, 4, 3, 4, 2, 3, 500))
    return Project(bv), request


def test_runner_never_searches_for_missing_day(example):
    project, request = example
    result = run_symbex(project, request)
    assert result.status == 'ERROR'
    assert result.replay_outcome == 'NOT_RUN'
    assert result.progress.solver_queries == result.progress.steps == 0


def test_independent_replays_hit_or_miss_without_claiming_exhaustion(example):
    project, request = example
    for day, status, outcome in [(1, 'INCOMPLETE', 'MISMATCH'), (3, 'FOUND', 'MATCHED')]:
        snapshots = []
        result = run_symbex(project, request, inputs=(SolvedInput('day', day),),
                            on_progress=snapshots.append)
        assert (result.status, result.replay_outcome) == (status, outcome)
        assert result.search_complete is False
        assert result.progress.solver_queries == 0
        assert snapshots[-1] == result.progress
        assert result.to_dict()['replay_inputs'] == {'day': day}
        if day == 3:
            finding, = result.findings
            assert (finding.certainty, finding.target_address) == ('CONFIRMED', 0x1001)
        else:
            assert result.progress.avoided == 1 and not result.findings


def test_concrete_only_request_needs_no_named_binding(example):
    project, request = example
    result = run_symbex(project, replace(request, arguments=(ConcreteArg(0, 3),)))
    assert result.status == 'FOUND'


def test_ambiguous_exact_start_is_not_resolved_by_first_match(example):
    project, request = example
    fn, = project.bv.functions
    project.bv.get_functions_at = lambda addr: [fn, fn]
    result = run_symbex(project, request, inputs=(SolvedInput('day', 3),))
    assert result.status == 'ERROR' and result.replay_outcome == 'NOT_RUN'


def test_cancelled_before_start_preserves_empty_evidence(example):
    project, request = example
    snapshots = []
    result = run_symbex(project, request, is_cancelled=lambda: True, on_progress=snapshots.append)
    assert (result.status, result.replay_outcome) == ('CANCELLED', 'NOT_RUN')
    assert result.progress.steps == 0 and not result.findings
    assert snapshots[-1] == result.progress


def test_calendar_demo_refuses_substituted_bytes_before_loading(tmp_path, monkeypatch):
    from pathlib import Path
    from runpy import run_path

    script = Path(__file__).resolve().parents[3] / 'examples/calendar_witness.py'
    generate = run_path(str(script))['calendar_witness']
    other_file = tmp_path / 'calendar_class'
    other_file.write_bytes(b'not the bundled calendar image')
    monkeypatch.setitem(generate.__globals__, '_FIXTURE', other_file)
    with pytest.raises(ValueError, match='digest mismatch'):
        generate()


def test_public_runner_avoids_shared_marker_before_claiming_a_hit(example):
    project, request = example
    request = replace(request, avoid=request.find)
    result = run_symbex(project, request, inputs=(SolvedInput('day', 3),))
    assert result.replay_outcome == 'MISMATCH'
    assert result.progress.avoided == 1 and not result.findings
