"""Consumer-visible guarantees of the versioned symbolic result contract."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg, DiagnosticCode, ReplayOutcome, RunBudgets, RunDiagnostic, RunProgress,
    SolvedInput, StopReason, SymbolicBuffer, SymbolicScalar, SymbexFinding, SymbexRunRequest,
    SymbexRunResult,
)

REQUEST = SymbexRunRequest(
    binary_sha256='f' * 64, bn_build='5000', image_base=0x400000,
    architecture='x86_64', abi='sysv', il=ILLevel.LLIL, function_address=0x401000,
    arguments=(ConcreteArg(0, 3), SymbolicScalar(1, 'day', 8), SymbolicBuffer(2, 'tag', 2, 8192)),
    find=(0x401010,), avoid=(0x401020,), budgets=RunBudgets(100, 16, 8, 8, 4, 64, 500),
)
FOUND = SymbexFinding(
    path_id=2, target_address=0x401010, model=(SolvedInput('day', 3), SolvedInput('tag', b'\x00\xff')),
    replay=ReplayOutcome.MATCHED,
)
CUTOFF = RunDiagnostic(DiagnosticCode.BUDGET_CUTOFF, 'loop limit', path_id=3,
                       function_address=0x401000, il_index=7, machine_address=0x40100C)


def result(progress, *, stop=StopReason.WORKLIST_EMPTY, findings=(), diagnostics=()):
    return SymbexRunResult(REQUEST, stop, progress, findings, diagnostics)


def test_replayed_witness_survives_sibling_cutoff_on_wire():
    report = result(RunProgress(found=1, cutoff=1, steps=42, solver_queries=3),
                    findings=(FOUND,), diagnostics=(CUTOFF,))
    data = json.loads(json.dumps(report.to_dict()))
    assert (data['status'], data['search_complete']) == ('FOUND', False)
    finding, = data['findings']
    assert finding['certainty'] == 'CONFIRMED'
    assert finding['diagnostics'] == []
    assert finding['model'] == {'day': 3, 'tag': '00ff'}
    assert data['diagnostics'][0]['path_id'] == 3
    assert data['diagnostics'][0]['machine_address'] == 0x40100C
    assert data['diagnostics'][0]['il_index'] == 7
    assert data['request']['arguments'][2] == {
        'kind': 'buffer', 'slot': 2, 'name': 'tag', 'length': 2, 'address': 8192,
    }


def test_diagnostic_from_an_older_report_can_be_parsed():
    code = DiagnosticCode('call_stack_approximation')
    assert code is DiagnosticCode.CALL_STACK_APPROXIMATION


@pytest.mark.parametrize(('stop', 'expected'), [(StopReason.ERROR, 'ERROR'),
                                                (StopReason.CANCELLED, 'CANCELLED'),
                                                (StopReason.WITNESS_LIMIT, 'FOUND')])
def test_early_stop_keeps_evidence_but_not_exhaustiveness(stop, expected):
    data = result(RunProgress(active=1, found=1), stop=stop, findings=(FOUND,)).to_dict()
    assert data['status'] == expected
    assert not data['search_complete']
    assert data['findings'][0]['certainty'] == 'CONFIRMED'


@pytest.mark.parametrize('progress', [RunProgress(unknown=1), RunProgress(unsupported=1),
                                      RunProgress(cutoff=1), RunProgress(errored=1)])
def test_unresolved_path_is_not_a_negative_result(progress):
    assert result(progress).status == 'INCOMPLETE'


def test_clean_exhaustion_has_no_witness_certainty():
    data = result(RunProgress(deadended=1, unsat=2, avoided=1)).to_dict()
    assert (data['status'], data['search_complete'], data['findings']) == ('EXHAUSTED', True, [])
    assert data.get('certainty') is None


def test_specialization_prevents_claim_of_exhaustion_even_with_no_active_states():
    diag = RunDiagnostic(DiagnosticCode.ADDRESS_SPECIALIZED, 'one address selected', path_id=1)
    assert result(RunProgress(deadended=1), diagnostics=(diag,)).status == 'INCOMPLETE'


@pytest.mark.parametrize('finding', [replace(FOUND, replay=ReplayOutcome.MISMATCH),
                                     replace(FOUND, replay=ReplayOutcome.NOT_RUN),
                                     replace(FOUND, diagnostics=(RunDiagnostic(
                                         DiagnosticCode.SUMMARY_APPROXIMATION, 'summary used',
                                         path_id=2),))])
def test_only_a_clean_matched_witness_is_confirmed(finding):
    data = result(RunProgress(found=1), findings=(finding,)).to_dict()
    assert data['status'] == 'FOUND'
    assert data['findings'][0]['certainty'] == 'APPROXIMATE'
