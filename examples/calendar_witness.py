"""Generate a day for the bundled calendar classifier and replay it in concrete LLIL.

No target arguments: the loaded byte snapshot, entry and two markers are fixed.
The ELF is analyzed as data; it is never launched.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from ragnar_analysis_framework import ILLevel, Project
from ragnar_analysis_framework.core.sim.solver import SolverStatus
from ragnar_analysis_framework.symbex.driver import build_strict_simulation_manager
from ragnar_analysis_framework.symbex.run_types import (
    RunBudgets, RunProgress, SolvedInput, SymbolicScalar, SymbexRunRequest, SymbexRunResult,
)
from ragnar_analysis_framework.symbex.runner import run_symbex

_FIXTURE = Path(__file__).resolve().parents[1] / 'tests/fixtures/elf-x86-64/calendar_class'
_SHA256 = 'a32c1fa3df0fa9434e9d5f3a2611ddd9919c5d2e111de774c66d865521f2919b'


def fixture_image() -> bytes:
    """Verify the snapshot that BN will load, not just its on-disk filename."""
    image = _FIXTURE.read_bytes()
    if sha256(image).hexdigest() != _SHA256:
        raise ValueError('calendar fixture digest mismatch; refusing input generation')
    return image


def marker_callsite(bv, caller, marker_name: str) -> int:
    """Return a caller instruction address, never the address of the marker body."""
    marker, = bv.get_functions_by_name(marker_name)
    callsite, = (ref.address for ref in bv.get_code_refs(marker.start)
                 if ref.function.start == caller.start)
    if not any(inst.address == callsite and inst.operation.name == 'LLIL_CALL'
               and getattr(inst.dest, 'constant', None) == marker.start
               for inst in caller.low_level_il.instructions):
        raise ValueError(f'{caller.name}: expected a direct LLIL call to {marker_name}')
    return callsite


def calendar_witness() -> tuple[RunProgress, SymbexRunResult]:
    """Return generation statistics and the independent concrete replay result."""
    image = fixture_image()

    import binaryninja as bn
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

    with bn.load(image) as bv:
        project = Project(bv)
        function, = bv.get_functions_by_name('calendar_classify')
        accept = marker_callsite(bv, function, 'calendar_wednesday')
        reject = marker_callsite(bv, function, 'calendar_other')
        budgets = RunBudgets(max_steps=64, max_forks=4, max_depth=4, max_loop_iters=2,
                             max_call_depth=0, max_solver_queries=16, solver_timeout_ms=500)
        request = SymbexRunRequest(binary_sha256=_SHA256, image_base=bv.image_base,
                                   bn_build=str(bn.core_build_id()), architecture='x86_64',
                                   abi='sysv', il=ILLevel.LLIL, function_address=function.start,
                                   arguments=(SymbolicScalar(0, 'day', 8),), find=(accept,),
                                   avoid=(reject,), budgets=budgets)
        state = project.factory.blank_state(il=ILLevel.LLIL)
        day = SymbolicValue(state.solver.BVS('day', 8), 1)
        project.simos.setup_call(state, function.start, [state.domain.zext(day, 1, 8)])
        manager = build_strict_simulation_manager(function, state, budgets=budgets)
        manager.explore(find=accept, avoid=reject)
        if not manager.found or manager.found[0].diagnostics:
            raise RuntimeError(f'Calendar model not established: {manager.strict_run.diagnostics}')
        model = manager.strict_run.solve_model(manager.found[0].state)
        if model.status != SolverStatus.SAT:
            raise RuntimeError(f'Calendar model unavailable: {model.status.value}')
        value = model.model.eval(day.expr).as_long()
        result = run_symbex(project, request, inputs=(SolvedInput('day', value),))
        return manager.progress_snapshot(), result


if __name__ == '__main__':
    import json
    from dataclasses import asdict

    generation, replay = calendar_witness()
    print(json.dumps({'generation': asdict(generation), 'replay': replay.to_dict()}))
