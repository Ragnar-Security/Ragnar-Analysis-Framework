"""Symbolic jumps through a table with a list of known targets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("z3")

from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter  # noqa: E402
from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain  # noqa: E402
from ragnar_analysis_framework.symbex.driver import _SymbexAdapter  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory  # noqa: E402
from ragnar_analysis_framework.symbex.sim_manager import SimState, SimulationManager  # noqa: E402


def _inst(name: str, **fields):
    return SimpleNamespace(operation=SimpleNamespace(name=name), **fields)


class _CountingAdapter(LLILAdapter):
    evaluations = 0

    def visit_llil_reg(self, state, inst, index):
        self.evaluations += 1
        return super().visit_llil_reg(state, inst, index)


def _run(allowed=None, **budgets):
    """Jump to 0x10, 0x20 or 0x30.  The last two share one IL instruction."""
    state = State(bv=SimpleNamespace(arch=None), domain=SymbolicDomain())
    state.mem = PagedSymbolicMemory()
    target = state.domain.undef(8)
    state.regs["target"] = target
    if allowed is not None:
        state.solver.add(allowed(target.expr))
    register = _inst("LLIL_REG", src=SimpleNamespace(name="target"), size=8)
    function = [
        _inst("LLIL_JUMP_TO", dest=register, targets={0x10: 1, 0x20: 2, 0x30: 2}),
        _inst("LLIL_RET"),
        _inst("LLIL_RET"),
    ]
    inner = _CountingAdapter(ProcedureRegistry())
    manager = SimulationManager(
        [SimState(state, function, 0, 0)], _SymbexAdapter(inner), **budgets
    ).run()
    return manager, inner


def test_each_known_target_and_the_unknown_rest_are_explored():
    manager, inner = _run()
    assert sorted(path.index for path in manager.stashes["deadended"]) == [1, 2]
    assert len(manager.stashes["unconstrained"]) == 1
    assert manager.skipped_calls == {"unknown target": 1}
    # The destination can read a device, so it must be evaluated once.
    assert inner.evaluations == 1


def test_infeasible_rest_is_not_reported():
    manager, _ = _run(lambda expr: expr == 0x10)
    assert [path.index for path in manager.stashes["deadended"]] == [1]
    assert manager.stashes["unconstrained"] == []
    assert manager.skipped_calls == {}


@pytest.mark.parametrize(("budget", "paths", "dropped"), [(1, 2, 1), (2, 3, 0)])
def test_every_successor_costs_fork_budget(budget, paths, dropped):
    manager, _ = _run(fork_budget=budget)
    ended = manager.stashes["deadended"] + manager.stashes["unconstrained"]
    assert len(ended) == paths
    assert manager.fork_count == budget
    assert manager.budget_exhausted_count == dropped
