"""SolverPlugin reuses a persistent z3.Solver but keeps forks independent."""
from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.core.sim.solver import (  # noqa: E402
    SolverPlugin,
    SolverQueryBudgetExceeded,
    SolverQueryControl,
    SolverStatus,
)


def test_satisfiable_does_not_mutate_permanent_constraints():
    s = SolverPlugin()
    x = s.BVS("x", 8)
    s.add(x > z3.BitVecVal(0, 8))
    # extra assumption must NOT persist after the call.
    assert s.satisfiable(extra=[x == z3.BitVecVal(5, 8)]) is True
    assert s.satisfiable(extra=[x == z3.BitVecVal(0, 8)]) is False  # x>0 contradicts x==0
    assert len(s.constraints) == 1  # extra never appended


def test_repeated_satisfiable_is_stable():
    s = SolverPlugin()
    x = s.BVS("x", 8)
    s.add(x == z3.BitVecVal(42, 8))
    assert s.satisfiable() is True
    assert s.satisfiable() is True  # second call reuses the solver, same answer


def test_clone_solver_is_independent():
    parent = SolverPlugin()
    x = parent.BVS("x", 8)
    parent.add(x > z3.BitVecVal(0, 8))
    child = parent.clone(new_state=object())
    # Constrain the child further; parent must be unaffected.
    child.add(x == z3.BitVecVal(0, 8))  # contradicts x>0
    assert child.satisfiable() is False
    assert parent.satisfiable() is True  # parent's solver untouched


def test_eval_after_satisfiable_consistent():
    s = SolverPlugin()
    x = s.BVS("x", 8)
    s.add(x == z3.BitVecVal(7, 8))
    assert s.satisfiable() is True
    assert s.eval(x) == [7]
    assert s.eval_one(x) == 7


def test_controlled_check_counts_backend_queries_across_clones(monkeypatch):
    backend_calls = []
    real_check = z3.Solver.check

    def record_check(solver, *assumptions):
        backend_calls.append(solver)
        return real_check(solver, *assumptions)

    monkeypatch.setattr(z3.Solver, "check", record_check)
    parent = SolverPlugin()
    x = parent.BVS("x", 8)
    parent.add(x == 7)
    child = parent.clone(new_state=object())
    child.add(x == 8)
    control = SolverQueryControl(max_queries=2, timeout_ms=0)

    sat = parent.check(control=control)
    assert sat.status is SolverStatus.SAT
    assert sat.reason_unknown is None
    assert sat.model is None
    assert control.queries == len(backend_calls) == 1

    unsat = child.check(control=control, with_model=True)
    assert unsat.status is SolverStatus.UNSAT
    assert unsat.reason_unknown is None
    assert unsat.model is None
    assert control.queries == len(backend_calls) == 2
    assert backend_calls[0] is not backend_calls[1]

    for plugin in (parent, child):
        with pytest.raises(SolverQueryBudgetExceeded):
            plugin.check(control=control)
    assert control.queries == len(backend_calls) == 2


def test_controlled_check_reads_model_once_and_resets_timeout_for_legacy_queries(monkeypatch):
    plugin = SolverPlugin()
    x = plugin.BVS("x", 8)
    plugin.add(x == 7)
    backend = plugin._get_solver()
    events = []
    real_set, real_check, real_model = backend.set, backend.check, backend.model

    def record_timeout(*, timeout):
        events.append(("timeout", timeout))
        real_set(timeout=timeout)

    def record_check():
        events.append(("check",))
        return real_check()

    def record_model():
        events.append(("model",))
        return real_model()

    monkeypatch.setattr(backend, "set", record_timeout)
    monkeypatch.setattr(backend, "check", record_check)
    monkeypatch.setattr(backend, "model", record_model)
    control = SolverQueryControl(max_queries=1, timeout_ms=60_000)

    result = plugin.check(control=control, with_model=True)
    assert result.status is SolverStatus.SAT
    assert result.model.eval(x).as_long() == 7
    assert events == [("timeout", 60_000), ("check",), ("model",), ("timeout", 0)]

    assert plugin.satisfiable() is True
    assert plugin.eval(x) == [7]
    assert plugin.model_values([x]) == {x: 7}
    assert control.queries == 1


def test_controlled_check_preserves_backend_unknown_reason(monkeypatch):
    plugin = SolverPlugin()
    x = plugin.BVS("x", 8)
    plugin.add(x == 7)
    backend = plugin._get_solver()
    # Z3's deterministic resource counter, independent of wall-clock timing.
    backend.set(rlimit=1)
    real_check = backend.check
    reasons = []

    def record_reason():
        status = real_check()
        reasons.append(backend.reason_unknown())
        return status

    monkeypatch.setattr(backend, "check", record_reason)
    control = SolverQueryControl(max_queries=1, timeout_ms=0)
    result = plugin.check(control=control, with_model=True)

    assert result.status is SolverStatus.UNKNOWN
    assert result.model is None
    assert result.reason_unknown
    assert reasons == [result.reason_unknown]
    assert control.queries == 1


def test_revision_tracks_constraint_changes_independently_on_clones():
    parent = SolverPlugin()
    x = parent.BVS("x", 8)
    initial = parent.revision
    parent.add(x == 7)
    assert parent.revision == initial + 1

    child = parent.clone(new_state=object())
    assert child.revision == parent.revision
    child.set_constraints([x == 8])
    assert child.revision == initial + 2
    assert parent.revision == initial + 1
    assert child.satisfiable() is True
    assert child.revision == initial + 2
    with pytest.raises(AttributeError):
        setattr(child, "revision", initial)
