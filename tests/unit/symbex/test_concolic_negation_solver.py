"""_solve_for_negation reuses SolverPlugin for model extraction."""
from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.concolic import (  # noqa: E402
    ConcolicSeed,
    _TraceEntry,
    _solve_for_negation,
)


def test_negation_sat_returns_override():
    # seed x:8; branch predicate (x == 5) taken; negation Not(x==5) is sat,
    # so we get some override for x != 5.
    x = z3.BitVec("x", 8)
    trace = [_TraceEntry(predicate=(x == z3.BitVecVal(5, 8)), prefix_predicates=())]
    seeds = [ConcolicSeed(register="rdi", symbolic_name="x", concrete_value=5, size=1)]
    out = _solve_for_negation(trace, 0, seeds)
    assert out is not None
    assert out["rdi"] != 5


def test_negation_unsat_returns_none():
    # prefix x==5 AND Not(x==5) is unsat.
    x = z3.BitVec("x", 8)
    prefix = (x == z3.BitVecVal(5, 8),)
    trace = [
        _TraceEntry(predicate=(x == z3.BitVecVal(5, 8)), prefix_predicates=()),
        _TraceEntry(predicate=(x == z3.BitVecVal(5, 8)), prefix_predicates=prefix),
    ]
    seeds = [ConcolicSeed(register="rdi", symbolic_name="x", concrete_value=5, size=1)]
    out = _solve_for_negation(trace, 1, seeds)
    assert out is None


def test_negation_coupled_seeds_consistent():
    """Coupled multi-seed constraint: overrides must be jointly consistent.

    Regression for the bug where per-seed solver.eval() calls could return
    values from different z3 models, making the overrides mutually
    inconsistent (they would not jointly satisfy the negation constraint).

    Here: two seeds x and y with coupled constraint x + y == 7 (both
    are seeded as 0).  The branch predicate is (x + y == 7) — taken when
    the constraint holds.  Negation Not(x+y==7) is satisfiable (e.g. x=0,
    y=0).  We assert both returned values actually satisfy x+y != 7, and
    that both overrides are present (not just the first seed).
    """
    x = z3.BitVec("x", 8)
    y = z3.BitVec("y", 8)
    predicate = (x + y == z3.BitVecVal(7, 8))
    trace = [_TraceEntry(predicate=predicate, prefix_predicates=())]
    seeds = [
        ConcolicSeed(register="rdi", symbolic_name="x", concrete_value=0, size=1),
        ConcolicSeed(register="rsi", symbolic_name="y", concrete_value=0, size=1),
    ]
    out = _solve_for_negation(trace, 0, seeds)
    assert out is not None
    assert "rdi" in out
    assert "rsi" in out
    # The returned values must JOINTLY satisfy Not(x+y==7) — i.e. NOT sum to 7.
    xval = out["rdi"] & 0xFF
    yval = out["rsi"] & 0xFF
    assert (xval + yval) % 256 != 7, (
        f"Coupled seeds inconsistent: x={xval} y={yval} sum to 7 "
        f"(values came from different models)"
    )
