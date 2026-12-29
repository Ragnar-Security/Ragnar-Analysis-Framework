"""_is_feasible_state delegates to state.solver.satisfiable (persistent solver)."""
from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.driver import _is_feasible_state  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402


def _state():
    return State(bv=None, domain=SymbolicDomain())


def test_empty_constraints_feasible_without_z3_call():
    st = _state()
    assert _is_feasible_state(st) is True


def test_contradictory_constraints_infeasible():
    st = _state()
    x = st.solver.BVS("x", 8)
    st.solver.add(x == z3.BitVecVal(1, 8))
    st.solver.add(x == z3.BitVecVal(2, 8))
    assert _is_feasible_state(st) is False
