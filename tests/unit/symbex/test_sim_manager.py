"""Unit tests for SimulationManager and ExplorationTechniques.

Gated on z3 (``pytest.importorskip("z3")``) because SimState holds a
State[SymbolicValue] whose solver requires z3.

Coverage:
* SimState construction and field access.
* SimulationManager: stash routing (active→deadended/unsat).
* SimulationManager: single IF fork produces two active successors.
* SimulationManager: infeasible successor goes to unsat.
* SimulationManager: RET routes to deadended.
* SimulationManager: step()/run() API.
* SimulationManager: move(from, to, filter) helper.
* SimulationManager: merge() placeholder raises NotImplementedError.
* ExplorationTechnique base: setup/filter/complete no-ops.
* DFS technique: LIFO active-stash ordering.
* BFS technique: FIFO active-stash ordering.
* LoopSeer technique: states exceeding loop bound evicted to ``looping``.
* LengthLimiter technique: states exceeding depth evicted to ``too_long``.
* Veritesting alias: Veritesting is MergePoint (the auto-merge technique).
* state.solver-as-path-condition: constraints accumulate per state and
  fork independently (key invariant).
* SymbexReport projection from simgr stashes via symbex_function wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.sim_manager import (  # noqa: E402
    SimState,
    SimulationManager,
)
from ragnar_analysis_framework.symbex.sim_techniques import (  # noqa: E402
    BFS,
    DFS,
    ExplorationTechnique,
    LengthLimiter,
    LoopSeer,
    Veritesting,
)
from ragnar_analysis_framework.symbex.driver import (  # noqa: E402
    _SymbexAdapter,
    _clone_state,
    _is_feasible_state,
    _path_condition_from_state,
    symbex_function,
)
from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import (  # noqa: E402
    PagedSymbolicMemory,
)
from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402


# ----------------------------------------------------------------------
# Fakes — copied from test_symbex.py conventions.
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_AARCH64_REGS = {
    "x0": _reg_info("x0", 0, 8),
    "x1": _reg_info("x1", 0, 8),
}


def _bv() -> SimpleNamespace:
    return SimpleNamespace(
        arch=SimpleNamespace(name="aarch64", regs=_AARCH64_REGS),
        get_function_at=lambda addr: None,
    )


@dataclass
class _Fn:
    """List-shaped fake IL function."""

    instructions: list
    name: str = "test"
    start: int = 0x1000

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


def _empty_registry() -> ProcedureRegistry:
    return ProcedureRegistry()


def _fresh_state() -> State[SymbolicValue]:
    """Return a fresh State[SymbolicValue] with PagedSymbolicMemory."""
    state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
    state.mem = PagedSymbolicMemory()
    return state


def _fresh_sim_state(
    instructions: list,
    depth: int = 0,
) -> SimState:
    """Wrap a fresh state in a SimState pointing at index 0."""
    state = _fresh_state()
    fn = _Fn(instructions)
    state.curr_function = fn
    state.curr_index = 0
    return SimState(state=state, function=fn, index=0, depth=depth)


def _make_adapter(instructions: list) -> Any:
    """Return a (_SymbexAdapter, _Fn) pair for a list of instructions."""
    inner = LLILAdapter(registry=_empty_registry())
    adapter = _SymbexAdapter(inner)
    fn = _Fn(instructions)
    return adapter, fn


def _fresh_concolic_pair(instructions: list, shared_fn: "_Fn") -> "tuple[SimState, SimState]":
    """Two PagedSymbolicMemory-backed ConcolicDomain SimStates at the same cursor.

    Mirrors ``_fresh_sim_state`` but with ``ConcolicDomain`` so the
    ConcolicValue merge path (``domain.join``) is exercised.  Both states share
    ``shared_fn`` and index 0 so the default merge_key groups them together.
    """
    from ragnar_analysis_framework.symbex.domain.concolic import ConcolicDomain

    def _one() -> SimState:
        state: State = State(bv=_bv(), domain=ConcolicDomain())
        state.mem = PagedSymbolicMemory()
        state.curr_function = shared_fn
        state.curr_index = 0
        return SimState(state=state, function=shared_fn, index=0, depth=0)

    return _one(), _one()


# ----------------------------------------------------------------------
# SimState tests
# ----------------------------------------------------------------------
class TestSimState:
    def test_fields(self):
        state = _fresh_state()
        fn = _Fn([_inst("LLIL_RET")])
        ss = SimState(state=state, function=fn, index=0, depth=0)
        assert ss.state is state
        assert ss.function is fn
        assert ss.index == 0
        assert ss.depth == 0
        assert ss.loop_counter == {}

    def test_solver_property_delegates_to_state(self):
        state = _fresh_state()
        fn = _Fn([_inst("LLIL_RET")])
        ss = SimState(state=state, function=fn, index=0, depth=0)
        # .solver is the same SolverPlugin as state.solver
        assert ss.solver is state.solver

    def test_constraints_accumulate_per_state(self):
        """Each SimState's constraints live on state.solver."""
        s1 = _fresh_sim_state([_inst("LLIL_RET")])
        s2 = _fresh_sim_state([_inst("LLIL_RET")])

        x = z3.BitVec("x", 32)
        s1.state.solver.add(x == 1)
        # s2 must not see s1's constraint.
        assert len(s2.state.solver.constraints) == 0
        assert len(s1.state.solver.constraints) == 1

    def test_fork_independent_constraints(self):
        """Cloning a state produces independent solver instances."""
        state = _fresh_state()
        x = z3.BitVec("fork_x", 32)
        state.solver.add(x > 0)

        cloned = _clone_state(state)
        cloned.solver.add(x < 10)

        # Parent still has only the one constraint.
        assert len(state.solver.constraints) == 1
        # Clone has two.
        assert len(cloned.solver.constraints) == 2


# ----------------------------------------------------------------------
# _is_feasible_state and _path_condition_from_state
# ----------------------------------------------------------------------
class TestFeasibilityHelpers:
    def test_empty_constraints_is_feasible(self):
        state = _fresh_state()
        assert _is_feasible_state(state) is True

    def test_sat_constraints_is_feasible(self):
        state = _fresh_state()
        x = z3.BitVec("feas_x", 32)
        state.solver.add(x > 0)
        assert _is_feasible_state(state) is True

    def test_unsat_constraints_not_feasible(self):
        state = _fresh_state()
        x = z3.BitVec("unsat_x", 32)
        state.solver.add(x == 0)
        state.solver.add(x == 1)
        assert _is_feasible_state(state) is False

    def test_path_condition_from_empty_solver(self):
        state = _fresh_state()
        pc = _path_condition_from_state(state)
        assert pc.expr is None  # trivially True

    def test_path_condition_from_one_constraint(self):
        state = _fresh_state()
        x = z3.BitVec("pc_x", 32)
        pred = x > 5
        state.solver.add(pred)
        pc = _path_condition_from_state(state)
        assert pc.expr is not None

    def test_path_condition_from_multiple_constraints(self):
        state = _fresh_state()
        x = z3.BitVec("pc_y", 32)
        state.solver.add(x > 0)
        state.solver.add(x < 100)
        pc = _path_condition_from_state(state)
        assert pc.expr is not None
        solver = z3.Solver()
        solver.add(pc.expr)
        assert solver.check() == z3.sat


# ----------------------------------------------------------------------
# SimulationManager: stash routing
# ----------------------------------------------------------------------
class TestSimulationManagerRouting:
    def test_ret_routes_to_deadended(self):
        """A single RET at index 0 routes the state to deadended."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)
        simgr.run()

        assert len(simgr.deadended) == 1
        assert len(simgr.active) == 0

    def test_if_fork_two_active_then_both_complete(self):
        """IF on a symbolic variable forks into two paths, both complete."""
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),  # filler
            _inst("LLIL_RET"),  # true
            _inst("LLIL_RET"),  # false
        ]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        simgr = SimulationManager([ss], adapter=adapter)
        simgr.run()

        assert len(simgr.deadended) == 2
        assert len(simgr.active) == 0
        assert simgr.fork_count == 1

    def test_unsat_successor_goes_to_unsat_stash(self):
        """An infeasible fork successor must go to the ``unsat`` stash."""
        # Build: IF (x0 == 0) then ... followed by IF (x0 == 1) which on
        # the true-branch of the first IF is unsat.
        outer_cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        inner_cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=1, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=outer_cond, true=2, false=4),  # 0
            _inst("LLIL_RET"),                                          # 1 (filler)
            _inst("LLIL_IF", condition=inner_cond, true=5, false=4),   # 2
            _inst("LLIL_RET"),                                          # 3 (filler)
            _inst("LLIL_RET"),                                          # 4
            _inst("LLIL_RET"),                                          # 5 (unsat)
        ]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        simgr = SimulationManager([ss], adapter=adapter)
        simgr.run()

        # The x0==0 ∧ x0==1 successor must be in unsat.
        assert len(simgr.unsat) >= 1
        # All deadended states are feasible.
        for ds in simgr.deadended:
            assert _is_feasible_state(ds.state)


# ----------------------------------------------------------------------
# SimulationManager: move()
# ----------------------------------------------------------------------
class TestSimulationManagerMove:
    def _make_deadended(self) -> SimulationManager:
        """Return a simgr that has run a trivial function to deadend."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)
        simgr.run()
        return simgr

    def test_move_without_filter(self):
        simgr = self._make_deadended()
        assert len(simgr.deadended) == 1
        simgr.move("deadended", "found")
        assert len(simgr.deadended) == 0
        assert len(simgr.found) == 1

    def test_move_with_filter_partial(self):
        """Only states matching the filter are moved."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        ss1 = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
        ss2 = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["deadended"] = [ss1, ss2]

        # Tag ss1 so we can identify it.
        ss1.state.solver.add(z3.BitVec("tag1", 1) == 0)

        # Move only states with constraints.
        simgr.move(
            "deadended", "found",
            filter=lambda s: len(s.state.solver.constraints) > 0,
        )
        assert len(simgr.found) == 1
        assert len(simgr.deadended) == 1
        # The found state has the tagged constraint.
        assert simgr.found[0] is ss1

    def test_move_creates_target_stash(self):
        simgr = self._make_deadended()
        simgr.move("deadended", "custom_stash")
        assert "custom_stash" in simgr.stashes
        assert len(simgr.stashes["custom_stash"]) == 1

    def test_move_returns_self_for_chaining(self):
        simgr = self._make_deadended()
        result = simgr.move("deadended", "found")
        assert result is simgr


# ----------------------------------------------------------------------
# SimulationManager: merge (real implementation)
# ----------------------------------------------------------------------
class TestMerge:
    """Tests for SimulationManager.merge() — the implementation.

    The merge is EXPLICIT-ONLY (never auto-merges) and EXACT (no silent
    precision loss).
    """

    def test_merge_empty_stash_is_noop(self):
        """merge() on an empty stash returns self without error."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        result = simgr.merge()
        assert result is simgr
        assert simgr.active == []

    def test_merge_single_state_unchanged(self):
        """merge() with one state in stash leaves it untouched."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        ss = _fresh_sim_state(prog)
        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss]
        simgr.merge()
        assert len(simgr.active) == 1
        assert simgr.active[0] is ss

    def test_merge_two_states_same_cursor_produces_one(self):
        """Two states at the same cursor merge into one."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        # Put both at the same function + index (default: index=0, fn=_Fn(prog))
        # but they use different _Fn objects, so we need a shared fn.
        shared_fn = _Fn(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 0

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        assert len(simgr.active) == 1

    def test_merge_different_cursor_no_merge(self):
        """States at different indices are NOT merged into one."""
        prog = [_inst("LLIL_RET"), _inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 1  # different index → different cursor

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        # Two states at different cursors → both remain.
        assert len(simgr.active) == 2

    def test_merge_register_guarded_ite(self):
        """Merged register diverging between A and B is a z3.If expression."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        x_a = z3.BitVec("x_a", 32)
        x_b = z3.BitVec("x_b", 32)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        ss_a.state.regs["x0"] = SymbolicValue(expr=x_a, size=4)
        ss_b.state.regs["x0"] = SymbolicValue(expr=x_b, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged = simgr.active[0]
        merged_val = merged.state.regs.get("x0")
        assert merged_val is not None
        # The merged register must be a z3 ITE (sexpr uses "ite" in SMT-LIB2).
        assert "ite" in merged_val.expr.sexpr()

    def test_merge_register_equal_not_guarded(self):
        """Registers that are equal in both states are NOT wrapped in If."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        shared_expr = z3.BitVec("shared_x", 32)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Same symbolic expression in both states.
        ss_a.state.regs["x0"] = SymbolicValue(expr=shared_expr, size=4)
        ss_b.state.regs["x0"] = SymbolicValue(expr=shared_expr, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged = simgr.active[0]
        merged_val = merged.state.regs.get("x0")
        assert merged_val is not None
        # The merged value must NOT be an ITE; it must equal the shared expr.
        assert "ite" not in merged_val.expr.sexpr()
        assert merged_val.expr.sexpr() == shared_expr.sexpr()

    def test_merge_sat_iff_either_input_sat(self):
        """Soundness: merged state is SAT iff at least one input was SAT.

        Case 1: both A and B are SAT → merged must be SAT.
        Case 2: A is SAT, B is UNSAT → merged must be SAT (A is reachable).
        Case 3: both UNSAT → merged must be UNSAT.
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        x = z3.BitVec("sat_test_x", 32)

        # Case 1: both SAT.
        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.state.solver.add(x > 0)
        ss_b.state.solver.add(x < 100)
        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()
        assert simgr.active[0].state.solver.satisfiable(), "merged SAT when both inputs SAT"

        # Case 2: A is SAT, B is UNSAT.
        ss_a2 = _fresh_sim_state(prog)
        ss_b2 = _fresh_sim_state(prog)
        ss_a2.function = shared_fn
        ss_b2.function = shared_fn
        ss_a2.state.solver.add(x > 0)
        ss_b2.state.solver.add(x == 0)
        ss_b2.state.solver.add(x != 0)  # UNSAT
        simgr2 = SimulationManager([], adapter=adapter)
        simgr2.stashes["active"] = [ss_a2, ss_b2]
        simgr2.merge()
        assert simgr2.active[0].state.solver.satisfiable(), "merged SAT when A is SAT even if B UNSAT"

        # Case 3: both UNSAT.
        ss_a3 = _fresh_sim_state(prog)
        ss_b3 = _fresh_sim_state(prog)
        ss_a3.function = shared_fn
        ss_b3.function = shared_fn
        ss_a3.state.solver.add(x == 0)
        ss_a3.state.solver.add(x != 0)
        ss_b3.state.solver.add(x == 0)
        ss_b3.state.solver.add(x != 0)
        simgr3 = SimulationManager([], adapter=adapter)
        simgr3.stashes["active"] = [ss_a3, ss_b3]
        simgr3.merge()
        assert not simgr3.active[0].state.solver.satisfiable(), "merged UNSAT when both inputs UNSAT"

    def test_merge_both_branches_recoverable_via_guard(self):
        """Soundness: constraining the guard recovers each branch's values.

        After merging states A (x == 1) and B (x == 2), the merged state
        must satisfy:
          - Under g=True: only x == 1 values (A's branch).
          - Under g=False: only x == 2 values (B's branch).
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        x = z3.BitVec("branch_x", 32)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # A's register value = symbolic x + branch constraint x == 1.
        ss_a.state.regs["x0"] = SymbolicValue(expr=x, size=4)
        ss_a.state.solver.add(x == 1)

        # B's register value = symbolic x + branch constraint x == 2.
        ss_b.state.regs["x0"] = SymbolicValue(expr=x, size=4)
        ss_b.state.solver.add(x == 2)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_ss = simgr.active[0]
        merged_solver = merged_ss.state.solver

        # Find the guard variable name in the merged constraints.
        # It's a Bool named "__merge_guard_N__" (double-underscore prefix).
        guard_expr = None
        import re
        for c in merged_solver.constraints:
            sexpr = c.sexpr()
            if "__merge_guard_" in sexpr:
                m = re.search(r"__merge_guard_\d+__", sexpr)
                if m:
                    guard_name = m.group(0)
                    guard_expr = z3.Bool(guard_name)
                    break

        assert guard_expr is not None, "merge guard must appear in constraints"

        # Under g=True: x must be 1 (A's branch).
        s_true = z3.Solver()
        for c in merged_solver.constraints:
            s_true.add(c)
        s_true.add(guard_expr)
        assert s_true.check() == z3.sat, "g=True branch must be SAT"
        m_true = s_true.model()
        x_val_true = m_true.eval(x, model_completion=True).as_long()
        assert x_val_true == 1, f"Under g=True, x must be 1 (got {x_val_true})"

        # Under g=False: x must be 2 (B's branch).
        s_false = z3.Solver()
        for c in merged_solver.constraints:
            s_false.add(c)
        s_false.add(z3.Not(guard_expr))
        assert s_false.check() == z3.sat, "g=False branch must be SAT"
        m_false = s_false.model()
        x_val_false = m_false.eval(x, model_completion=True).as_long()
        assert x_val_false == 2, f"Under g=False, x must be 2 (got {x_val_false})"

    def test_merge_memory_cell_guarded(self):
        """Divergent memory cells are merged with an If guard."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Write different bytes to the same address in each state.
        addr = 0x1000
        ss_a.state.mem._set_cell(addr, 0x41)
        ss_b.state.mem._set_cell(addr, 0x42)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_ss = simgr.active[0]
        merged_mem = merged_ss.state.mem
        assert isinstance(merged_mem, PagedSymbolicMemory)

        # The merged cell must be a z3 expression (If), not a plain int.
        merged_cell = merged_mem._get_cell(addr)
        assert merged_cell is not None
        assert not isinstance(merged_cell, int), "divergent cells must merge to z3 ITE, not concrete int"
        # z3 sexpr uses "ite" (SMT-LIB2), not "If".
        assert "ite" in merged_cell.sexpr()

    def test_merge_memory_cell_equal_not_guarded(self):
        """Memory cells equal in both states remain concrete, no guard."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        addr = 0x1000
        ss_a.state.mem._set_cell(addr, 0x41)
        ss_b.state.mem._set_cell(addr, 0x41)  # same byte

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_cell = simgr.active[0].state.mem._get_cell(addr)
        assert merged_cell == 0x41, "equal cells must not be wrapped in If"

    def test_merge_three_way(self):
        """Three states at the same cursor merge into one (pairwise left-fold)."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        x = z3.BitVec("three_x", 32)
        sims = []
        for i in range(3):
            ss = _fresh_sim_state(prog)
            ss.function = shared_fn
            ss.index = 0
            ss.state.regs["x0"] = SymbolicValue(expr=x, size=4)
            ss.state.solver.add(x == i)
            sims.append(ss)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = sims
        simgr.merge()

        assert len(simgr.active) == 1
        assert simgr.active[0].state.solver.satisfiable()

    def test_merge_explicit_only_run_does_not_auto_merge(self):
        """run() never calls merge automatically — explicit-only invariant."""
        # Build two states at the same function/index (both start at index 0).
        # After run() with a trivial RET, both should deadend independently
        # (not be auto-merged into one).
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        x = z3.BitVec("no_auto_x", 32)
        ss_a.state.solver.add(x > 0)
        ss_b.state.solver.add(x < 0)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.run()

        # Both should deadend separately (not merged).
        assert len(simgr.deadended) == 2
        assert len(simgr.active) == 0

    def test_merge_returns_self_for_chaining(self):
        """merge() returns self for chaining."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        result = simgr.merge()
        assert result is simgr

    # ------------------------------------------------------------------
    # Regression: call-stack divergence prevents merge
    # ------------------------------------------------------------------
    def test_merge_different_call_stacks_not_merged(self):
        """States at the same cursor but different call stacks are NOT merged.

        Two states share (function, index) but differ in their call_stack
        (different callers saved).  The default merge_key must keep them
        separate so a later RET pops the correct caller frame.
        """
        from ragnar_analysis_framework.core.state import CallFrame

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        # Build two fake caller functions.
        caller_fn_1 = _Fn([_inst("LLIL_RET")], name="caller1")
        caller_fn_2 = _Fn([_inst("LLIL_RET")], name="caller2")

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 0

        # Give each state a different call stack: A came from caller_fn_1,
        # B came from caller_fn_2.
        ss_a.state.call_stack.append(CallFrame(function=caller_fn_1, return_index=5))
        ss_b.state.call_stack.append(CallFrame(function=caller_fn_2, return_index=5))

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        # Different call stacks → same (fn, index) but different call-stack
        # key → two separate groups → both stay as separate states.
        assert len(simgr.active) == 2, (
            "States with different call stacks must NOT be merged "
            f"(got {len(simgr.active)} active states, expected 2)"
        )

    def test_merge_same_call_stack_are_merged(self):
        """States at the same cursor WITH the same call stack DO merge."""
        from ragnar_analysis_framework.core.state import CallFrame

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)
        caller_fn = _Fn([_inst("LLIL_RET")], name="shared_caller")

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 0

        # Same call stack in both states.
        for ss in (ss_a, ss_b):
            ss.state.call_stack.append(CallFrame(function=caller_fn, return_index=7))

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        assert len(simgr.active) == 1, (
            "States with identical call stacks at the same cursor must merge"
        )

    # ------------------------------------------------------------------
    # Regression: one-sided register definitions are guarded
    # ------------------------------------------------------------------
    def test_merge_one_sided_register_is_guarded_not_forced(self):
        """A register present in A only must NOT be forced to A's value on B's branch.

        Before the fix, val_b=None caused the register to be copied verbatim
        (unguarded) so the merged state asserted A's value even on the B branch.
        After the fix: merged = If(g, A_val, undef_fresh) so B's branch gets
        an unconstrained symbolic — provably NOT forced to A's value.
        """
        import re

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        x = z3.BitVec("onesided_x", 32)
        DEAD_val = 0xDEAD

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # A defines "rbx" = 0xDEAD; B does NOT define "rbx".
        ss_a.state.regs["rbx"] = SymbolicValue(
            expr=z3.BitVecVal(DEAD_val, 32), size=4
        )
        # B has a path constraint to distinguish it.
        ss_b.state.solver.add(x > 100)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_ss = simgr.active[0]
        merged_val = merged_ss.state.regs.get("rbx")

        # The merged register must be a symbolic ITE (not a bare concrete value).
        assert merged_val is not None, "rbx must appear in merged regs"
        assert hasattr(merged_val, "expr"), "merged rbx must be a SymbolicValue"
        assert "ite" in merged_val.expr.sexpr(), (
            f"one-sided register must be guarded as ITE, got: {merged_val.expr.sexpr()}"
        )

        # Find the guard.
        guard_expr = None
        for c in merged_ss.state.solver.constraints:
            m = re.search(r"__merge_guard_\d+__", c.sexpr())
            if m:
                guard_expr = z3.Bool(m.group(0))
                break
        assert guard_expr is not None, "guard must appear in constraints"

        # Under g=True (A's branch): rbx must be 0xDEAD.
        s_true = z3.Solver()
        for c in merged_ss.state.solver.constraints:
            s_true.add(c)
        s_true.add(guard_expr)
        assert s_true.check() == z3.sat
        rbx_true = s_true.model().eval(merged_val.expr, model_completion=True).as_long()
        assert rbx_true == DEAD_val, (
            f"Under g=True rbx must be 0xDEAD, got 0x{rbx_true:x}"
        )

        # Under g=False (B's branch): rbx must NOT be forced to 0xDEAD —
        # a solver must be able to produce a value != 0xDEAD.
        s_false = z3.Solver()
        for c in merged_ss.state.solver.constraints:
            s_false.add(c)
        s_false.add(z3.Not(guard_expr))
        s_false.add(merged_val.expr != DEAD_val)
        assert s_false.check() == z3.sat, (
            "Under g=False (B's branch) rbx must NOT be forced to 0xDEAD; "
            "it should be unconstrained (fresh undef)"
        )

    # ------------------------------------------------------------------
    # ConcreteDomain is refused; ConcolicDomain now merges
    # via domain.join(a, b, guard=g).
    # ------------------------------------------------------------------
    def test_merge_concrete_domain_raises_type_error(self):
        """merge() on ConcreteDomain states raises TypeError with a clear message.

        ConcreteDomain has no symbolic shadow, so a guarded merge would
        collapse to one branch's concrete value (lossy) — refuse instead.
        """
        from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        def _fresh_concrete_state():
            from ragnar_analysis_framework.core.state import State
            state: State[int] = State(bv=_bv(), domain=ConcreteDomain())
            return state

        from ragnar_analysis_framework.symbex.sim_manager import SimState

        ss_a = SimState(
            state=_fresh_concrete_state(), function=shared_fn, index=0, depth=0
        )
        ss_b = SimState(
            state=_fresh_concrete_state(), function=shared_fn, index=0, depth=0
        )

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]

        with pytest.raises(TypeError, match="ConcreteDomain"):
            simgr.merge()

    def test_merge_concolic_diverging_register_is_concolic_value_with_ite(self):
        """Concolic merge of a diverging register yields a ConcolicValue whose
        symbolic shadow is If(g, sym_a, sym_b) and whose concrete survives.

        The merged
        value type is ConcolicValue (NOT SymbolicValue), the concrete component
        is preserved, and the symbolic shadow is the guarded ITE.
        """
        from ragnar_analysis_framework.symbex.domain.concolic import (
            ConcolicValue,
        )

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a, ss_b = _fresh_concolic_pair(prog, shared_fn)

        sym_a = z3.BitVec("conc_a", 32)
        sym_b = z3.BitVec("conc_b", 32)
        # Diverging concolic register: distinct concrete AND distinct shadow.
        ss_a.state.regs["x0"] = ConcolicValue(concrete=0x11, symbolic=sym_a, size=4)
        ss_b.state.regs["x0"] = ConcolicValue(concrete=0x22, symbolic=sym_b, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        assert len(simgr.active) == 1
        merged_val = simgr.active[0].state.regs.get("x0")

        # Value type: ConcolicValue, NOT SymbolicValue.
        assert isinstance(merged_val, ConcolicValue), (
            f"concolic merge must yield ConcolicValue, got {type(merged_val).__name__}"
        )
        assert not isinstance(merged_val, SymbolicValue)

        # Concrete component survives (A's path is the guard-True branch).
        assert merged_val.concrete == 0x11

        # Symbolic shadow is a guarded ITE over the two input shadows.
        assert merged_val.symbolic is not None
        shadow_sexpr = merged_val.symbolic.sexpr()
        assert "ite" in shadow_sexpr, (
            f"concolic shadow must be a guarded ITE, got: {shadow_sexpr}"
        )
        assert "conc_a" in shadow_sexpr and "conc_b" in shadow_sexpr, (
            "the ITE must select between both input shadows"
        )
        # The guard appearing in the shadow is the merge guard.
        assert "__merge_guard_" in shadow_sexpr

    def test_merge_concolic_equal_register_not_guarded(self):
        """Concolic registers equal in both states stay verbatim (no ITE)."""
        from ragnar_analysis_framework.symbex.domain.concolic import (
            ConcolicValue,
        )

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a, ss_b = _fresh_concolic_pair(prog, shared_fn)

        shared_sym = z3.BitVec("conc_shared", 32)
        ss_a.state.regs["x0"] = ConcolicValue(concrete=0x7, symbolic=shared_sym, size=4)
        ss_b.state.regs["x0"] = ConcolicValue(concrete=0x7, symbolic=shared_sym, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_val = simgr.active[0].state.regs.get("x0")
        assert isinstance(merged_val, ConcolicValue)
        assert merged_val.concrete == 0x7
        assert merged_val.symbolic.sexpr() == shared_sym.sexpr()
        assert "ite" not in merged_val.symbolic.sexpr()

    def test_merge_concolic_one_sided_a_only(self):
        """A register present only in A merges to a guarded ConcolicValue.

        The shadow is If(g, A_shadow, undef_for_B); A's concrete survives.
        """
        from ragnar_analysis_framework.symbex.domain.concolic import (
            ConcolicValue,
        )

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a, ss_b = _fresh_concolic_pair(prog, shared_fn)

        a_sym = z3.BitVec("conc_only_a", 32)
        # A defines rbx; B does not.
        ss_a.state.regs["rbx"] = ConcolicValue(concrete=0xDEAD, symbolic=a_sym, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_val = simgr.active[0].state.regs.get("rbx")
        assert isinstance(merged_val, ConcolicValue), "one-sided merge must stay ConcolicValue"
        # A is the g=True branch, so A's concrete is preserved.
        assert merged_val.concrete == 0xDEAD
        shadow = merged_val.symbolic.sexpr()
        assert "ite" in shadow, "one-sided concolic register must be a guarded ITE"
        assert "conc_only_a" in shadow

    def test_merge_concolic_one_sided_b_only(self):
        """A register present only in B merges to a guarded ConcolicValue.

        The shadow is If(g, undef_for_A, B_shadow).
        """
        from ragnar_analysis_framework.symbex.domain.concolic import (
            ConcolicValue,
        )

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a, ss_b = _fresh_concolic_pair(prog, shared_fn)

        b_sym = z3.BitVec("conc_only_b", 32)
        # B defines rcx; A does not.
        ss_b.state.regs["rcx"] = ConcolicValue(concrete=0xBEEF, symbolic=b_sym, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_val = simgr.active[0].state.regs.get("rcx")
        assert isinstance(merged_val, ConcolicValue), "one-sided merge must stay ConcolicValue"
        shadow = merged_val.symbolic.sexpr()
        assert "ite" in shadow, "one-sided concolic register must be a guarded ITE"
        assert "conc_only_b" in shadow

    def test_merge_concolic_memory_cell_guarded(self):
        """Concolic memory merge reuses the domain-agnostic byte-cell path.

        PagedSymbolicMemory byte cells merge to If(g, cell_A, cell_B) regardless
        of the value domain — verify the concolic-state path still produces the
        guarded ITE cell.
        """

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a, ss_b = _fresh_concolic_pair(prog, shared_fn)

        addr = 0x2000
        ss_a.state.mem._set_cell(addr, 0x41)
        ss_b.state.mem._set_cell(addr, 0x42)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_cell = simgr.active[0].state.mem._get_cell(addr)
        assert merged_cell is not None
        assert not isinstance(merged_cell, int)
        assert "ite" in merged_cell.sexpr()

    def test_merge_guard_name_disjoint_from_program_vars(self):
        """Guard names use __merge_guard_N__ prefix, disjoint from undef_N vars."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        # The guard name must follow the disjoint naming convention.
        import re
        found_guard = False
        for c in simgr.active[0].state.solver.constraints:
            if re.search(r"__merge_guard_\d+__", c.sexpr()):
                found_guard = True
                break
        assert found_guard, "Guard variable must follow __merge_guard_N__ naming"

    # ------------------------------------------------------------------
    # divergent posix plugin state raises TypeError
    # ------------------------------------------------------------------
    def test_merge_divergent_posix_raises_type_error(self):
        """merge() raises TypeError when states have divergent posix fd buffers.

        If two paths consumed different amounts of stdin, the merged state
        cannot silently inherit A's read position — that corrupts B's branch.
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Seed different stdin content so their posix states diverge.
        ss_a.state.posix.feed(0, b"AAAA")
        ss_b.state.posix.feed(0, b"BBBB")

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]

        with pytest.raises(TypeError, match="posix"):
            simgr.merge()

    def test_merge_identical_posix_succeeds(self):
        """merge() succeeds when both states have identical posix plugin state."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Same stdin content in both states — equal posix, merge should work.
        ss_a.state.posix.feed(0, b"SAME")
        ss_b.state.posix.feed(0, b"SAME")

        # Give them different registers so the merge does something.
        ss_a.state.regs["x0"] = SymbolicValue(expr=z3.BitVec("p_x_a", 32), size=4)
        ss_b.state.regs["x0"] = SymbolicValue(expr=z3.BitVec("p_x_b", 32), size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()  # must not raise

        assert len(simgr.active) == 1

    # ------------------------------------------------------------------
    # divergent memory on non-paged backend raises TypeError
    # ------------------------------------------------------------------
    def test_merge_divergent_flat_memory_raises_type_error(self):
        """merge() raises TypeError when divergent cells appear on FlatByteMemory.

        FlatByteMemory cannot represent If(g, byte_A, byte_B) — a divergent
        cell must be refused rather than silently keeping A's byte.
        """
        from ragnar_analysis_framework.core.memory.flat import FlatByteMemory

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        # Build states with FlatByteMemory backends (not PagedSymbolicMemory).
        def _flat_sim_state():
            from ragnar_analysis_framework.core.state import State
            state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
            state.mem = FlatByteMemory()  # explicit concrete backend
            fn_inner = _Fn(prog)
            state.curr_function = fn_inner
            state.curr_index = 0
            return SimState(state=state, function=fn_inner, index=0, depth=0)

        ss_a = _flat_sim_state()
        ss_b = _flat_sim_state()
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Write different bytes to the same address.
        ss_a.state.mem[0x1000] = 0xAA
        ss_b.state.mem[0x1000] = 0xBB

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]

        with pytest.raises(TypeError, match="PagedSymbolicMemory"):
            simgr.merge()

    def test_merge_flat_memory_no_divergence_succeeds(self):
        """merge() succeeds on FlatByteMemory when no memory cells diverge.

        A register-only merge on a FlatByteMemory state is valid — the
        divergent-cell check must NOT trip when there is nothing to diverge.
        """
        from ragnar_analysis_framework.core.memory.flat import FlatByteMemory

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        def _flat_sym_state():
            from ragnar_analysis_framework.core.state import State
            state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
            state.mem = FlatByteMemory()
            fn_inner = _Fn(prog)
            state.curr_function = fn_inner
            state.curr_index = 0
            return SimState(state=state, function=fn_inner, index=0, depth=0)

        ss_a = _flat_sym_state()
        ss_b = _flat_sym_state()
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # Write the SAME byte to the same address in both states (no divergence).
        ss_a.state.mem[0x1000] = 0xCC
        ss_b.state.mem[0x1000] = 0xCC

        # Give them different register values so the merge is non-trivial.
        ss_a.state.regs["x0"] = SymbolicValue(expr=z3.BitVec("flat_xa", 32), size=4)
        ss_b.state.regs["x0"] = SymbolicValue(expr=z3.BitVec("flat_xb", 32), size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()  # must not raise

        assert len(simgr.active) == 1
        merged_val = simgr.active[0].state.regs.get("x0")
        assert merged_val is not None
        assert "ite" in merged_val.expr.sexpr()

    # ------------------------------------------------------------------
    # loop_counter merged via per-index max
    # ------------------------------------------------------------------
    def test_merge_loop_counter_is_per_index_max(self):
        """Merged loop_counter[idx] = max(A[idx], B[idx]) for all indices.

        Before the fix, the merged state took A's loop_counter verbatim,
        making the result depend on merge order and potentially under-counting
        B's visits.
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn

        # A visited idx 0 twice, idx 1 once, idx 2 not at all.
        ss_a.loop_counter = {0: 2, 1: 1}
        # B visited idx 0 once, idx 2 three times, idx 1 not at all.
        ss_b.loop_counter = {0: 1, 2: 3}

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        merged_lc = simgr.active[0].loop_counter
        assert merged_lc.get(0) == 2, f"idx 0: expected max(2,1)=2, got {merged_lc.get(0)}"
        assert merged_lc.get(1) == 1, f"idx 1: expected max(1,0)=1, got {merged_lc.get(1)}"
        assert merged_lc.get(2) == 3, f"idx 2: expected max(0,3)=3, got {merged_lc.get(2)}"

    # ------------------------------------------------------------------
    # Soundness: divergent var_scope must NOT merge (refuse, don't
    # corrupt).  var_scope is a path-dependent monotonic counter; two
    # states at the same cursor + call-stack reached via different call
    # histories carry different scope ids, and MLIL/HLIL vars are keyed by
    # (var_scope, name).  Merging them would strand one side's scoped var.
    # ------------------------------------------------------------------
    def test_merge_divergent_var_scope_not_merged(self):
        """Same cursor + same call-stack frames, but divergent var_scope (one
        branch made an extra returning call) → states must NOT be fused."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 0

        # B took an extra returning call before reconverging here, so its
        # monotonic var_scope counter advanced further than A's.  Both are at
        # the SAME cursor with EMPTY call stacks (the extra call already
        # returned), so the OLD merge_key (cursor + call-stack only) would
        # have fused them.
        ss_a.state.var_scope = 1
        ss_b.state.var_scope = 2

        # Each path holds its own scoped var_8 under its own namespace.
        a_val = z3.BitVec("a8", 32)
        b_val = z3.BitVec("b8", 32)
        ss_a.state.regs[(1, "var_8")] = SymbolicValue(expr=a_val, size=4)
        ss_b.state.regs[(2, "var_8")] = SymbolicValue(expr=b_val, size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        # Divergent scope → separate groups → both states survive intact.
        assert len(simgr.active) == 2, (
            "states with divergent var_scope must NOT be merged "
            f"(got {len(simgr.active)} active)"
        )
        # Neither side's scoped var was stranded: each survivor still reads
        # its own var_8 (the bug would have folded one into an If(g, …, undef)).
        scopes = {ss.state.var_scope for ss in simgr.active}
        assert scopes == {1, 2}
        for ss in simgr.active:
            got = ss.state.get_scoped_reg("var_8")
            assert got is not None
            expected = a_val if ss.state.var_scope == 1 else b_val
            assert got.expr.sexpr() == expected.sexpr(), (
                "scoped var_8 must be intact post-merge for "
                f"scope {ss.state.var_scope}"
            )

    def test_merge_same_var_scope_still_merges(self):
        """Control: identical var_scope at the same cursor → DO merge (the
        scope addition to merge_key must not over-refuse)."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        shared_fn = _Fn(prog)

        ss_a = _fresh_sim_state(prog)
        ss_b = _fresh_sim_state(prog)
        ss_a.function = shared_fn
        ss_b.function = shared_fn
        ss_a.index = 0
        ss_b.index = 0
        # Same scope (the common case: both reached here with the same call
        # history / scope cursor).
        ss_a.state.var_scope = 3
        ss_b.state.var_scope = 3

        ss_a.state.regs[(3, "var_8")] = SymbolicValue(expr=z3.BitVec("p", 32), size=4)
        ss_b.state.regs[(3, "var_8")] = SymbolicValue(expr=z3.BitVec("q", 32), size=4)

        simgr = SimulationManager([], adapter=adapter)
        simgr.stashes["active"] = [ss_a, ss_b]
        simgr.merge()

        assert len(simgr.active) == 1, (
            "states with identical var_scope at the same cursor must still merge"
        )
        merged = simgr.active[0]
        merged_val = merged.state.get_scoped_reg("var_8")
        assert merged_val is not None
        # Diverging scoped values fold into a guarded ITE (sound merge).
        assert "ite" in merged_val.expr.sexpr()


# ----------------------------------------------------------------------
# ExplorationTechnique base
# ----------------------------------------------------------------------
class TestExplorationTechniqueBase:
    def test_base_filter_passthrough(self):
        """The base ExplorationTechnique.filter is a passthrough."""
        t = ExplorationTechnique()
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        states = [_fresh_sim_state([_inst("LLIL_RET")])]
        result = t.filter(simgr, states, "active")
        assert result is states

    def test_base_complete_returns_false(self):
        t = ExplorationTechnique()
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        assert t.complete(simgr) is False

    def test_base_successors_returns_none(self):
        t = ExplorationTechnique()
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ss = _fresh_sim_state([_inst("LLIL_RET")])
        assert t.successors(simgr, ss) is None


# ----------------------------------------------------------------------
# DFS technique
# ----------------------------------------------------------------------
class TestDFSTechnique:
    def test_dfs_reverses_active_for_filter(self):
        """DFS filter returns active states in reversed order."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ss1 = _fresh_sim_state([_inst("LLIL_RET")])
        ss2 = _fresh_sim_state([_inst("LLIL_RET")])
        states = [ss1, ss2]

        dfs = DFS()
        result = dfs.filter(simgr, states, "active")
        assert result == [ss2, ss1]

    def test_dfs_passthrough_for_non_active(self):
        """DFS filter is a passthrough for stashes other than active."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ss1 = _fresh_sim_state([_inst("LLIL_RET")])
        ss2 = _fresh_sim_state([_inst("LLIL_RET")])
        states = [ss1, ss2]

        dfs = DFS()
        result = dfs.filter(simgr, states, "deadended")
        assert result == states


# ----------------------------------------------------------------------
# BFS technique
# ----------------------------------------------------------------------
class TestBFSTechnique:
    def test_bfs_preserves_insertion_order(self):
        """BFS filter returns states in insertion (FIFO) order."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ss1 = _fresh_sim_state([_inst("LLIL_RET")])
        ss2 = _fresh_sim_state([_inst("LLIL_RET")])
        states = [ss1, ss2]

        bfs = BFS()
        result = bfs.filter(simgr, states, "active")
        assert result == [ss1, ss2]


# ----------------------------------------------------------------------
# LoopSeer technique
# ----------------------------------------------------------------------
class TestLoopSeerTechnique:
    def test_loopseer_evicts_over_budget_states(self):
        """States with visit count > bound are moved to ``looping``.

        loop_counter is keyed by ``_loop_key(st)`` = ``(var_scope, index)``
        tuples, not bare ints.  A fresh state has var_scope=0 and index=0,
        so the key is ``(0, 0)``.
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ls = LoopSeer(bound=2)
        ls.setup(simgr)

        # Create a state that has visited index 0 three times (> bound=2).
        # Key is (var_scope=0, index=0) = (0, 0).
        ss_over = _fresh_sim_state([_inst("LLIL_RET")])
        ss_over.loop_counter[(0, 0)] = 3  # over budget

        ss_ok = _fresh_sim_state([_inst("LLIL_RET")])
        ss_ok.loop_counter[(0, 0)] = 1   # within budget

        result = ls.filter(simgr, [ss_over, ss_ok], "active")

        assert ss_ok in result
        assert ss_over not in result
        assert ss_over in simgr.stashes["looping"]
        assert simgr._budget_exhausted_count == 1

    def test_loopseer_creates_looping_stash(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ls = LoopSeer(bound=5)
        ls.setup(simgr)
        assert "looping" in simgr.stashes

    def test_loopseer_passthrough_for_non_active(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ls = LoopSeer(bound=2)
        ls.setup(simgr)
        ss = _fresh_sim_state([_inst("LLIL_RET")])
        ss.loop_counter[(0, 0)] = 999  # way over budget; key is (var_scope=0, index=0)
        result = ls.filter(simgr, [ss], "deadended")
        assert ss in result  # not evicted for non-active stash

    def test_loopseer_namespaced_key_evicts_correctly(self):
        """LoopSeer evicts states whose namespaced loop key exceeds the bound.

        Regression for the fix: LoopSeer used to read bare-int keys but
        _step_one writes (var_scope, index) tuple keys.  This test verifies
        that LoopSeer correctly reads the namespaced key and evicts states
        whose counter is over budget under a non-zero var_scope.
        """
        from ragnar_analysis_framework.symbex.sim_manager import _loop_key

        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ls = LoopSeer(bound=3)
        ls.setup(simgr)

        # State at index=5, var_scope=1 — a non-trivial namespaced key.
        ss = _fresh_sim_state([_inst("LLIL_RET")])
        ss.index = 5
        ss.state.var_scope = 1

        # Confirm the expected key.
        expected_key = (1, 5)
        assert _loop_key(ss) == expected_key

        # Seed counter OVER the bound under the namespaced key.
        ss.loop_counter[expected_key] = 4  # > bound=3 → must evict

        result = ls.filter(simgr, [ss], "active")
        assert ss not in result, "LoopSeer must evict state over budget under namespaced key"
        assert ss in simgr.stashes["looping"]
        assert simgr._budget_exhausted_count == 1

    def test_loopseer_wrong_key_is_not_evicted(self):
        """LoopSeer does NOT evict when the counter is stored under the wrong key.

        Control: seeding the counter under a bare-int key (the old buggy form)
        does NOT trigger eviction, proving LoopSeer reads the namespaced key.
        """
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ls = LoopSeer(bound=3)
        ls.setup(simgr)

        ss = _fresh_sim_state([_inst("LLIL_RET")])
        ss.index = 5
        ss.state.var_scope = 1
        # Seed under WRONG bare-int key (old form) — LoopSeer must ignore it.
        ss.loop_counter[5] = 999  # bare int, not (1, 5) — must NOT evict

        result = ls.filter(simgr, [ss], "active")
        assert ss in result, "Wrong-key counter must not trigger eviction"
        assert simgr._budget_exhausted_count == 0


# ----------------------------------------------------------------------
# LengthLimiter technique
# ----------------------------------------------------------------------
class TestLengthLimiterTechnique:
    def test_lengthlimiter_evicts_deep_states(self):
        """States with depth > max_length are moved to ``too_long``."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)

        ll = LengthLimiter(max_length=3)
        ll.setup(simgr)

        ss_deep = _fresh_sim_state([_inst("LLIL_RET")], depth=5)
        ss_ok = _fresh_sim_state([_inst("LLIL_RET")], depth=2)

        result = ll.filter(simgr, [ss_deep, ss_ok], "active")

        assert ss_ok in result
        assert ss_deep not in result
        assert ss_deep in simgr.stashes["too_long"]
        assert simgr._budget_exhausted_count == 1

    def test_lengthlimiter_creates_too_long_stash(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ll = LengthLimiter(max_length=10)
        ll.setup(simgr)
        assert "too_long" in simgr.stashes

    def test_lengthlimiter_passthrough_for_non_active(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ll = LengthLimiter(max_length=1)
        ll.setup(simgr)
        ss = _fresh_sim_state([_inst("LLIL_RET")], depth=999)
        result = ll.filter(simgr, [ss], "deadended")
        assert ss in result  # not evicted for non-active stash


# ----------------------------------------------------------------------
# Veritesting alias (now MergePoint)
# ----------------------------------------------------------------------
class TestVeritestingAlias:
    def test_veritesting_is_mergepoint(self):
        from ragnar_analysis_framework.symbex.sim_techniques import MergePoint

        assert Veritesting is MergePoint

    def test_veritesting_instantiates_as_mergepoint(self):
        vt = Veritesting()
        assert isinstance(vt, Veritesting)
        # setup() no longer raises — MergePoint is a real technique
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        simgr.use_technique(Veritesting())  # should not raise


# ----------------------------------------------------------------------
# state.solver-as-path-condition invariant
# ----------------------------------------------------------------------
class TestSolverAsPathCondition:
    def test_branch_predicate_added_to_solver(self):
        """After a fork, each child state's solver holds the branch predicate."""
        state = _fresh_state()
        x = z3.BitVec("solver_pc_x", 32)
        state.solver.add(x > 0)  # pre-existing constraint

        # Clone for the true branch.
        child_true = _clone_state(state)
        pred_true = x == 5
        child_true.solver.add(pred_true)

        # Clone for the false branch.
        child_false = _clone_state(state)
        pred_false = x != 5
        child_false.solver.add(pred_false)

        # Parent unchanged.
        assert len(state.solver.constraints) == 1
        # True branch has 2 constraints.
        assert len(child_true.solver.constraints) == 2
        # False branch has 2 constraints.
        assert len(child_false.solver.constraints) == 2
        # The two children are mutually exclusive.
        combined_solver = z3.Solver()
        for c in child_true.solver.constraints + child_false.solver.constraints:
            combined_solver.add(c)
        assert combined_solver.check() == z3.unsat

    def test_solver_constraints_are_path_condition(self):
        """path_condition_from_state reconstructs PathCondition correctly."""
        state = _fresh_state()
        assert _path_condition_from_state(state).expr is None  # empty → trivial

        x = z3.BitVec("pc_inv_x", 32)
        state.solver.add(x > 0)
        pc = _path_condition_from_state(state)
        assert pc.expr is not None

        # The PathCondition is satisfiable and its model satisfies x > 0.
        s = z3.Solver()
        s.add(pc.expr)
        assert s.check() == z3.sat


# ----------------------------------------------------------------------
# SimulationManager: budget limits work through internal guards
# ----------------------------------------------------------------------
class TestSimulationManagerBudgets:
    def _build_loop_fn(self):
        """A trivial loop: IF (x0==0) goto 2 else goto 0, RET at 2."""
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        return _Fn([
            _inst("LLIL_IF", condition=cond, true=2, false=0),
            _inst("LLIL_RET"),  # filler
            _inst("LLIL_RET"),  # exit
        ])

    def test_max_loop_iters_enforced(self):
        """max_loop_iters clips the loop before infinite expansion."""
        fn = self._build_loop_fn()
        adapter = _SymbexAdapter(LLILAdapter(registry=_empty_registry()))
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        simgr = SimulationManager(
            [ss], adapter=adapter,
            max_loop_iters=3,
            fork_budget=64,
            max_depth=64,
        )
        simgr.run()

        assert simgr.budget_exhausted_count >= 1

    def test_fork_budget_enforced(self):
        """fork_budget clips the total number of forks."""
        # Build a 5-IF chain to generate lots of forks.
        n = 5
        prog = []
        for i in range(n):
            cond = _inst(
                "LLIL_CMP_E",
                operands=[
                    _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                    _inst("LLIL_CONST", constant=i, size=4),
                ],
                size=4,
            )
            prog.append(_inst("LLIL_IF", condition=cond, true=n, false=i + 1))
        prog.append(_inst("LLIL_RET"))

        adapter = _SymbexAdapter(LLILAdapter(registry=_empty_registry()))
        fn = _Fn(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        simgr = SimulationManager(
            [ss], adapter=adapter,
            fork_budget=2,
            max_loop_iters=64,
            max_depth=64,
        )
        simgr.run()

        assert simgr.fork_count <= 2
        assert simgr.budget_exhausted_count >= 1

    def test_max_depth_enforced(self):
        """max_depth clips paths that fork too deep."""
        n = 5
        prog = []
        for i in range(n):
            cond = _inst(
                "LLIL_CMP_E",
                operands=[
                    _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                    _inst("LLIL_CONST", constant=i, size=4),
                ],
                size=4,
            )
            prog.append(_inst("LLIL_IF", condition=cond, true=n, false=i + 1))
        prog.append(_inst("LLIL_RET"))

        adapter = _SymbexAdapter(LLILAdapter(registry=_empty_registry()))
        fn = _Fn(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        simgr = SimulationManager(
            [ss], adapter=adapter,
            fork_budget=256,
            max_loop_iters=64,
            max_depth=2,
        )
        simgr.run()

        assert simgr.budget_exhausted_count >= 1


# ----------------------------------------------------------------------
# symbex_function wrapper: SymbexReport projection
# ----------------------------------------------------------------------
class TestSymbexFunctionWrapper:
    def test_single_ret_report(self):
        """symbex_function on a trivial RET produces a valid SymbexReport."""
        from ragnar_analysis_framework.symbex.driver import (
            CompletedPath,
            SymbexReport,
        )
        prog = [_inst("LLIL_RET")]
        bv = _bv()
        fn = _Fn(prog)
        report = symbex_function(bv, fn, registry=_empty_registry())
        assert isinstance(report, SymbexReport)
        assert len(report.completed_paths) == 1
        assert isinstance(report.completed_paths[0], CompletedPath)
        assert report.fork_count == 0
        assert report.pruned_paths == 0

    def test_if_fork_report(self):
        """symbex_function on an IF produces 2 completed paths."""
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        bv = _bv()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        state.set_reg("x0", state.domain.undef(4))
        report = symbex_function(bv, _Fn(prog), registry=_empty_registry(), seed_state=state)
        assert len(report.completed_paths) == 2
        assert report.fork_count == 1
        # path_condition must be non-trivial for non-trivial paths.
        for p in report.completed_paths:
            assert p.path_condition.expr is not None

    def test_pruned_paths_in_report(self):
        """Unsat forks are counted in pruned_paths."""
        outer_cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        inner_cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=1, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=outer_cond, true=2, false=4),
            _inst("LLIL_RET"),
            _inst("LLIL_IF", condition=inner_cond, true=5, false=4),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        bv = _bv()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        state.set_reg("x0", state.domain.undef(4))
        report = symbex_function(bv, _Fn(prog), registry=_empty_registry(), seed_state=state)
        assert report.pruned_paths >= 1


# ----------------------------------------------------------------------
# DFS order-parity tests.
# Assert that the new single-pop LIFO driver produces completed paths
# in EXACTLY the same order as the old worklist.pop() driver.
#
# Derivation of expected order:
#   Old driver: worklist.pop() = LIFO.  Fork appends true-branch then
#   false-branch; pop() returns false-branch first.  So the FIRST
#   completed path corresponds to the false branch of the outermost IF.
#
#   New driver with DFS: DFS.filter reverses the active list so index 0
#   is the newest (last-appended) state.  Successors are appended as
#   [true, false]; after DFS reversal the false branch is at index 0 and
#   is stepped first — same as old driver.
#
# Test strategy: record path condition satisfiability against the
# branch predicate to identify which path is "true branch" vs "false
# branch", then assert the first completed path is the false branch.
# ----------------------------------------------------------------------
class TestDFSOrderParity:
    """Lock DFS order so it cannot silently drift from the old driver."""

    def _build_single_if(self) -> tuple:
        """Build: IF (x0 == 0) → true=2, false=3; RET at 2 and 3.
        Returns (fn, x0_bv) where x0_bv is the raw z3 BitVec seeded.
        """
        x0_expr = z3.BitVec("x0_parity", 32)
        bv = _bv()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        state.set_reg("x0", SymbolicValue(expr=x0_expr, size=4))

        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),  # filler
            _inst("LLIL_RET"),  # true branch
            _inst("LLIL_RET"),  # false branch
        ]
        return _Fn(prog), state, x0_expr, bv

    def test_single_if_false_branch_completes_first(self):
        """The FALSE branch must be the FIRST completed path (LIFO parity).

        In LIFO order: true is appended first, false is appended second.
        Pop-from-right takes false first.  So completed_paths[0] is false.
        """
        fn, seed, x0_expr, bv = self._build_single_if()
        report = symbex_function(
            bv, fn, registry=_empty_registry(), seed_state=seed
        )
        assert len(report.completed_paths) == 2

        # Check which completed path satisfies x0 != 0 (false branch).
        first_pc = report.completed_paths[0].path_condition
        assert first_pc.expr is not None

        s_false = z3.Solver()
        s_false.add(first_pc.expr)
        s_false.add(x0_expr != 0)
        assert s_false.check() == z3.sat, (
            "First completed path must be the FALSE branch (x0 != 0 sat)"
        )
        # AND it must be contradicted by x0 == 0.
        s_true = z3.Solver()
        s_true.add(first_pc.expr)
        s_true.add(x0_expr == 0)
        assert s_true.check() == z3.unsat, (
            "First completed path must NOT be the TRUE branch (x0 == 0 unsat with its PC)"
        )

    def test_single_if_true_branch_completes_second(self):
        """The TRUE branch must be the SECOND completed path (LIFO parity)."""
        fn, seed, x0_expr, bv = self._build_single_if()
        report = symbex_function(
            bv, fn, registry=_empty_registry(), seed_state=seed
        )
        assert len(report.completed_paths) == 2

        second_pc = report.completed_paths[1].path_condition
        assert second_pc.expr is not None

        s_true = z3.Solver()
        s_true.add(second_pc.expr)
        s_true.add(x0_expr == 0)
        assert s_true.check() == z3.sat, (
            "Second completed path must be the TRUE branch (x0 == 0 sat)"
        )

    def test_order_stable_across_fork_budgets(self):
        """DFS LIFO order is stable: tighter budgets clip from the TAIL.

        With a single IF (fork_count=1), the full run completes both branches.
        With fork_budget=0 the fork is dropped → budget exhausted, 0 completed.
        With fork_budget>=1 both branches complete in DFS order (false first).

        This catches the batch-vs-stack regression: a batch stepper completes
        paths in a different order under a tight budget than a single-pop LIFO
        stepper.  We verify the order is consistent between budget=1 and
        budget=256 by checking the branch predicate of the first completed path.
        """
        x0_expr = z3.BitVec("x0_budget_order", 32)
        bv = _bv()

        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),  # filler
            _inst("LLIL_RET"),  # true branch  (index 2)
            _inst("LLIL_RET"),  # false branch (index 3)
        ]

        def _run(budget: int):
            state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
            state.mem = PagedSymbolicMemory()
            state.set_reg("x0", SymbolicValue(expr=x0_expr, size=4))
            return symbex_function(
                bv, _Fn(prog),
                registry=_empty_registry(),
                seed_state=state,
                fork_budget=budget,
                max_depth=64,
                max_loop_iters=64,
            )

        # Budget=0: fork_count(0) >= fork_budget(0) at check → dropped.
        r0 = _run(0)
        assert r0.budget_exhausted_paths >= 1
        assert len(r0.completed_paths) == 0

        # Budget=1 and budget=256: both complete both branches.
        # The first completed path must be the FALSE branch in both cases
        # (LIFO order: false appended last → popped first).
        for budget in (1, 256):
            r = _run(budget)
            assert len(r.completed_paths) == 2, (
                f"fork_budget={budget}: expected 2 completed paths, got "
                f"{len(r.completed_paths)}"
            )
            first_pc = r.completed_paths[0].path_condition
            assert first_pc.expr is not None, (
                f"fork_budget={budget}: first PC must not be trivial"
            )
            # False branch: x0 != 0 satisfiable under this PC.
            s_false = z3.Solver()
            s_false.add(first_pc.expr)
            s_false.add(x0_expr != 0)
            assert s_false.check() == z3.sat, (
                f"fork_budget={budget}: first completed path should be "
                f"FALSE branch (x0!=0 sat under PC)"
            )
            # True branch: x0 == 0 must be UNSAT under this PC.
            s_true = z3.Solver()
            s_true.add(first_pc.expr)
            s_true.add(x0_expr == 0)
            assert s_true.check() == z3.unsat, (
                f"fork_budget={budget}: first completed path should NOT "
                f"be TRUE branch (x0==0 must be unsat under PC)"
            )


# ----------------------------------------------------------------------
# Errored re-raise parity tests.
# ----------------------------------------------------------------------
class TestErroredReRaise:
    """The errored stash and re-raise behavior of symbex_function."""

    def test_errored_paths_field_on_report(self):
        """SymbexReport has an errored_paths field, default 0."""
        from ragnar_analysis_framework.symbex.driver import SymbexReport
        r = SymbexReport()
        assert hasattr(r, "errored_paths")
        assert r.errored_paths == 0

    def test_normal_run_errored_is_zero(self):
        """A normal symbex run reports errored_paths=0."""
        prog = [_inst("LLIL_RET")]
        report = symbex_function(_bv(), _Fn(prog), registry=_empty_registry())
        assert report.errored_paths == 0

    def test_simgr_errored_stash_populated_on_exception(self):
        """A state that raises during step goes to the errored stash."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        # Monkey-patch the adapter to raise on next step.
        _original_step = adapter.step
        def _raise_step(state, function, index):
            raise RuntimeError("injected test error")
        adapter.step = _raise_step

        simgr = SimulationManager([ss], adapter=adapter)
        simgr.run()

        assert len(simgr.errored) == 1
        assert simgr._last_exception is not None
        assert isinstance(simgr._last_exception, RuntimeError)

    def test_simgr_errored_does_not_reraise_internally(self):
        """SimulationManager.run() itself does NOT re-raise; it just stashes."""
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)

        def _raise_step(state, function, index):
            raise ValueError("injected value error")
        adapter.step = _raise_step

        simgr = SimulationManager([ss], adapter=adapter)
        # Should NOT raise — the simgr stores it, symbex_function re-raises.
        simgr.run()
        assert len(simgr.errored) == 1

    def test_symbex_function_reraises_on_unexpected_exception(self):
        """symbex_function re-raises if the errored stash is non-empty after run.

        We build a prog that triggers the re-raise path by patching
        SimulationManager.step to inject an error on the first state.
        """
        import ragnar_analysis_framework.symbex.sim_manager as _simgr_mod

        prog = [_inst("LLIL_RET")]
        bv = _bv()
        fn = _Fn(prog)

        original_SimulationManager = _simgr_mod.SimulationManager

        class _InjectedErrorSimgr(original_SimulationManager):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._injected = False

            def step(self, stash="active"):
                if not self._injected:
                    self._injected = True
                    # Directly populate errored + set _last_exception.
                    self.stashes["errored"].append(self.stashes[stash].pop(0))
                    self._last_exception = RuntimeError("injected for test")
                    return self
                return super().step(stash=stash)

        _simgr_mod.SimulationManager = _InjectedErrorSimgr
        try:
            with pytest.raises(RuntimeError, match="injected for test"):
                symbex_function(bv, fn, registry=_empty_registry())
        finally:
            _simgr_mod.SimulationManager = original_SimulationManager


# ----------------------------------------------------------------------
# Verification: summaries fire at MLIL (and HLIL) via the
# try_concretize-based callee resolution path.
#
# Previously, _get_function_at gated try_concretize behind
# il_prefix == "llil".  Under SymbolicDomain at MLIL/HLIL, a CONST
# call target is a SymbolicValue wrapping a concrete BitVecVal; without
# try_concretize, _as_int returned 0, get_function_at(0) returned None,
# and the visitor returned before reaching apply_summary_if_any — so
# summaries were silently skipped at MLIL/HLIL.
# ----------------------------------------------------------------------
class TestSummaryFiresAtMLIL:
    """Verify that procedure summaries fire at MLIL (and HLIL).

    Design: build a fake bv that returns a named callee from
    get_function_at(CALLEE_ADDR).  Register a summary for that name in a
    ProcedureRegistry.  Build a one-instruction MLIL CALL whose dest is
    a CONST pointing at CALLEE_ADDR.  Step the MLILAdapter and verify:

    * The return register (x0 on aarch64) receives the summary's return
      value (not whatever was there before — the summary DID fire).
    * The step result is fall-through (StepResult()), NOT a call_target
      (the callee is NOT descended into — black-box semantics preserved).

    The same test is replicated for HLILAdapter.
    """

    CALLEE_ADDR = 0x4000
    SENTINEL_VALUE = 0xCAFE_BABE

    def _make_bv_with_callee(self):
        """bv whose get_function_at(CALLEE_ADDR) returns a named fake callee."""
        fake_callee = SimpleNamespace(name="hook_fn", symbol=None)
        def _get_function_at(addr):
            if addr == self.CALLEE_ADDR:
                return fake_callee
            return None

        return SimpleNamespace(
            arch=SimpleNamespace(name="aarch64", regs=_AARCH64_REGS),
            get_function_at=_get_function_at,
        )

    def _make_registry(self):
        """ProcedureRegistry with 'hook_fn' summary that writes SENTINEL_VALUE."""
        from ragnar_analysis_framework.core.procedures import (
            ProcedureSummary,
            ProcedureRegistry,
        )

        def _hook_summary(state, bv, callee):
            return self.SENTINEL_VALUE

        reg = ProcedureRegistry()
        reg.register(ProcedureSummary("hook_fn", 0, _hook_summary))
        return reg

    def test_mlil_summary_fires_for_symbolic_const_target(self):
        """MLIL summary fires when call target is SymbolicValue(BitVecVal).

        Without the fix the return reg stays undef/0; with it the
        return reg is SENTINEL_VALUE.
        """
        from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        registry = self._make_registry()
        adapter = MLILAdapter(registry=registry)

        bv = self._make_bv_with_callee()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()

        # Build: MLIL_CALL(dest=MLIL_CONST(CALLEE_ADDR, size=8))
        # The dest is evaluated by _eval → visit_mlil_const → SymbolicDomain.const
        # → SymbolicValue(BitVecVal(CALLEE_ADDR, 64)).
        dest_inst = _inst("MLIL_CONST", constant=self.CALLEE_ADDR, size=8)
        call_inst = _inst("MLIL_CALL", dest=dest_inst, size=0)

        result = adapter.step(state, _Fn([call_inst]), 0)

        # Summary must have fired: x0 = SENTINEL_VALUE.
        x0 = state.regs.get("x0")
        assert x0 is not None, (
            "Summary did not fire: x0 unset.  "
            "Without try_concretize at MLIL the callee "
            "resolved to None and apply_summary_if_any was never reached."
        )
        # Under SymbolicDomain, the return value is a SymbolicValue wrapping
        # a concrete BitVecVal (since SENTINEL_VALUE is a plain int that
        # _write_return_value writes via state.set_reg).
        # Retrieve as int via _as_int (which unwraps SymbolicValue via int()).
        from ragnar_analysis_framework.core.il_adapter._visitor_base import _as_int
        x0_int = _as_int(x0)
        assert x0_int == self.SENTINEL_VALUE, (
            f"Summary return value not reflected: x0={x0_int:#x}, "
            f"expected {self.SENTINEL_VALUE:#x}.  Summary did not fire at MLIL."
        )

        # The call must NOT have triggered a descent (call_target must be None).
        assert result.call_target is None, (
            "MLIL must black-box un-summarised callees (descent is LLIL-only); "
            "summarised callees additionally fall through via StepResult()."
        )

    def test_hlil_summary_fires_for_symbolic_const_target(self):
        """HLIL summary fires when call target is SymbolicValue(BitVecVal).

        Mirrors the MLIL test but uses HLILAdapter and HLIL_CALL opcodes.
        """
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain

        registry = self._make_registry()
        adapter = HLILAdapter(registry=registry)

        bv = self._make_bv_with_callee()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()

        # Build: HLIL_CALL(dest=HLIL_CONST(CALLEE_ADDR, size=8))
        dest_inst = _inst("HLIL_CONST", constant=self.CALLEE_ADDR, size=8)
        call_inst = _inst("HLIL_CALL", dest=dest_inst, size=0)

        result = adapter.step(state, _Fn([call_inst]), 0)

        # Summary must have fired: x0 = SENTINEL_VALUE.
        x0 = state.regs.get("x0")
        assert x0 is not None, (
            "Summary did not fire at HLIL: x0 unset.  "
            "try_concretize was not called at HLIL."
        )
        from ragnar_analysis_framework.core.il_adapter._visitor_base import _as_int
        x0_int = _as_int(x0)
        assert x0_int == self.SENTINEL_VALUE, (
            f"HLIL summary return value not reflected: x0={x0_int:#x}, "
            f"expected {self.SENTINEL_VALUE:#x}."
        )

        # No descent at HLIL.
        assert result.call_target is None, "HLIL must not descend into summarised callees."


def _strict_run(instructions, **limits):
    from ragnar_analysis_framework.symbex.driver import build_strict_simulation_manager
    from ragnar_analysis_framework.symbex.run_types import RunBudgets

    budgets = dict(max_steps=20, max_forks=5, max_depth=4, max_loop_iters=3,
                   max_call_depth=4, max_solver_queries=20, solver_timeout_ms=500)
    budgets.update(limits)
    return build_strict_simulation_manager(_Fn(instructions), _fresh_state(), budgets=RunBudgets(**budgets))


def test_strict_unsupported_nested_operand_does_not_reach_next_address():
    manager = _strict_run([
        _inst("LLIL_SET_REG", address=0x200, dest=_op("x0"), size=8,
              src=_inst("LLIL_UNIMPL", size=8)),
        _inst("LLIL_NOP", address=0x201),
    ])
    manager.explore(find=0x201)
    p = manager.progress_snapshot()
    assert (p.found, p.unsupported, p.deadended, p.steps) == (0, 1, 0, 1)
    diagnostic, = manager.strict_run.diagnostics
    assert diagnostic.code == "unsupported_il"
    assert (diagnostic.machine_address, diagnostic.il_index) == (0x200, 0)


@pytest.mark.parametrize("limits, expected_steps", [
    ({"max_loop_iters": 2}, 2), ({"max_steps": 0}, 0), ({"max_steps": 1}, 1),
])
def test_strict_cutoff_counts_without_retaining_dead_state(limits, expected_steps):
    manager = _strict_run([_inst("LLIL_GOTO", address=0x200, dest=0)], **limits)
    manager.explore(find=0x201)
    p = manager.progress_snapshot()
    assert (p.cutoff, p.steps, p.active, p.deadended, p.unsat, p.found) == (1, expected_steps, 0, 0, 0, 0)


def test_strict_unexpected_not_implemented_is_error_not_skipped_step(monkeypatch):
    manager = _strict_run([_inst("LLIL_NOP", address=0x200), _inst("LLIL_NOP", address=0x201)])

    def broken(*args):
        raise NotImplementedError("unexpected implementation failure")

    monkeypatch.setattr(manager._adapter, "step", broken)
    manager.explore(find=0x201)
    p = manager.progress_snapshot()
    assert (p.errored, p.unsupported, p.found) == (1, 0, 0)
    assert manager.strict_run.diagnostics[-1].code == "execution_error"


@pytest.mark.parametrize('limit', ['max_forks', 'max_depth'])
def test_strict_fork_limits_are_cutoffs_not_prunes(limit):
    manager = _strict_run([
        _inst('LLIL_IF', condition=_inst('LLIL_REG', src=_op('x0'), size=8), true=1, false=2),
        _inst('LLIL_NOP'), _inst('LLIL_NOP'),
    ], **{limit: 0})
    manager.run()
    p = manager.progress_snapshot()
    assert (p.cutoff, p.unsat, p.forks, p.steps) == (1, 0, 0, 1)


def _strict_pointer_load(*, queries):
    manager = _strict_run([
        _inst('LLIL_SET_REG', address=0x200, dest=_op('x1'), size=8,
              src=_inst('LLIL_LOAD', src=_inst('LLIL_REG', src=_op('x0'), size=8), size=8)),
        _inst('LLIL_NOP', address=0x201),
    ], max_solver_queries=queries)
    state = manager.active[0].state
    pointer = state.solver.BVS('buffer', 64)
    state.set_reg('x0', SymbolicValue(expr=pointer, size=8))
    return manager, state, pointer


def test_strict_memory_and_model_extraction_share_run_budget():
    from ragnar_analysis_framework.core.sim.solver import SolverQueryBudgetExceeded

    manager, state, pointer = _strict_pointer_load(queries=3)
    state.solver.add(z3.Or(pointer == 16, pointer == 32))
    state.store(16, state.domain.const(1, 8), 8)
    state.store(32, state.domain.const(2, 8), 8)
    manager.explore(find=0x201)
    witness, = manager.found
    assert [d.code for d in witness.diagnostics] == ['address_specialized']
    assert manager.progress_snapshot().solver_queries == 3
    with pytest.raises(SolverQueryBudgetExceeded):
        manager.strict_run.solve_model(witness.state)
    assert manager.progress_snapshot().solver_queries == 3


def test_strict_free_pointer_is_not_a_fabricated_cell_or_unsat():
    manager, _, _ = _strict_pointer_load(queries=2)
    manager.explore(find=0x201)
    p = manager.progress_snapshot()
    assert (p.unsupported, p.unsat, p.found, p.solver_queries) == (1, 0, 0, 2)
    assert manager.strict_run.diagnostics[-1].code == 'underconstrained_pointer'


def test_strict_resolved_call_obeys_call_depth_limit():
    manager = _strict_run([
        _inst('LLIL_CALL', address=0x200, dest=_inst('LLIL_CONST_PTR', constant=0x300, size=8)),
        _inst('LLIL_NOP', address=0x201),
    ], max_call_depth=0)
    state = manager.active[0].state
    state.bv.arch = SimpleNamespace(
        name='x86_64', address_size=8, stack_pointer='rsp', link_reg=None,
        regs={'rsp': SimpleNamespace(size=8, full_width_reg='rsp', offset=0)},
    )
    state.set_reg('rsp', state.domain.const(0x7000, 8))
    target = SimpleNamespace(name='calendar', start=0x300, low_level_il=_Fn([_inst('LLIL_NOP')]))
    manager.active[0].state.bv.get_function_at = lambda address: target if address == 0x300 else None
    manager.run()
    assert manager.progress_snapshot().cutoff == 1
    assert manager.strict_run.diagnostics[-1].message == 'call depth limit'
