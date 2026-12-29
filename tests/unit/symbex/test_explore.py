"""Unit tests for simgr.explore() and the Explorer ExplorationTechnique.

Gated on z3 (``pytest.importorskip("z3")``) because SimState holds a
State[SymbolicValue] whose solver requires z3.

Coverage:
* ``_state_address`` — returns address attribute when present, None otherwise.
* ``_build_predicate`` — int, list-of-ints, callable normalisation.
* ``Explorer.setup`` — ensures stashes exist.
* ``Explorer._classify`` — moves states to found/avoided correctly.
* ``Explorer.complete`` — calls classify first, then signals num_find.
* ``Explorer`` avoid-takes-precedence over find.
* ``Explorer`` with callable predicate find/avoid.
* ``SimulationManager.explore()`` — predicate-based find/avoid on a
  constructed program:
  - find moves states to found stash.
  - avoid moves states to avoided stash.
  - num_find stops early.
  - avoid-precedence: a state matching both goes to avoided.
* ``SimulationManager.explore()`` — address-based find/avoid using fake
  instructions with ``.address`` attached.
* No-solution explore terminates (active empties, found stays empty).
* ``explore()`` returns self (chainable).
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
    DFS,
    Explorer,
    _build_predicate,
    _state_address,
)
from ragnar_analysis_framework.symbex.driver import (  # noqa: E402
    _SymbexAdapter,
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
# Fakes — matching conventions from test_sim_manager.py
# ----------------------------------------------------------------------

def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _inst(op_name: str, address: int | None = None, **fields: Any) -> SimpleNamespace:
    """Create a fake IL instruction.  Pass ``address=`` to attach a machine address."""
    ns = SimpleNamespace(operation=_op(op_name))
    if address is not None:
        ns.address = address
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


# ----------------------------------------------------------------------
# _state_address
# ----------------------------------------------------------------------

class TestStateAddress:
    def test_returns_none_when_no_address_attr(self):
        """Fake instructions without .address return None."""
        ss = _fresh_sim_state([_inst("LLIL_RET")])
        # _inst() without address= → no .address on the instruction ns
        assert _state_address(ss) is None

    def test_returns_address_when_present(self):
        """Fake instructions with .address= return that address."""
        ss = _fresh_sim_state([_inst("LLIL_RET", address=0xDEAD)])
        assert _state_address(ss) == 0xDEAD

    def test_returns_none_for_out_of_bounds_index(self):
        """When the index is past the end of the function, return None."""
        prog = [_inst("LLIL_RET")]
        state = _fresh_state()
        fn = _Fn(prog)
        ss = SimState(state=state, function=fn, index=999, depth=0)
        assert _state_address(ss) is None


# ----------------------------------------------------------------------
# _build_predicate
# ----------------------------------------------------------------------

class TestBuildPredicate:
    def _make_ss_with_addr(self, addr: int) -> SimState:
        return _fresh_sim_state([_inst("LLIL_RET", address=addr)])

    def test_int_matches_exact_address(self):
        pred = _build_predicate(0xABCD)
        assert pred(self._make_ss_with_addr(0xABCD)) is True
        assert pred(self._make_ss_with_addr(0x1234)) is False

    def test_int_no_match_when_no_address(self):
        """A state without .address on its instruction does not match an int goal."""
        pred = _build_predicate(0xABCD)
        ss = _fresh_sim_state([_inst("LLIL_RET")])
        assert pred(ss) is False

    def test_list_matches_any_of_set(self):
        pred = _build_predicate([0x100, 0x200, 0x300])
        assert pred(self._make_ss_with_addr(0x200)) is True
        assert pred(self._make_ss_with_addr(0x400)) is False

    def test_callable_passed_through(self):
        sentinel = object()
        call_args = []

        def my_pred(s):
            call_args.append(s)
            return s is sentinel  # noqa: E731

        pred = _build_predicate(my_pred)
        assert pred is my_pred
        result = pred(sentinel)  # type: ignore[arg-type]
        assert result is True
        assert call_args == [sentinel]

    def test_empty_list_never_matches(self):
        pred = _build_predicate([])
        assert pred(self._make_ss_with_addr(0x1000)) is False


# ----------------------------------------------------------------------
# Explorer.setup
# ----------------------------------------------------------------------

def _strict_explorer(program, **limits):
    from ragnar_analysis_framework.symbex.driver import build_strict_simulation_manager
    from ragnar_analysis_framework.symbex.run_types import RunBudgets

    budgets = dict(max_steps=20, max_forks=5, max_depth=4, max_loop_iters=3,
                   max_call_depth=4, max_solver_queries=20, solver_timeout_ms=500)
    budgets.update(limits)
    return build_strict_simulation_manager(_Fn(program), _fresh_state(), budgets=RunBudgets(**budgets))


def test_strict_contradictory_entry_cannot_be_found():
    manager = _strict_explorer([_inst("LLIL_NOP", address=0x1000)])
    manager.active[0].solver.add(z3.BoolVal(False))
    manager.explore(find=0x1000)
    assert not manager.found
    progress = manager.progress_snapshot()
    assert (progress.unsat, progress.steps, progress.solver_queries) == (1, 0, 1)


def test_strict_avoid_at_entry_wins_without_executing_opcode():
    manager = _strict_explorer([_inst("LLIL_UNIMPL", address=0x1000)])
    manager.explore(find=0x1000, avoid=0x1000)
    progress = manager.progress_snapshot()
    assert not manager.found
    assert (progress.avoided, progress.unsupported, progress.steps) == (1, 0, 0)


def test_strict_unknown_at_goal_is_not_unsat(monkeypatch):
    manager = _strict_explorer([_inst("LLIL_NOP", address=0x1000)])
    solver = manager.active[0].solver._get_solver()
    monkeypatch.setattr(solver, "check", lambda: z3.unknown)
    monkeypatch.setattr(solver, "reason_unknown", lambda: "injected unknown")
    manager.explore(find=0x1000)
    progress = manager.progress_snapshot()
    assert (progress.unknown, progress.unsat, progress.found, progress.solver_queries) == (1, 0, 0, 1)
    diagnostic, = manager.strict_run.diagnostics
    assert (diagnostic.code, diagnostic.message) == ("solver_unknown", "injected unknown")


def test_strict_query_limit_at_fork_preserves_sat_child():
    manager = _strict_explorer([
        _inst("LLIL_IF", address=0x10, condition=_inst("LLIL_REG", src=_op("x0"), size=8),
              true=1, false=2),
        _inst("LLIL_NOP", address=0x11), _inst("LLIL_NOP", address=0x12),
    ], max_solver_queries=2)
    manager.explore(find=[0x11, 0x12])
    p = manager.progress_snapshot()
    assert (p.found, p.forks, p.cutoff, p.solver_queries) == (1, 1, 1, 2)
    witness, = manager.found
    assert [d.code for d in witness.diagnostics] == ["undeclared_symbolic_read"]
    cutoff, = [d for d in manager.strict_run.diagnostics if d.code == "budget_cutoff"]
    assert cutoff.path_id != witness.path_id


def test_strict_goal_rechecks_seed_when_constraints_change_between_slices():
    manager = _strict_explorer([_inst("LLIL_NOP", address=0x10), _inst("LLIL_NOP", address=0x11)])
    manager.run(n=1)
    manager.active[0].solver.add(z3.BoolVal(False))
    manager.explore(find=0x11)
    p = manager.progress_snapshot()
    assert (p.steps, p.unsat, p.found, p.solver_queries) == (1, 1, 0, 2)


class TestExplorerSetup:
    def test_creates_find_and_avoid_stashes(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ex = Explorer(find=0xDEAD)
        ex.setup(simgr)
        assert "found" in simgr.stashes
        assert "avoided" in simgr.stashes

    def test_custom_stash_names(self):
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        simgr = SimulationManager([], adapter=adapter)
        ex = Explorer(find=0xDEAD, find_stash="my_found", avoid_stash="my_avoided")
        ex.setup(simgr)
        assert "my_found" in simgr.stashes
        assert "my_avoided" in simgr.stashes


# ----------------------------------------------------------------------
# Explorer._classify and Explorer.complete
# ----------------------------------------------------------------------

class TestExplorerClassify:
    def _make_simgr(self) -> SimulationManager:
        prog = [_inst("LLIL_RET")]
        adapter, fn = _make_adapter(prog)
        return SimulationManager([], adapter=adapter)

    def test_classify_moves_found_states(self):
        """States matching find go to found stash."""
        simgr = self._make_simgr()
        ex = Explorer(find=lambda s: s.depth == 42)
        ex.setup(simgr)

        ss_match = _fresh_sim_state([_inst("LLIL_RET")], depth=42)
        ss_nomatch = _fresh_sim_state([_inst("LLIL_RET")], depth=0)
        simgr.stashes["active"] = [ss_match, ss_nomatch]

        ex._classify(simgr)

        assert ss_match in simgr.stashes["found"]
        assert ss_nomatch not in simgr.stashes["found"]
        assert ss_nomatch in simgr.stashes["active"]
        assert ss_match not in simgr.stashes["active"]

    def test_classify_moves_avoided_states(self):
        """States matching avoid go to avoided stash."""
        simgr = self._make_simgr()
        ex = Explorer(find=lambda s: False, avoid=lambda s: s.depth == 99)
        ex.setup(simgr)

        ss_avoid = _fresh_sim_state([_inst("LLIL_RET")], depth=99)
        ss_ok = _fresh_sim_state([_inst("LLIL_RET")], depth=0)
        simgr.stashes["active"] = [ss_avoid, ss_ok]

        ex._classify(simgr)

        assert ss_avoid in simgr.stashes["avoided"]
        assert ss_ok in simgr.stashes["active"]
        assert ss_avoid not in simgr.stashes["active"]

    def test_avoid_takes_precedence_over_find(self):
        """A state matching both avoid and find must go to avoided, not found."""
        simgr = self._make_simgr()
        # Both predicates match any state.
        ex = Explorer(find=lambda s: True, avoid=lambda s: True)
        ex.setup(simgr)

        ss = _fresh_sim_state([_inst("LLIL_RET")])
        simgr.stashes["active"] = [ss]

        ex._classify(simgr)

        assert ss in simgr.stashes["avoided"]
        assert ss not in simgr.stashes["found"]
        assert ss not in simgr.stashes["active"]

    def test_no_avoid_never_moves_to_avoided(self):
        """Without an avoid goal, no state moves to avoided."""
        simgr = self._make_simgr()
        ex = Explorer(find=lambda s: False)
        ex.setup(simgr)

        ss = _fresh_sim_state([_inst("LLIL_RET")])
        simgr.stashes["active"] = [ss]
        ex._classify(simgr)

        assert simgr.stashes["avoided"] == []

    def test_complete_returns_true_when_num_find_reached(self):
        simgr = self._make_simgr()
        ex = Explorer(find=lambda s: True, num_find=2)
        ex.setup(simgr)

        ss1 = _fresh_sim_state([_inst("LLIL_RET")])
        ss2 = _fresh_sim_state([_inst("LLIL_RET")])
        simgr.stashes["active"] = [ss1, ss2]

        # complete() classifies first, then checks.
        done = ex.complete(simgr)
        assert done is True
        assert len(simgr.stashes["found"]) == 2

    def test_complete_returns_false_when_num_find_not_reached(self):
        simgr = self._make_simgr()
        ex = Explorer(find=lambda s: s.depth == 99, num_find=3)
        ex.setup(simgr)

        ss = _fresh_sim_state([_inst("LLIL_RET")], depth=0)
        simgr.stashes["active"] = [ss]

        done = ex.complete(simgr)
        assert done is False
        assert len(simgr.stashes["found"]) == 0


# ----------------------------------------------------------------------
# SimulationManager.explore() — predicate-based
# ----------------------------------------------------------------------

class TestSimulationManagerExplore:
    """Tests for explore() using callable predicates (no address mapping needed)."""

    def _build_if_program(self):
        """Build: IF (x0 == 0) → true branch RET, false branch RET.

        Returns (prog, adapter, fn, fresh_state).
        True branch is index 2 (depth=1 on that path).
        False branch is index 3 (depth=1 on that path, different solver PC).
        """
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
            _inst("LLIL_RET"),   # filler
            _inst("LLIL_RET"),   # true branch (x0 == 0)
            _inst("LLIL_RET"),   # false branch (x0 != 0)
        ]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)
        return simgr, state

    def test_predicate_find_populates_found_stash(self):
        """A callable find predicate captures matching states in found."""
        simgr, _ = self._build_if_program()
        # Find states at depth >= 1 (any branch child).
        simgr.explore(find=lambda s: s.depth >= 1, num_find=1)
        assert len(simgr.found) >= 1

    def test_explore_returns_self_for_chaining(self):
        simgr, _ = self._build_if_program()
        result = simgr.explore(find=lambda s: False)
        assert result is simgr

    def test_predicate_avoid_excludes_states(self):
        """States matching avoid go to avoided and are not stepped further."""
        simgr, _ = self._build_if_program()
        # Avoid everything — all branch children go to avoided.
        simgr.explore(
            find=lambda s: False,
            avoid=lambda s: s.depth >= 1,
        )
        assert len(simgr.avoided) >= 1
        assert len(simgr.found) == 0

    def test_num_find_stops_early(self):
        """num_find=1 stops once at least one found state exists.

        A single IF fork produces two successors in one step; both go into
        active and are classified together.  So `found` may have 1 or 2
        states after the step.  The invariant is: explore stops as soon as
        len(found) >= num_find — it does NOT guarantee exactly num_find.
        The check here is `>= 1` (stopped at or after the threshold).
        """
        simgr, _ = self._build_if_program()
        # Find ANY state at depth >= 1; stop after the first one.
        simgr.explore(find=lambda s: s.depth >= 1, num_find=1)
        # At least one state was pulled into found.
        assert len(simgr.found) >= 1
        # Active must be empty OR exploration was cut short (some states
        # in active are pre-find).  With a simple 1-IF program all paths
        # complete, so deadended + found should account for all paths.
        total = len(simgr.found) + len(simgr.deadended) + len(simgr.avoided) + len(simgr.active)
        assert total >= 1

    def test_avoid_precedence_over_find(self):
        """A state matching both find and avoid must be avoided, not found.

        Use ``avoid=lambda s: True`` so that ALL states (including depth-0
        ones) match avoid.  Also use ``find=lambda s: True`` so everything
        matches find too.  Avoid must win.
        """
        simgr, _ = self._build_if_program()
        # Both predicates accept everything — avoid should win for ALL states.
        simgr.explore(
            find=lambda s: True,
            avoid=lambda s: True,
            num_find=100,
        )
        # Nothing should be in found.
        assert len(simgr.found) == 0
        # Something should be in avoided.
        assert len(simgr.avoided) >= 1

    def test_no_solution_explore_terminates(self):
        """When no path matches find, active eventually empties and explore returns."""
        simgr, _ = self._build_if_program()
        # Unreachable find (depth == 999) — explore must terminate via budget.
        simgr.explore(find=lambda s: s.depth == 999)
        # Active is empty (all states deadended or budget-clipped).
        assert len(simgr.active) == 0
        assert len(simgr.found) == 0

    def test_explore_with_callable_find_and_avoid(self):
        """Callable find + callable avoid route states independently.

        Use a two-branch program where both branches have depth=1 but
        land at different IL indices (true branch at index 2, false branch
        at index 3).  We distinguish them by their IL index.
        """
        simgr, _ = self._build_if_program()

        def _is_true_branch(s: SimState) -> bool:
            """True branch: reached IF (x0==0) → index 2."""
            return s.depth >= 1 and s.index == 2

        def _is_false_branch(s: SimState) -> bool:
            """False branch: reached IF (x0==0) → index 3."""
            return s.depth >= 1 and s.index == 3

        simgr.explore(
            find=_is_true_branch,
            avoid=_is_false_branch,
            num_find=1,
        )
        # At least one state reached the true branch.
        assert len(simgr.found) >= 1, "no found states (true branch)"
        # Found states must be at index 2.
        for s in simgr.found:
            assert s.index == 2, f"found state is at index {s.index}, expected 2"
        # The false branch must be in avoided.
        assert len(simgr.avoided) >= 1, "no avoided states (false branch)"
        for s in simgr.avoided:
            assert s.index == 3, f"avoided state is at index {s.index}, expected 3"


# ----------------------------------------------------------------------
# SimulationManager.explore() — address-based with fake .address attrs
# ----------------------------------------------------------------------

class TestExploreAddressBased:
    """Tests using fake instructions with .address= for address-based find/avoid."""

    def _build_branching_with_addrs(self):
        """Build an IF program where instructions carry fake machine addresses.

        Layout (machine addrs for testing):
          0x1000 : IF (x0==0) → true=0x1100, false=0x1200
          0x1100 : RET  (true branch target)
          0x1200 : RET  (false branch target)

        IL indices and machine addresses are set consistently so that
        ``_state_address`` returns the expected addr when the state is AT
        that index.
        """
        # IL indices: 0=IF, 1=filler, 2=true_RET, 3=false_RET
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3, address=0x1000),
            _inst("LLIL_RET", address=0x1050),   # filler
            _inst("LLIL_RET", address=0x1100),   # true branch (x0==0)
            _inst("LLIL_RET", address=0x1200),   # false branch (x0!=0)
        ]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)
        return simgr

    def test_int_address_find(self):
        """explore(find=0x1100) captures the true-branch state."""
        simgr = self._build_branching_with_addrs()
        simgr.explore(find=0x1100)
        assert len(simgr.found) == 1
        # The found state must be at address 0x1100.
        found_addr = _state_address(simgr.found[0])
        assert found_addr == 0x1100

    def test_list_address_find(self):
        """explore(find=[0x1100, 0x1200]) captures both branches."""
        simgr = self._build_branching_with_addrs()
        simgr.explore(find=[0x1100, 0x1200], num_find=2)
        assert len(simgr.found) == 2
        found_addrs = {_state_address(s) for s in simgr.found}
        assert found_addrs == {0x1100, 0x1200}

    def test_int_address_avoid(self):
        """explore(avoid=0x1200) prevents false-branch from reaching deadended."""
        simgr = self._build_branching_with_addrs()
        simgr.explore(find=0x1100, avoid=0x1200)
        assert len(simgr.found) == 1
        assert _state_address(simgr.found[0]) == 0x1100
        # The false branch (0x1200) must be in avoided.
        assert len(simgr.avoided) == 1
        assert _state_address(simgr.avoided[0]) == 0x1200

    def test_avoid_precedence_with_addresses(self):
        """If find and avoid overlap, avoid wins."""
        simgr = self._build_branching_with_addrs()
        # Both find and avoid target 0x1100.
        simgr.explore(find=0x1100, avoid=0x1100, num_find=100)
        # 0x1100 must be in avoided, not found.
        assert len(simgr.found) == 0
        avoided_addrs = {_state_address(s) for s in simgr.avoided}
        assert 0x1100 in avoided_addrs

    def test_address_not_in_function_terminates(self):
        """explore with an address that no path reaches must terminate cleanly."""
        simgr = self._build_branching_with_addrs()
        simgr.explore(find=0xDEADBEEF)  # address never reached
        assert len(simgr.active) == 0
        assert len(simgr.found) == 0


# ----------------------------------------------------------------------
# Explorer composes with other techniques (DFS ordering preserved)
# ----------------------------------------------------------------------

class TestExplorerComposesDFS:
    """Explorer must compose correctly with the DFS ordering technique."""

    def test_dfs_plus_explorer_finds_state(self):
        """DFS + Explorer: a state at the target address is found."""
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3, address=0x1000),
            _inst("LLIL_RET", address=0x1050),
            _inst("LLIL_RET", address=0x1100),
            _inst("LLIL_RET", address=0x1200),
        ]
        adapter = _SymbexAdapter(LLILAdapter(registry=_empty_registry()))
        fn = _Fn(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)
        simgr.use_technique(DFS())
        simgr.explore(find=0x1100)

        assert len(simgr.found) >= 1
        assert _state_address(simgr.found[0]) == 0x1100


# ----------------------------------------------------------------------
# Manager-reuse safety: explore() cleanup and sequential calls
# ----------------------------------------------------------------------

class TestExploreManagerReuse:
    """Explorer must be removed from _techniques after explore() returns.

    Regression guard: Explorer was left permanently in
    _techniques, so a second explore() or run() call would accumulate stale
    Explorer instances and could prematurely signal completion.
    """

    def _build_two_branch_simgr(self):
        """Single-IF program with addressed instructions.

        Instruction layout (IL index → machine address):
          0: IF (x0==0) → true=2, false=3   @ 0x1000
          1: RET (filler)                    @ 0x1050
          2: RET (true branch, x0==0)        @ 0x1100
          3: RET (false branch, x0!=0)       @ 0x1200
        """
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3, address=0x1000),
            _inst("LLIL_RET", address=0x1050),
            _inst("LLIL_RET", address=0x1100),
            _inst("LLIL_RET", address=0x1200),
        ]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.set_reg("x0", state.domain.undef(4))
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        return SimulationManager([ss], adapter=adapter)

    def test_explore_removes_technique_on_normal_return(self):
        """After explore() returns normally, Explorer is gone from _techniques."""
        simgr = self._build_two_branch_simgr()
        initial_tech_count = len(simgr._techniques)

        simgr.explore(find=0x1100)

        # _techniques must be back to its pre-explore state.
        assert len(simgr._techniques) == initial_tech_count, (
            f"Explorer was not removed: _techniques now has "
            f"{len(simgr._techniques)} entries (was {initial_tech_count})"
        )
        # Specifically, no Explorer instance must remain.
        from ragnar_analysis_framework.symbex.sim_techniques import Explorer
        assert not any(isinstance(t, Explorer) for t in simgr._techniques)

    def test_second_explore_does_not_accumulate_techniques(self):
        """Calling explore() twice does not leave two Explorer instances.

        With the bug, the first explore() adds Explorer to _techniques and
        never removes it.  The second explore() adds another.  After two calls
        _techniques would have len == 2 (both Explorer instances).  With the
        fix it must be 0 (empty) after each call returns.
        """
        # Build a fresh manager with only the false branch in a new simgr
        # so we can call explore() twice with different goals.
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3, address=0x1000),
            _inst("LLIL_RET", address=0x1050),
            _inst("LLIL_RET", address=0x1100),
            _inst("LLIL_RET", address=0x1200),
        ]
        adapter, fn = _make_adapter(prog)
        state1 = _fresh_state()
        state1.set_reg("x0", state1.domain.undef(4))
        state1.curr_function = fn
        state1.curr_index = 0
        ss1 = SimState(state=state1, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss1], adapter=adapter)

        # First explore: find the true branch.
        simgr.explore(find=0x1100, num_find=1)
        after_first = len(simgr._techniques)

        # Seed active with a new state to give the second explore() something
        # to work on (the first explore may have emptied the stash).
        state2 = _fresh_state()
        state2.set_reg("x0", state2.domain.undef(4))
        state2.curr_function = fn
        state2.curr_index = 0
        ss2 = SimState(state=state2, function=fn, index=0, depth=0)
        simgr.stashes["active"].append(ss2)

        # Second explore: find the false branch.
        simgr.explore(find=0x1200, num_find=1)
        after_second = len(simgr._techniques)

        # The delta-count fix means this SECOND explore() actually searches for
        # its new goal (0x1200) instead of returning immediately just because
        # `found` was already non-empty from the first call.  Prove the new
        # goal was genuinely reached (non-tautological about search correctness).
        from ragnar_analysis_framework.symbex.sim_techniques import _state_address
        assert any(_state_address(s) == 0x1200 for s in simgr.found), (
            "second explore(find=0x1200) did not reach its new goal — "
            "manager-reuse / delta-count regression"
        )

        # Both calls must leave _techniques at the same baseline length.
        assert after_first == after_second, (
            f"Technique count grew from {after_first} to {after_second} "
            "after second explore() — Explorer was not cleaned up"
        )
        from ragnar_analysis_framework.symbex.sim_techniques import Explorer
        assert not any(isinstance(t, Explorer) for t in simgr._techniques), (
            "Explorer instance(s) left in _techniques after second explore()"
        )

    def test_run_after_explore_is_neutral(self):
        """run() after a completed explore() is a no-op (active is empty).

        With the bug, the persisted Explorer's complete() fires every run()
        iteration and may signal premature completion on the next exploration.
        With the fix, _techniques contains no Explorer so run() loops cleanly
        over an empty active stash.
        """
        simgr = self._build_two_branch_simgr()

        # Complete explore — all paths should be classified.
        simgr.explore(find=0x1100, avoid=0x1200)

        found_after_explore = len(simgr.found)
        avoided_after_explore = len(simgr.avoided)

        # run() on an empty active stash must be a no-op.
        simgr.run()

        # Stash counts must be unchanged.
        assert len(simgr.found) == found_after_explore
        assert len(simgr.avoided) == avoided_after_explore
        # No Explorer technique should be lurking.
        from ragnar_analysis_framework.symbex.sim_techniques import Explorer
        assert not any(isinstance(t, Explorer) for t in simgr._techniques)

    def test_initial_state_at_find_address_is_classified_immediately(self):
        """A state already AT the find address when explore() is called is found.

        This is the pre-classify bug: without the pre-step classify,
        explore() would step the initial state (executing a RET) and route
        it to deadended before ever checking the find predicate.

        We construct a single-instruction RET at address 0x1100 and call
        explore(find=0x1100).  With the fix, the pre-step classify fires,
        moves the state to found, and explore() returns without stepping.
        """
        # Single-instruction program: just a RET at the target address.
        prog = [_inst("LLIL_RET", address=0x1100)]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)

        simgr.explore(find=0x1100)

        assert len(simgr.found) == 1, (
            f"Initial state at find address was not pre-classified; "
            f"stashes: {simgr!r}"
        )
        assert len(simgr.deadended) == 0, (
            "State was stepped past the find address into deadended "
            "instead of being classified on entry"
        )

    def test_initial_state_at_avoid_address_is_classified_immediately(self):
        """A state already AT the avoid address when explore() is called is avoided.

        Analogous to the find case: without pre-step classify, an initial state
        sitting at the avoid address would be stepped first (potentially into
        a successor) before being classified.
        """
        prog = [_inst("LLIL_RET", address=0x1200)]
        adapter, fn = _make_adapter(prog)
        state = _fresh_state()
        state.curr_function = fn
        state.curr_index = 0
        ss = SimState(state=state, function=fn, index=0, depth=0)
        simgr = SimulationManager([ss], adapter=adapter)

        simgr.explore(find=0xDEAD, avoid=0x1200)

        assert len(simgr.avoided) == 1, (
            f"Initial state at avoid address was not pre-classified; "
            f"stashes: {simgr!r}"
        )
        assert len(simgr.deadended) == 0, (
            "State was stepped past the avoid address into deadended "
            "instead of being classified on entry"
        )
