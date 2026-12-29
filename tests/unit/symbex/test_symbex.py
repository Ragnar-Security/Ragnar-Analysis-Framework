"""Unit tests for `analyses.symbex`.

The whole file is gated on z3 being installed via
`pytest.importorskip("z3")` — symbex is a no-op in a venv without the
`symbex` extra, and the driver methods all need a real solver.

Tests build fake LLIL instructions the same way `test_llil_adapter.py`
does — `SimpleNamespace` objects whose `operation.name` matches
`LLIL_<OP>`. We don't import `binaryninja` at any point; the symbex
driver, the SymbolicDomain, and the LLILAdapter all run unchanged on
the fakes.

Coverage:

* Trivial function with one RET → exactly one completed path, no
  forks, no exhaustions.
* IF on a symbolic input → exactly two completed paths, one fork,
  no prunes.
* Nested IF (true branch contains another IF) → three completed paths
  when one inner branch is unreachable via cleanup; total of two forks.
* Loop bound: a backward branch under symbolic condition exceeds
  `max_loop_iters` → `budget_exhausted_paths > 0`.
* Depth limit: a depth-N IF chain with `max_depth = N-1` → at least
  one path is dropped via the depth guard.
* Fork budget: many forks with `fork_budget` smaller than the natural
  fork count → exhaustion fires.
* Pruning: a fork that produces an unsat successor (`x == 0 ∧ x == 1`)
  increments `pruned_paths`.
* `PathCondition.conjoin` builds an `And` node correctly; the
  trivially-True case (`expr is None`) is handled.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.driver import (  # noqa: E402
    CompletedPath,
    PathCondition,
    PathState,
    SymbexReport,
    _SymbexAdapter,
    symbex_function,
)
from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel  # noqa: E402
from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter  # noqa: E402
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import (  # noqa: E402
    PagedSymbolicMemory,
)
from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402


# ----------------------------------------------------------------------
# Fakes — minimal LLIL-instruction shape and a list-of-instructions
# function.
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
    "x2": _reg_info("x2", 0, 8),
    "x3": _reg_info("x3", 0, 8),
}


def _bv(callees: dict[int, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        arch=SimpleNamespace(name="aarch64", regs=_AARCH64_REGS),
        get_function_at=lambda addr: (callees or {}).get(addr),
    )


@dataclass
class _Fn:
    """List-shaped fake function. The symbex driver's adapter falls
    back to treating the function itself as the IL function when
    `low_level_il` is absent, so we don't need to nest IL here."""

    instructions: list
    name: str = "test"
    start: int = 0x1000

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


def _empty_registry() -> ProcedureRegistry:
    return ProcedureRegistry()


def _seed_symbolic_register(state: State[SymbolicValue], name: str, size: int = 4) -> SymbolicValue:
    """Replace `state.regs[name]` with a fresh free symbolic BitVec.

    Returns the SymbolicValue so the test can pluck the underlying z3
    expression for assertions on path conditions.
    """
    sv = state.domain.undef(size)
    state.regs[name] = sv
    return sv


# ----------------------------------------------------------------------
# PathCondition unit tests — small, no driver involvement.
# ----------------------------------------------------------------------
class TestPathCondition:
    def test_trivially_true_starts_with_none_expr(self):
        pc = PathCondition()
        assert pc.expr is None

    def test_conjoin_from_trivial_replaces_expr(self):
        x = z3.BitVec("x", 32)
        pc = PathCondition().conjoin(x == 0)
        assert pc.expr is not None
        solver = z3.Solver()
        solver.add(pc.expr)
        assert solver.check() == z3.sat

    def test_conjoin_builds_and_node(self):
        x = z3.BitVec("x", 32)
        pc = PathCondition().conjoin(x > 0).conjoin(x < 10)
        # Both constraints should be active.
        solver = z3.Solver()
        solver.add(pc.expr)
        assert solver.check() == z3.sat
        m = solver.model()
        # Model evaluation might omit `x`; if so any concrete int satisfies.
        val = m.eval(x, model_completion=True).as_long()
        assert 0 < val < 10

    def test_conjoin_immutable(self):
        """Conjoin returns a new PathCondition; parent is unchanged."""
        x = z3.BitVec("x", 32)
        parent = PathCondition().conjoin(x > 0)
        child = parent.conjoin(x < 10)
        assert parent.expr is not child.expr


# ----------------------------------------------------------------------
# Driver smoke tests — no forks.
# ----------------------------------------------------------------------
class TestTrivialFunction:
    def test_single_ret_completes_one_path(self):
        prog = [_inst("LLIL_RET")]
        bv = _bv()
        fn = _Fn(prog)

        report = symbex_function(bv, fn, registry=_empty_registry())
        assert len(report.completed_paths) == 1
        assert report.fork_count == 0
        assert report.pruned_paths == 0
        assert report.budget_exhausted_paths == 0

    def test_returns_report_type(self):
        prog = [_inst("LLIL_RET")]
        report = symbex_function(_bv(), _Fn(prog), registry=_empty_registry())
        assert isinstance(report, SymbexReport)
        for p in report.completed_paths:
            assert isinstance(p, CompletedPath)


# ----------------------------------------------------------------------
# Single IF on a symbolic input → two completed paths, one fork.
# ----------------------------------------------------------------------
class TestSingleFork:
    def _build(self):
        """Build a function:
            0:  IF (x0 == 0) goto 2 else goto 3
            1:  RET                # unreachable index — never visited
            2:  RET                # true branch
            3:  RET                # false branch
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
            _inst("LLIL_RET"),  # filler — never visited
            _inst("LLIL_RET"),  # true branch terminator
            _inst("LLIL_RET"),  # false branch terminator
        ]
        return _Fn(prog)

    def test_two_completed_paths(self):
        fn = self._build()
        bv = _bv()

        # Seed x0 as a free symbolic var by injecting an initial state
        # whose x0 is undef(4). We use seed_state for clarity.
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        report = symbex_function(
            bv,
            fn,
            registry=_empty_registry(),
            seed_state=state,
        )
        assert len(report.completed_paths) == 2
        assert report.fork_count == 1
        assert report.pruned_paths == 0
        assert report.budget_exhausted_paths == 0

    def test_each_path_has_a_path_condition(self):
        fn = self._build()
        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)
        report = symbex_function(
            _bv(), fn, registry=_empty_registry(), seed_state=state
        )
        # Both completed paths carry a non-trivial path condition.
        for p in report.completed_paths:
            assert p.path_condition.expr is not None
        # The two path conditions are mutually contradictory: their
        # conjunction is unsat.
        a, b = (p.path_condition.expr for p in report.completed_paths)
        solver = z3.Solver()
        solver.add(z3.And(a, b))
        assert solver.check() == z3.unsat


# ----------------------------------------------------------------------
# Nested IF: true branch contains another IF.
# ----------------------------------------------------------------------
class TestNestedIfBranches:
    def _build(self):
        """
            0:  IF (x0 < 10) goto 2 else goto 5      # outer
            1:  RET                                  # filler
            2:  IF (x0 < 5) goto 4 else goto 5       # inner (only on outer-true)
            3:  RET                                  # filler
            4:  RET                                  # outer-true + inner-true
            5:  RET                                  # outer-false OR inner-false
        """
        outer_cond = _inst(
            "LLIL_CMP_SLT",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=10, size=4),
            ],
            size=4,
        )
        inner_cond = _inst(
            "LLIL_CMP_SLT",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=5, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=outer_cond, true=2, false=5),  # 0
            _inst("LLIL_RET"),                                         # 1
            _inst("LLIL_IF", condition=inner_cond, true=4, false=5),   # 2
            _inst("LLIL_RET"),                                         # 3
            _inst("LLIL_RET"),                                         # 4
            _inst("LLIL_RET"),                                         # 5
        ]
        return _Fn(prog)

    def test_three_completed_paths_two_forks(self):
        fn = self._build()
        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
        )
        # Three completed paths in the simple symbolic case:
        #  (outer-true, inner-true)        => index 4
        #  (outer-true, inner-false)       => index 5
        #  (outer-false)                   => index 5
        assert len(report.completed_paths) == 3
        # Two forks: the outer + the inner along the outer-true branch.
        assert report.fork_count == 2
        # No path is unsat: x<5 ∧ x<10, ¬(x<5)∧(x<10), ¬(x<10) are all sat.
        assert report.pruned_paths == 0


# ----------------------------------------------------------------------
# Loop bound: a backward branch that the driver caps.
# ----------------------------------------------------------------------
class TestLoopBound:
    def _build(self):
        """A trivial infinite-ish loop under a symbolic condition.

            0:  IF (x0 == 0) goto 2 else goto 0    # loop back
            1:  RET                                # filler
            2:  RET                                # exit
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
            _inst("LLIL_IF", condition=cond, true=2, false=0),  # backwards edge
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        return _Fn(prog)

    def test_loop_bound_clips_at_least_one_path(self):
        fn = self._build()
        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        # Tight loop budget so we definitely clip something.
        report = symbex_function(
            _bv(),
            fn,
            max_loop_iters=3,
            max_depth=64,
            fork_budget=64,
            registry=_empty_registry(),
            seed_state=state,
        )
        # The false branch loops; the true branch is a quick exit. We
        # expect at least one completed path (the exit) plus at least
        # one budget-exhausted path (the loop hit max_loop_iters).
        assert len(report.completed_paths) >= 1
        assert report.budget_exhausted_paths >= 1


# ----------------------------------------------------------------------
# Depth limit.
# ----------------------------------------------------------------------
class TestDepthLimit:
    def _build_if_chain(self, n: int):
        """A linear chain of N IFs, each comparing x0 to a different const.

        Each IF's false branch falls through to the next IF; the true
        branch goes to the final RET. The fork count grows linearly with
        N. We use this to verify `max_depth` clips paths that try to go
        beyond the limit.
        """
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
            # true: jump to final RET; false: next index
            prog.append(_inst("LLIL_IF", condition=cond, true=n, false=i + 1))
        prog.append(_inst("LLIL_RET"))  # index n: terminator
        return _Fn(prog)

    def test_depth_limit_drops_paths(self):
        fn = self._build_if_chain(5)
        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        # Allow only 2 forks deep along any one path.
        report = symbex_function(
            _bv(),
            fn,
            max_depth=2,
            max_loop_iters=64,
            fork_budget=256,
            registry=_empty_registry(),
            seed_state=state,
        )
        assert report.budget_exhausted_paths >= 1


# ----------------------------------------------------------------------
# Fork budget.
# ----------------------------------------------------------------------
class TestForkBudget:
    def test_fork_budget_clips_run(self):
        # Reuse the depth-limit test's IF-chain; tight fork budget.
        prog = []
        n = 5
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

        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        report = symbex_function(
            _bv(),
            _Fn(prog),
            max_depth=64,
            max_loop_iters=64,
            fork_budget=2,
            registry=_empty_registry(),
            seed_state=state,
        )
        # Capped at 2 forks total.
        assert report.fork_count <= 2
        assert report.budget_exhausted_paths >= 1


# ----------------------------------------------------------------------
# Pruning: a fork that produces an unsat successor.
# ----------------------------------------------------------------------
class TestPruning:
    def test_contradictory_path_pruned(self):
        """Build a chain where the second IF's true branch is unsat
        given the first IF's true branch:

            0:  IF (x0 == 0) goto 2 else goto 4   # outer
            1:  RET (filler)
            2:  IF (x0 == 1) goto 5 else goto 4   # x0==0 already; x0==1 is unsat
            3:  RET (filler)
            4:  RET                                # false-or-merge
            5:  RET                                # unreachable: x0==0 ∧ x0==1
        """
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

        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        _seed_symbolic_register(state, "x0", size=4)

        report = symbex_function(
            _bv(),
            _Fn(prog),
            registry=_empty_registry(),
            seed_state=state,
        )
        # One pruned path (the x0==0 ∧ x0==1 branch).
        assert report.pruned_paths >= 1
        # All completed paths' conditions are satisfiable.
        for p in report.completed_paths:
            if p.path_condition.expr is None:
                continue
            solver = z3.Solver()
            solver.add(p.path_condition.expr)
            assert solver.check() == z3.sat


# ----------------------------------------------------------------------
# Integration smoke: concrete IF on a known input still flows correctly.
# ----------------------------------------------------------------------
class TestConcreteIfDoesNotFork:
    """An IF whose condition folds to a constant (e.g. CONST==CONST) has one
    successor. Forking on it would spend the depth and fork budgets on loops
    that do not depend on the input, such as printing a string.
    """

    def test_concrete_if_takes_one_edge(self):
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_CONST", constant=1, size=4),
                _inst("LLIL_CONST", constant=1, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        report = symbex_function(
            _bv(), _Fn(prog), registry=_empty_registry()
        )
        assert report.fork_count == 0
        assert report.pruned_paths == 0
        assert len(report.completed_paths) == 1

    @pytest.mark.parametrize(("value", "target"), [(1, 2), (0, 3)])
    def test_edge_matches_the_constant(self, value, target):
        prog = [
            _inst(
                "LLIL_IF",
                condition=_inst("LLIL_CONST", constant=value, size=1),
                true=2,
                false=3,
            )
        ]
        state = State(bv=_bv(), domain=SymbolicDomain())
        assert _SymbexAdapter(LLILAdapter()).step(state, prog, 0).next_index == target


# ----------------------------------------------------------------------
# Public API surface — make sure the exports exist and have the
# expected shape.
# ----------------------------------------------------------------------
class TestPublicAPI:
    def test_pathstate_dataclass_fields(self):
        bv = _bv()
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
        ps = PathState(
            state=state,
            function=_Fn([_inst("LLIL_RET")]),
            index=0,
            path_condition=PathCondition(),
            depth=0,
        )
        assert ps.state is state
        assert ps.depth == 0
        assert ps.loop_counter == {}

    def test_symbex_function_signature_kwargs(self):
        # All four guards are kwargs; calling with defaults still works.
        prog = [_inst("LLIL_RET")]
        report = symbex_function(
            _bv(),
            _Fn(prog),
            max_depth=64,
            max_loop_iters=32,
            fork_budget=256,
            registry=_empty_registry(),
        )
        assert isinstance(report, SymbexReport)


# ----------------------------------------------------------------------
# Symbolic-address STORE pin appears in path_condition.
# Symbolic-address LOAD routes through strategy layer.
# ----------------------------------------------------------------------


class TestSymbolicAddressStore:
    """Proof that a STORE with a genuinely-symbolic address:

    1. Uses ``mem.store_value_at_expr`` (``any`` strategy) to resolve the
       address, writes the value at the resolved cell, and emits a pin
       constraint ``addr_expr == chosen``.
    2. The driver folds the pin into the path's ``path_condition`` so the
       completed path carries the pin.
    """

    def _make_sym_addr(self) -> tuple[Any, Any]:
        """Return (symbolic z3 expr, SymbolicValue wrapping it)."""
        expr = z3.BitVec("sym_addr", 64)
        sv = SymbolicValue(expr=expr, size=8)
        return expr, sv

    def test_pending_constraints_populated_on_symbolic_store(self):
        """After a STORE with a symbolic address, adapter.pending_constraints
        is non-empty and contains a z3 BoolRef."""
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        addr_expr, addr_sv = self._make_sym_addr()
        # Build a STORE instruction: dest=symbolic_addr (as a REG), src=CONST.
        reg_dest = SimpleNamespace(name="x1")
        dest_inst = _inst("LLIL_REG", src=reg_dest, size=8)
        src_inst = _inst("LLIL_CONST", constant=0xDEAD, size=8)
        store_inst = _inst("LLIL_STORE", dest=dest_inst, src=src_inst, size=8)

        # Seed x1 with the symbolic address value.
        state.set_reg("x1", addr_sv)

        inner = LLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)

        # Build a fake 1-instruction function.
        fn = _Fn([store_inst])
        _result = adapter.step(state, fn, 0)

        assert adapter.pending_constraints, (
            "expected pending_constraints to be set after symbolic-address STORE; "
            f"got {adapter.pending_constraints!r}"
        )
        pin = adapter.pending_constraints[0]
        # Pin should be satisfiable and should assert addr == chosen.
        s = z3.Solver()
        s.add(pin)
        assert s.check() == z3.sat, "pin constraint should be satisfiable"

    def test_pin_in_completed_path_condition(self):
        """End-to-end: symbolic STORE → pin in completed path's path_condition.

        Function:
            0: LLIL_STORE [sym_addr] = CONST(0xDEAD)   (symbolic address)
            1: LLIL_RET

        The completed path's path_condition must include the ``addr == chosen``
        pin produced by the any strategy — proving the constraint was threaded
        from the adapter through the driver into the path state.
        """
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        addr_expr, addr_sv = self._make_sym_addr()
        reg_dest = SimpleNamespace(name="x1")
        dest_inst = _inst("LLIL_REG", src=reg_dest, size=8)
        src_inst = _inst("LLIL_CONST", constant=0xDEAD, size=8)
        store_inst = _inst("LLIL_STORE", dest=dest_inst, src=src_inst, size=8)

        state.set_reg("x1", addr_sv)

        prog = [store_inst, _inst("LLIL_RET")]
        fn = _Fn(prog)

        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
        )
        assert len(report.completed_paths) == 1, (
            f"expected exactly 1 completed path, got {len(report.completed_paths)}"
        )
        pc = report.completed_paths[0].path_condition
        assert pc.expr is not None, (
            "path_condition should contain the any-strategy pin constraint, "
            "not be trivially True"
        )
        # The pin asserts addr_expr == some_constant. Prove it: the pin
        # is satisfiable and assigns a concrete value to sym_addr.
        s = z3.Solver()
        s.add(pc.expr)
        assert s.check() == z3.sat
        m = s.model()
        chosen = m.eval(addr_expr, model_completion=True).as_long()
        # The value was actually stored at that concrete cell.
        assert state.mem.load_value(chosen, 8, domain) is not None

    def test_concrete_store_no_constraints(self):
        """A STORE with a CONCRETE address must NOT emit pending_constraints."""
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        # Concrete address: x1 = 0x4000 (concrete BitVecVal).
        concrete_sv = SymbolicValue(expr=z3.BitVecVal(0x4000, 64), size=8)
        state.set_reg("x1", concrete_sv)

        reg_dest = SimpleNamespace(name="x1")
        dest_inst = _inst("LLIL_REG", src=reg_dest, size=8)
        src_inst = _inst("LLIL_CONST", constant=0xBEEF, size=8)
        store_inst = _inst("LLIL_STORE", dest=dest_inst, src=src_inst, size=8)

        inner = LLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        fn = _Fn([store_inst])
        adapter.step(state, fn, 0)

        assert adapter.pending_constraints == [], (
            "concrete-address STORE must not emit pending_constraints"
        )


class TestSymbolicAddressLoad:
    """Proof that a LOAD with a genuinely-symbolic address routes through the
    strategy layer (``eval``) and returns a value rather than ``undef``."""

    def test_symbolic_load_returns_value_not_undef(self):
        """A SET_REG whose source is a LOAD from a symbolic address must:

        * NOT return the undef that the inner adapter's visit_llil_load would
          return (before the monkey-patch).
        * Return the value that was stored at the resolved cell.

        We pre-seed the memory with a concrete value at a specific cell, then
        constrain ``sym_addr == that_cell`` in the path condition, and confirm
        the load returns the seeded value rather than undef.
        """
        CELL = 0x8000  # concrete cell address we pre-seed
        SEEDED_BYTE = 0xAB

        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        mem = PagedSymbolicMemory()
        # Pre-seed the concrete cell.
        mem[CELL] = SEEDED_BYTE
        state.mem = mem

        # sym_addr is a free symbolic variable constrained to equal CELL.
        sym_addr = z3.BitVec("sym_addr", 64)
        addr_sv = SymbolicValue(expr=sym_addr, size=8)
        state.set_reg("x2", addr_sv)

        # Inject the path constraint (addr == CELL) into the memory backend
        # so the eval strategy resolves to CELL.
        pin = sym_addr == z3.BitVecVal(CELL, 64)
        mem.set_constraints([pin])

        # Build: SET_REG x0 = LOAD [x2].1
        reg_x2 = SimpleNamespace(name="x2")
        load_inst = _inst("LLIL_LOAD", src=_inst("LLIL_REG", src=reg_x2, size=8), size=1)
        reg_x0 = SimpleNamespace(name="x0", full_width_reg="x0", offset=0, size=8)
        set_reg_inst = _inst("LLIL_SET_REG", dest=reg_x0, src=load_inst, size=1)

        inner = LLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        fn = _Fn([set_reg_inst, _inst("LLIL_RET")])
        adapter.step(state, fn, 0)

        # x0 should now hold the byte we stored at CELL, not undef.
        x0 = state.get_reg("x0")
        assert x0 is not None
        # Under SymbolicDomain, a concrete load produces a SymbolicValue
        # whose expr simplifies to a BitVecVal(0xAB, 8).
        simplified = z3.simplify(x0.expr)
        assert isinstance(simplified, z3.BitVecNumRef), (
            f"expected concrete BitVecVal for x0 after load, "
            f"got {simplified!r} ({type(simplified).__name__})"
        )
        assert simplified.as_long() == SEEDED_BYTE

    def test_concrete_load_still_works(self):
        """A LOAD from a CONCRETE address must keep working after the patch."""
        CELL = 0x9000
        VALUE = 0x42

        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        mem = PagedSymbolicMemory()
        mem[CELL] = VALUE
        state.mem = mem

        # Concrete address as a BitVecVal.
        concrete_sv = SymbolicValue(expr=z3.BitVecVal(CELL, 64), size=8)
        state.set_reg("x3", concrete_sv)

        reg_x3 = SimpleNamespace(name="x3")
        load_inst = _inst("LLIL_LOAD", src=_inst("LLIL_REG", src=reg_x3, size=8), size=1)
        reg_x0 = SimpleNamespace(name="x0", full_width_reg="x0", offset=0, size=8)
        set_reg_inst = _inst("LLIL_SET_REG", dest=reg_x0, src=load_inst, size=1)

        inner = LLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        fn = _Fn([set_reg_inst, _inst("LLIL_RET")])
        adapter.step(state, fn, 0)

        x0 = state.get_reg("x0")
        assert x0 is not None
        simplified = z3.simplify(x0.expr)
        assert isinstance(simplified, z3.BitVecNumRef)
        assert simplified.as_long() == VALUE


class _RecordingPagedMemory(PagedSymbolicMemory):
    """``PagedSymbolicMemory`` that records every concrete cell address its
    ``load_value`` / ``store_value`` resolve to.

    Used by the same-step coherence test to prove that a single instruction
    which both LOADs from and STOREs to the same symbolic address resolves
    BOTH accesses to the SAME concrete cell.
    """

    def __init__(self) -> None:
        super().__init__()
        self.loaded_addrs: list[int] = []
        self.stored_addrs: list[int] = []
        # Snapshot of the injected constraint count at each symbolic LOAD.
        # The coherence fix requires the STORE pin to be present in the
        # constraint context BEFORE the same-step LOAD resolves.
        self.load_ctx_constraint_counts: list[int] = []

    def load_value_at_expr(
        self, addr_expr, size, domain, *, strategy=None, endianness="little"
    ):
        self.load_ctx_constraint_counts.append(len(self._ctx.constraints))
        return super().load_value_at_expr(
            addr_expr, size, domain, strategy=strategy, endianness=endianness
        )

    def load_value(self, addr, size, domain, endianness="little"):
        self.loaded_addrs.append(addr)
        return super().load_value(addr, size, domain, endianness)

    def store_value(self, addr, value, size, domain, endianness="little"):
        self.stored_addrs.append(addr)
        return super().store_value(addr, value, size, domain, endianness)


class TestSameStepAddressCoherence:
    """Same-step symbolic-address coherence.

    A single IL instruction that LOADs from and STOREs to the SAME symbolic
    pointer must resolve both accesses to the SAME concrete cell.  Before the
    fix, the LOAD-address eval ran (against the empty path condition) BEFORE the
    STORE pin was injected, so the solver was free to pick a different cell for
    the load.
    """

    def test_load_and_store_same_symbolic_addr_resolve_same_cell(self):
        """``*p = *p`` where ``p`` is a symbolic pointer over a multi-cell range.

        The single LLIL_STORE has dest = [x1] (symbolic addr) and
        src = LOAD [x1] (the SAME symbolic addr).  After the step, the LOAD and
        the STORE must have resolved to the SAME concrete cell.

        The pointer is constrained to an 8-cell window so the address is NOT
        forced to a single value: that is what makes the ordering observable —
        without the store pin injected before the load resolves, the load's
        ``eval`` strategy could pick a different cell in the window than the
        store's ``any`` strategy pinned.
        """
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        mem = _RecordingPagedMemory()
        state.mem = mem

        # x1 holds a symbolic 64-bit pointer constrained to an 8-cell window.
        # The window admits multiple satisfying cells, so the LOAD and STORE
        # are only guaranteed to coincide if the store pin is active when the
        # load resolves (the coherence invariant under test).
        sym_addr = z3.BitVec("sym_p", 64)
        addr_sv = SymbolicValue(expr=sym_addr, size=8)
        state.set_reg("x1", addr_sv)
        window_lo = 0x4000
        range_constraint = z3.And(
            z3.UGE(sym_addr, z3.BitVecVal(window_lo, 64)),
            z3.ULT(sym_addr, z3.BitVecVal(window_lo + 8, 64)),
        )
        # Inject the window as the path constraint (mirrors what the driver's
        # _sync_solver_to_memory does before each step).
        mem.set_constraints([range_constraint])

        reg_x1 = SimpleNamespace(name="x1")
        # src = LOAD [x1].1  — reads from the SAME symbolic pointer.
        load_inst = _inst(
            "LLIL_LOAD", src=_inst("LLIL_REG", src=reg_x1, size=8), size=1
        )
        # STORE [x1].1 = LOAD [x1].1
        store_inst = _inst(
            "LLIL_STORE",
            dest=_inst("LLIL_REG", src=reg_x1, size=8),
            src=load_inst,
            size=1,
        )

        inner = LLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        fn = _Fn([store_inst, _inst("LLIL_RET")])
        adapter.step(state, fn, 0)

        # The store must have been owned by the symbolic-store path (pin emitted).
        assert adapter.pending_constraints, (
            "expected a store pin after a symbolic-address STORE"
        )
        assert mem.loaded_addrs, "expected the LOAD on src to have resolved a cell"
        assert mem.stored_addrs, "expected the STORE to have resolved a cell"

        # Ordering invariant: when the same-step LOAD resolved, the store pin
        # was already present in the constraint context.  The prior context had
        # exactly one constraint (the window); the load must have seen TWO
        # (window + pin).  This is the load-bearing ordering.
        assert mem.load_ctx_constraint_counts, "expected the symbolic LOAD to run"
        assert mem.load_ctx_constraint_counts[0] >= 2, (
            "the same-step LOAD resolved BEFORE the store pin was injected "
            f"(saw {mem.load_ctx_constraint_counts[0]} constraint(s), expected "
            f">=2: window + store pin) — load/store may diverge"
        )

        load_cell = mem.loaded_addrs[0]
        store_cell = mem.stored_addrs[0]
        assert load_cell == store_cell, (
            f"same-step LOAD and STORE on the same symbolic pointer must resolve "
            f"to the SAME concrete cell; load={load_cell:#x} store={store_cell:#x}"
        )
        # Both must fall inside the constrained window.
        assert window_lo <= store_cell < window_lo + 8

        # And the pin actually pins sym_p to that very cell.
        pin = adapter.pending_constraints[0]
        s = z3.Solver()
        s.add(range_constraint)
        s.add(pin)
        assert s.check() == z3.sat
        m = s.model()
        pinned = m.eval(sym_addr, model_completion=True).as_long()
        assert pinned == store_cell


class TestUnderconstrainedPointerPolicy:
    """Deliberate underconstrained-pointer policy.

    A symbolic STORE address that is a totally-free symbolic variable (no path
    constraint anchoring it to a region) is the underconstrained case.  Under
    the opt-in ``prune`` policy the path is dropped and counted under
    ``unconstrained_paths`` (z3's fabricated 0x0 is refused).  Under ``warn``
    (the driver default) the path completes (legacy behaviour) and the count
    stays zero.
    """

    def _free_store_program(self):
        """Return (seed_state, fn) for: STORE [free_sym] = CONST; RET.

        The store address (x1) is a free symbolic 64-bit pointer with NO path
        constraint — the underconstrained case the policy targets.
        """
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        sym_addr = z3.BitVec("free_ptr", 64)
        state.set_reg("x1", SymbolicValue(expr=sym_addr, size=8))

        reg_dest = SimpleNamespace(name="x1")
        dest_inst = _inst("LLIL_REG", src=reg_dest, size=8)
        src_inst = _inst("LLIL_CONST", constant=0xDEAD, size=8)
        store_inst = _inst("LLIL_STORE", dest=dest_inst, src=src_inst, size=8)
        fn = _Fn([store_inst, _inst("LLIL_RET")])
        return state, fn

    def test_prune_policy_counts_unconstrained_not_completed(self):
        """``prune`` (opt-in): free pointer → unconstrained, not completed."""
        state, fn = self._free_store_program()
        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
            on_underconstrained="prune",
        )
        assert report.unconstrained_paths == 1, (
            f"prune policy should count the free-pointer path as unconstrained; "
            f"got unconstrained_paths={report.unconstrained_paths}"
        )
        assert len(report.completed_paths) == 0, (
            "prune policy must NOT complete a path that fabricated a free pointer; "
            f"got {len(report.completed_paths)} completed"
        )
        # The unconstrained drop is distinct from infeasible/budget/error counts.
        assert report.pruned_paths == 0
        assert report.errored_paths == 0

    def test_real_error_not_masked_by_later_underconstrained_drop(self):
        """A genuine adapter error must be re-raised even when a LATER path
        hit an underconstrained-pointer drop (which is last-write-wins on
        ``simgr._last_exception``).  Regression for the prune fail-fast hole.
        """
        from ragnar_analysis_framework.symbex.driver import _select_real_error
        from ragnar_analysis_framework.symbex.memory.concretization import (
            UnderconstrainedPointerError,
        )

        real = RuntimeError("genuine adapter bug")
        st_real = SimpleNamespace(_step_error=real)
        st_uc = SimpleNamespace(_step_error=UnderconstrainedPointerError("free_ptr", 0))
        # Errored in order: real first, underconstrained second; last_exception
        # is the underconstrained one (the masking scenario).
        chosen = _select_real_error(
            [st_real, st_uc], UnderconstrainedPointerError("free_ptr", 0)
        )
        assert chosen is real, "the genuine error must win over the underconstrained drop"

        # Only underconstrained drops → nothing to re-raise.
        assert _select_real_error(
            [st_uc], UnderconstrainedPointerError("free_ptr", 0)
        ) is None

        # No per-state error but a real last_exception → fall back to it.
        boom = ValueError("boom")
        assert _select_real_error([SimpleNamespace()], boom) is boom

    def test_warn_is_the_driver_default(self):
        """Omitting ``on_underconstrained`` defaults to ``warn``.

        ``prune`` is not the driver default because the free-pointer
        detection also flags structured ``base+offset`` accesses off
        uninitialised registers (common during descent), so pruning by default
        regresses the validated branchy 121-path anchor.  The default is
        therefore ``warn``;
        ``prune`` is opt-in.  See ``_configure_underconstrained_policy``.
        """
        state, fn = self._free_store_program()
        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
        )
        # Default warn → path completes, not counted as unconstrained.
        assert report.unconstrained_paths == 0
        assert len(report.completed_paths) == 1

    def test_warn_policy_completes_with_warning(self):
        """``warn``: free pointer completes (legacy behaviour), count stays zero."""
        state, fn = self._free_store_program()
        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
            on_underconstrained="warn",
        )
        assert report.unconstrained_paths == 0, (
            "warn policy must NOT count the path as unconstrained"
        )
        assert len(report.completed_paths) == 1, (
            f"warn policy should complete the path (legacy behaviour); "
            f"got {len(report.completed_paths)} completed"
        )

    def test_policy_accepts_enum_value(self):
        """The ``OnUnderconstrained`` enum is accepted directly (not just str)."""
        from ragnar_analysis_framework.symbex.memory.concretization import (
            OnUnderconstrained,
        )

        state, fn = self._free_store_program()
        report = symbex_function(
            _bv(),
            fn,
            registry=_empty_registry(),
            seed_state=state,
            on_underconstrained=OnUnderconstrained.PRUNE,
        )
        assert report.unconstrained_paths == 1


class TestUnderconstrainedStrategyHook:
    """Strategy-level unit coverage for the ``on_underconstrained`` hook.

    Exercises ``ConcretizationStrategy._model_value`` directly (no driver) so
    the policy branches are tested in isolation.
    """

    def _free_addr(self):
        return z3.BitVec("free_addr_hook", 64)

    def test_warn_default_returns_fabricated_value(self):
        from ragnar_analysis_framework.symbex.memory.concretization import (
            AnyStrategy,
            ConstraintContext,
            OnUnderconstrained,
        )

        strat = AnyStrategy()
        assert strat.on_underconstrained is OnUnderconstrained.WARN
        res = strat.resolve(self._free_addr(), 8, ConstraintContext())
        # WARN completes (returns an address) rather than raising.
        assert res.addresses == [0x0]

    def test_prune_raises_underconstrained_error(self):
        from ragnar_analysis_framework.symbex.memory.concretization import (
            AnyStrategy,
            ConstraintContext,
            OnUnderconstrained,
            UnderconstrainedPointerError,
        )

        strat = AnyStrategy()
        strat.on_underconstrained = OnUnderconstrained.PRUNE
        with pytest.raises(UnderconstrainedPointerError):
            strat.resolve(self._free_addr(), 8, ConstraintContext())

    def test_use_hint_biases_into_region_window(self):
        from ragnar_analysis_framework.symbex.memory.concretization import (
            EvalStrategy,
            ConstraintContext,
            OnUnderconstrained,
        )

        strat = EvalStrategy()
        strat.on_underconstrained = OnUnderconstrained.USE_HINT
        lo, hi = 0x7000_0000, 0x7000_1000
        strat.region_hint = (lo, hi)
        res = strat.resolve(self._free_addr(), 8, ConstraintContext())
        assert res.addresses, "use_hint should resolve an address, not prune"
        assert lo <= res.addresses[0] < hi, (
            f"use_hint should bias the free pointer into [{lo:#x}, {hi:#x}); "
            f"got {res.addresses[0]:#x}"
        )

    def test_use_hint_without_hint_degrades_to_warn(self):
        from ragnar_analysis_framework.symbex.memory.concretization import (
            EvalStrategy,
            ConstraintContext,
            OnUnderconstrained,
        )

        strat = EvalStrategy()
        strat.on_underconstrained = OnUnderconstrained.USE_HINT
        # No region_hint set → degrade to WARN (return fabricated value).
        res = strat.resolve(self._free_addr(), 8, ConstraintContext())
        assert res.addresses == [0x0]


# ----------------------------------------------------------------------
# HLIL symbolic-address STORE/LOAD routing via _SymbexAdapter.
# HLIL_ASSIGN(dest=HLIL_DEREF(sym_addr)) → pin in path_condition.
# HLIL_DEREF(sym_addr) in expression context → strategy-resolved value.
# ----------------------------------------------------------------------


class TestHLILSymbolicAddressStore:
    """Proof that HLIL_ASSIGN with HLIL_DEREF dest and a symbolic address:
    1. Routes through ``mem.store_value_at_expr`` (``any`` strategy).
    2. Emits a pin constraint into ``pending_constraints``.
    3. The driver folds the pin into the completed path's ``path_condition``.
    """

    def _make_hlil_store(self, addr_reg_name: str, stored_value: int) -> Any:
        """Build: HLIL_ASSIGN dest=HLIL_DEREF(VAR(addr_reg)) src=CONST(stored_value)."""
        deref_src = _inst("HLIL_VAR", var=SimpleNamespace(name=addr_reg_name), size=8)
        dest_deref = _inst("HLIL_DEREF", src=deref_src, size=8)
        src_const = _inst("HLIL_CONST", constant=stored_value, size=8)
        return _inst("HLIL_ASSIGN", dest=dest_deref, src=src_const, size=8)

    def test_pending_constraints_populated_on_symbolic_hlil_store(self):
        """After HLIL_ASSIGN(DEREF(sym_addr)) with symbolic addr, pending_constraints
        must be set."""
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        sym_addr = z3.BitVec("hlil_sym_addr", 64)
        # HLIL vars are frame-scoped; seed v1 via the scoped accessor.
        state.set_scoped_reg("v1", SymbolicValue(expr=sym_addr, size=8))

        inner = HLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        store_inst = self._make_hlil_store("v1", 0xBEEF)
        fn = _Fn([store_inst])
        adapter.step(state, fn, 0)

        assert adapter.pending_constraints, (
            "expected pending_constraints after symbolic-address HLIL_ASSIGN/DEREF store; "
            f"got {adapter.pending_constraints!r}"
        )
        # Pin must be satisfiable.
        s = z3.Solver()
        s.add(adapter.pending_constraints[0])
        assert s.check() == z3.sat

    def test_hlil_store_pin_in_completed_path_condition(self):
        """End-to-end: HLIL symbolic STORE pin appears in completed path_condition.

        Function:
            0: HLIL_ASSIGN dest=HLIL_DEREF(v1) src=CONST(0xBEEF)  (symbolic addr)
            1: HLIL_RET

        The completed path's path_condition must carry the ``addr == chosen`` pin.
        """
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        sym_addr = z3.BitVec("hlil_sym_addr2", 64)
        state.set_scoped_reg("v1", SymbolicValue(expr=sym_addr, size=8))

        store_inst = self._make_hlil_store("v1", 0xBEEF)

        report = symbex_function(
            _bv(),
            _Fn([store_inst, _inst("HLIL_RET")]),
            il_level=ILLevel.HLIL,
            registry=_empty_registry(),
            seed_state=state,
        )
        assert len(report.completed_paths) == 1
        pc = report.completed_paths[0].path_condition
        assert pc.expr is not None, (
            "path_condition should contain the any-strategy pin from the HLIL store"
        )
        s = z3.Solver()
        s.add(pc.expr)
        assert s.check() == z3.sat

    def test_concrete_hlil_store_no_constraints(self):
        """HLIL_ASSIGN with a CONCRETE DEREF address must NOT emit pending_constraints."""
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        state.mem = PagedSymbolicMemory()

        # Concrete address as BitVecVal. HLIL vars are frame-scoped —
        # the adapter reads v2 via get_scoped_reg, so seed it the same way.
        state.set_scoped_reg("v2", SymbolicValue(expr=z3.BitVecVal(0x5000, 64), size=8))

        inner = HLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)
        store_inst = self._make_hlil_store("v2", 0xCAFE)
        fn = _Fn([store_inst])
        adapter.step(state, fn, 0)

        assert adapter.pending_constraints == [], (
            "concrete-address HLIL_ASSIGN/DEREF must not emit pending_constraints"
        )


class TestHLILSymbolicAddressLoad:
    """Proof that HLIL_DEREF with a symbolic address (expression context,
    i.e. the RHS of HLIL_ASSIGN dest=HLIL_VAR) routes through the strategy
    layer and returns a value rather than ``undef``."""

    def _make_hlil_set_var_from_load(self, dest_var_name: str, addr_var_name: str, load_size: int) -> Any:
        """Build: HLIL_ASSIGN dest=HLIL_VAR(dest_var) src=HLIL_DEREF(HLIL_VAR(addr_var))."""
        addr_sub = _inst("HLIL_VAR", var=SimpleNamespace(name=addr_var_name), size=8)
        deref_src = _inst("HLIL_DEREF", src=addr_sub, size=load_size)
        dest_var = _inst("HLIL_VAR", var=SimpleNamespace(name=dest_var_name), size=load_size)
        return _inst("HLIL_ASSIGN", dest=dest_var, src=deref_src, size=load_size)

    def test_symbolic_hlil_load_returns_value_not_undef(self):
        """HLIL_DEREF from a pinned symbolic address must return the seeded cell value."""
        CELL = 0xA000
        SEEDED_BYTE = 0xCC

        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        mem = PagedSymbolicMemory()
        mem[CELL] = SEEDED_BYTE
        state.mem = mem

        sym_addr = z3.BitVec("hlil_load_addr", 64)
        addr_sv = SymbolicValue(expr=sym_addr, size=8)
        state.set_scoped_reg("v3", addr_sv)

        # Constrain addr to CELL so the eval strategy resolves there.
        mem.set_constraints([sym_addr == z3.BitVecVal(CELL, 64)])

        inner = HLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)

        assign_inst = self._make_hlil_set_var_from_load("result_var", "v3", 1)
        fn = _Fn([assign_inst, _inst("HLIL_RET")])
        adapter.step(state, fn, 0)

        result = state.get_scoped_reg("result_var")
        assert result is not None, "result_var should be set after the HLIL load"
        simplified = z3.simplify(result.expr)
        assert isinstance(simplified, z3.BitVecNumRef), (
            f"expected concrete BitVecNumRef for result_var, got {simplified!r}"
        )
        assert simplified.as_long() == SEEDED_BYTE

    def test_concrete_hlil_deref_still_works(self):
        """HLIL_DEREF from a CONCRETE address must still return the correct value."""
        CELL = 0xB000
        VALUE = 0x77

        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=_bv(), domain=domain)
        mem = PagedSymbolicMemory()
        mem[CELL] = VALUE
        state.mem = mem

        state.set_scoped_reg("v4", SymbolicValue(expr=z3.BitVecVal(CELL, 64), size=8))

        inner = HLILAdapter(registry=_empty_registry())
        adapter = _SymbexAdapter(inner)

        assign_inst = self._make_hlil_set_var_from_load("result_var2", "v4", 1)
        fn = _Fn([assign_inst, _inst("HLIL_RET")])
        adapter.step(state, fn, 0)

        result = state.get_scoped_reg("result_var2")
        assert result is not None
        simplified = z3.simplify(result.expr)
        assert isinstance(simplified, z3.BitVecNumRef)
        assert simplified.as_long() == VALUE
