"""Path accounting and shared solver budget for opt-in strict LLIL exploration."""
from __future__ import annotations

from collections import Counter
from itertools import count
from time import monotonic_ns
from typing import TYPE_CHECKING

from ragnar_analysis_framework.core.il_adapter.strict_llil import UnsupportedILError
from ragnar_analysis_framework.core.sim.solver import (
    SolverQueryBudgetExceeded, SolverQueryControl, SolverResult, SolverStatus,
)
from ragnar_analysis_framework.symbex.run_types import (
    DiagnosticCode, RunBudgets, RunDiagnostic, RunProgress,
)

if TYPE_CHECKING:
    from ragnar_analysis_framework.core.state import State
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
    from ragnar_analysis_framework.symbex.sim_manager import SimState


class _SolverPathStop(Exception):
    def __init__(self, status: SolverStatus, reason: str):
        super().__init__(reason)
        self.status = status


class StrictRun:
    """Counts terminal paths without retaining their register files, memory or solvers."""

    def __init__(self, budgets: RunBudgets):
        if min(budgets.max_steps, budgets.max_forks, budgets.max_depth, budgets.max_loop_iters,
               budgets.max_call_depth, budgets.max_solver_queries) < 0:
            raise ValueError('execution budgets cannot be negative')
        if not 0 < budgets.solver_timeout_ms < 2**32 - 1:
            raise ValueError('strict runs require a finite positive solver timeout in milliseconds')
        self.budgets = budgets
        self.solver_control = SolverQueryControl(max_queries=budgets.max_solver_queries,
                                                timeout_ms=budgets.solver_timeout_ms)
        self.counts: Counter[str] = Counter()
        self.diagnostics: list[RunDiagnostic] = []
        self.path_ids = count(1)  # The single entry state is path zero.
        self._started = monotonic_ns()

    def note(self, path: SimState, code: DiagnosticCode, message: str) -> None:
        source = path.function
        address = None
        try:
            owner = getattr(source, 'source_function', None)
            start = getattr(source if owner is None else owner, 'start', None)
            if path.index >= 0:
                address = getattr(source[path.index], 'address', None)
        except Exception:
            # A failed Binary Ninja lookup may itself have caused this diagnostic.
            # Do not mask the original failure while collecting optional metadata.
            start = getattr(path.function, 'start', None)
        event = RunDiagnostic(code, message, path.path_id, start, path.index, address)
        self.diagnostics.append(event)
        path.diagnostics += (event,)

    def cutoff(self, path: SimState, reason: str) -> None:
        self.counts['cutoff'] += 1
        self.note(path, DiagnosticCode.BUDGET_CUTOFF, reason)

    def discard(self, path: SimState, exc: Exception) -> None:
        if isinstance(exc, SolverQueryBudgetExceeded):
            self.cutoff(path, str(exc))
        elif isinstance(exc, _SolverPathStop):
            if exc.status == SolverStatus.UNSAT:
                self.counts['unsat'] += 1
            else:
                self.counts['unknown'] += 1
                self.note(path, DiagnosticCode.SOLVER_UNKNOWN, str(exc))
        elif isinstance(exc, UnsupportedILError):
            self.counts['unsupported'] += 1
            self.note(path, DiagnosticCode(exc.code), str(exc))
        else:
            self.counts['errored'] += 1
            self.note(path, DiagnosticCode.EXECUTION_ERROR, repr(exc))

    def admit(self, path: SimState) -> bool:
        solver = path.solver
        stamp = (solver, solver.revision)
        if path.sat_stamp == stamp:
            return True
        try:
            result = solver.check(control=self.solver_control)
            if result.status != SolverStatus.SAT:
                raise _SolverPathStop(result.status, result.reason_unknown or result.status.value)
        except Exception as exc:
            self.discard(path, exc)
            return False
        path.sat_stamp = stamp
        return True

    def solve_model(self, state: State[SymbolicValue]) -> SolverResult:
        """Extract a joint model; a denied query raises rather than returning UNSAT."""
        return state.solver.check(control=self.solver_control, with_model=True)

    def resolve_address(self, state: State[SymbolicValue], value: SymbolicValue) -> int:
        from ragnar_analysis_framework.symbex.domain.symbolic import _z3

        result = self.solve_model(state)
        if result.status != SolverStatus.SAT:
            raise _SolverPathStop(result.status, result.reason_unknown or result.status.value)
        z3 = _z3()
        chosen = z3.simplify(result.model.eval(value.expr, model_completion=False))
        if not z3.is_bv_value(chosen):
            raise UnsupportedILError('underconstrained_pointer', 'address depends on an unbound input')
        # Commit the specialization before another access in the same instruction.
        state.solver.add(value.expr == chosen)
        return chosen.as_long()

    def snapshot(self, *, active: int, steps: int, forks: int) -> RunProgress:
        return RunProgress(
            active=active, steps=steps, forks=forks, solver_queries=self.solver_control.queries,
            elapsed_ms=(monotonic_ns() - self._started) // 1_000_000, **self.counts,
        )
