"""Replay caller-supplied values through one bounded concrete LLIL path."""
from __future__ import annotations

from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Callable, Literal

from ragnar_analysis_framework.core.engine import Engine, StepResult
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.il_adapter.strict_llil import StrictLLILAdapter, UnsupportedILError
from ragnar_analysis_framework.symbex.run_types import (
    DiagnosticCode,
    ReplayOutcome,
    RunDiagnostic,
    RunProgress,
    SolvedInput,
    StopReason,
    SymbexFinding,
    SymbexRunRequest,
    SymbexRunResult,
)

if TYPE_CHECKING:
    from ragnar_analysis_framework.core.procedures import ProcedureRegistry
    from ragnar_analysis_framework.core.state import State


_PROGRESS_BATCH = 64
_Disposition = Literal['found', 'avoided', 'deadended', 'unsupported', 'cutoff', 'errored', 'cancelled']


class _ReplayStop(Exception):
    """Unwind the concrete Engine before it executes or advances past a stop."""

    def __init__(self, disposition: _Disposition, message: str = '') -> None:
        super().__init__(message)
        self.disposition = disposition


class _ReplayAdapter(StrictLLILAdapter[int]):
    def __init__(
        self,
        request: SymbexRunRequest,
        registry: ProcedureRegistry | None,
        on_progress: Callable[[RunProgress], None] | None,
        is_cancelled: Callable[[], bool] | None,
    ) -> None:
        # No symbolic forks or address resolver. The strict adapter also refuses summaries.
        super().__init__(registry=registry)
        self.budgets = request.budgets
        self.find = frozenset(request.find)
        self.avoid = frozenset(request.avoid)
        self.on_progress = on_progress
        self.is_cancelled = is_cancelled
        self.entry_il: Any = None
        self.steps = 0
        self.diagnostics: list[RunDiagnostic] = []
        self._visits: dict[tuple[int, int], int] = {}
        self._started = monotonic_ns()
        self._entry_address = request.function_address
        self._function: Any = None
        self._index_at_stop: int | None = None
        self.address: int | None = None

    def poll_cancellation(self) -> None:
        if self.is_cancelled is not None and self.is_cancelled():
            raise _ReplayStop('cancelled')

    def snapshot(self, **counts: int) -> RunProgress:
        return RunProgress(
            steps=self.steps, elapsed_ms=(monotonic_ns() - self._started) // 1_000_000, **counts,
        )

    def note(self, code: DiagnosticCode, message: str) -> None:
        try:
            owner = getattr(self._function, 'source_function', None)
            start = getattr(self._function if owner is None else owner, 'start', None)
        except Exception:
            # Diagnostic collection must not hide a failed backend lookup.
            start = None
        if start is None and (self._function is None or self._function is self.entry_il):
            start = self._entry_address
        self.diagnostics.append(RunDiagnostic(
            code, message, path_id=0, function_address=start, il_index=self._index_at_stop,
            machine_address=self.address,
        ))

    def step(self, state: State[int], il_function: Any, index: int) -> StepResult:
        if self.on_progress is not None and self.steps and self.steps % _PROGRESS_BATCH == 0:
            self.on_progress(self.snapshot(active=1))
        self.poll_cancellation()

        self._function = il_function
        self._index_at_stop = index
        self.address = None
        try:
            instruction = il_function[index] if index >= 0 else None
        except (IndexError, KeyError):
            instruction = None
        address = getattr(instruction, 'address', None)
        if type(address) is int and address >= 0:
            self.address = address
            if address in self.avoid:
                raise _ReplayStop('avoided', f'Supplied input reached avoid address {address:#x}')
            if address in self.find:
                raise _ReplayStop('found')

        # A goal at the cursor reached by the last allowed step needs no further execution.
        if self.steps >= self.budgets.max_steps:
            raise _ReplayStop('cutoff', 'total step limit')
        loop_key = (state.var_scope, index)
        visits = self._visits.get(loop_key, 0) + 1
        if visits > self.budgets.max_loop_iters:
            raise _ReplayStop('cutoff', 'loop visit limit')
        self._visits[loop_key] = visits

        self.steps += 1
        if self.address is None:
            raise UnsupportedILError('unsupported_il', f'No machine address at LLIL index {index}')
        try:
            result = super().step(state, il_function, index)
        finally:
            for code, message in self.notices:
                self.note(DiagnosticCode(code), message)
        if result.call_target is not None and state.call_depth >= self.budgets.max_call_depth:
            raise _ReplayStop('cutoff', 'call depth limit')
        return result


def replay_concrete(
    state: State[int],
    function: Any,
    request: SymbexRunRequest,
    model: tuple[SolvedInput, ...],
    *,
    on_progress: Callable[[RunProgress], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    registry: ProcedureRegistry | None = None,
) -> SymbexRunResult:
    """Run the selected function with its already validated and initialized input.

    Only the observed concrete LLIL prefix is reported. Neither a mismatch
    nor a confirmed modeled witness makes any claim about other inputs.
    """
    adapter = _ReplayAdapter(request, registry, on_progress, is_cancelled)
    disposition: _Disposition = 'deadended'
    stop_reason = StopReason.REPLAY_FINISHED
    outcome = ReplayOutcome.INCONCLUSIVE
    try:
        adapter.poll_cancellation()
        if request.il is not ILLevel.LLIL:
            raise UnsupportedILError('unsupported_il', 'Concrete replay requires LLIL')
        llil = getattr(function, 'low_level_il', None)
        if llil is None:
            raise UnsupportedILError('unsupported_il', 'Selected function has no LLIL')
        adapter.entry_il = llil
        # The wrapper enforces the budget and still inspects the cursor reached at its boundary.
        stats = Engine(state, adapter).run_function(llil, max_steps=request.budgets.max_steps + 1)
        if stats.halted_at_step_budget:
            raise _ReplayStop('cutoff', 'total step limit')
        if stats.halted_at_exit:
            raise RuntimeError('Unexpected simulated process exit in strict concrete replay')
    except _ReplayStop as exc:
        disposition = exc.disposition
        if disposition == 'cancelled':
            stop_reason = StopReason.CANCELLED
            if adapter.steps == 0:
                outcome = ReplayOutcome.NOT_RUN
        elif disposition == 'cutoff':
            stop_reason = StopReason.BUDGET_LIMIT
            adapter.note(DiagnosticCode.BUDGET_CUTOFF, str(exc))
    except UnsupportedILError as exc:
        disposition = 'unsupported'
        adapter.note(DiagnosticCode(exc.code), str(exc))
    except Exception as exc:
        disposition = 'errored'
        stop_reason = StopReason.ERROR
        adapter.note(DiagnosticCode.EXECUTION_ERROR, repr(exc))

    findings: tuple[SymbexFinding, ...] = ()
    if disposition == 'found':
        outcome = ReplayOutcome.MATCHED
        assert adapter.address is not None
        findings = (SymbexFinding(0, adapter.address, model, outcome, tuple(adapter.diagnostics)),)
    elif disposition in ('avoided', 'deadended') and not adapter.diagnostics:
        # Only a clean prefix can disprove this assignment. A path depending on
        # an undeclared read can miss under the emulator's default concrete value.
        outcome = ReplayOutcome.MISMATCH
        message = ('Supplied input returned before any goal' if disposition == 'deadended'
                   else f'Supplied input reached avoid address {adapter.address:#x}')
        adapter.note(DiagnosticCode.REPLAY_MISMATCH, message)

    progress = adapter.snapshot(**{disposition: 1})
    if on_progress is not None:
        on_progress(progress)
    return SymbexRunResult(
        request, stop_reason, progress, findings=findings, diagnostics=tuple(adapter.diagnostics),
        replay_outcome=outcome, replay_inputs=model,
    )
