"""Public, headless function replay. General projects accept explicit input values only."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from ._replay_state import InvalidReplayRequest, prepare_replay
from .replay import replay_concrete
from .run_types import (
    ConcreteArg, DiagnosticCode, ReplayOutcome, RunDiagnostic, RunProgress, SolvedInput,
    StopReason, SymbexRunRequest, SymbexRunResult,
)

if TYPE_CHECKING:
    from .project import Project


def run_symbex(
    project: Project,
    request: SymbexRunRequest,
    *,
    inputs: tuple[SolvedInput, ...] = (),
    on_progress: Callable[[RunProgress], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> SymbexRunResult:
    """Replay one assignment in fresh concrete state; never searches for missing inputs.

    A clean miss describes this assignment, not reachability over the input domain.
    The caller owns the Project and BinaryView; neither is closed or navigated.
    """
    if is_cancelled is not None and is_cancelled():
        result = SymbexRunResult(request, StopReason.CANCELLED, RunProgress(cancelled=1),
                                 replay_outcome=ReplayOutcome.NOT_RUN)
    else:
        try:
            supplied = tuple(inputs)
            state, function = prepare_replay(project, request, supplied)
        except InvalidReplayRequest as exc:
            diag = RunDiagnostic(DiagnosticCode.INVALID_REQUEST, str(exc),
                                 function_address=request.function_address)
            result = SymbexRunResult(request, StopReason.ERROR, RunProgress(), diagnostics=(diag,),
                                     replay_outcome=ReplayOutcome.NOT_RUN)
        except Exception as exc:
            diag = RunDiagnostic(DiagnosticCode.EXECUTION_ERROR, repr(exc),
                                 function_address=request.function_address)
            result = SymbexRunResult(request, StopReason.ERROR, RunProgress(errored=1),
                                     diagnostics=(diag,), replay_outcome=ReplayOutcome.NOT_RUN)
        else:
            # Bind by name, then record in ABI slot order regardless of caller ordering.
            by_name = {item.name: item for item in supplied}
            model = tuple(
                by_name[arg.name] for arg in request.arguments if not isinstance(arg, ConcreteArg)
            )
            return replay_concrete(
                state, function, request, model, registry=project._registry,
                on_progress=on_progress, is_cancelled=is_cancelled,
            )
    if on_progress is not None:
        on_progress(result.progress)
    return result
