"""Serializable evidence from a function-level symbolic run; no engine or solver dependency."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from ragnar_analysis_framework.core.il_adapter.base import ILLevel


class RunStatus(str, Enum):
    FOUND = 'FOUND'
    EXHAUSTED = 'EXHAUSTED'
    INCOMPLETE = 'INCOMPLETE'
    CANCELLED = 'CANCELLED'
    ERROR = 'ERROR'


class StopReason(str, Enum):
    WORKLIST_EMPTY = 'WORKLIST_EMPTY'
    WITNESS_LIMIT = 'WITNESS_LIMIT'
    BUDGET_LIMIT = 'BUDGET_LIMIT'
    REPLAY_FINISHED = 'REPLAY_FINISHED'
    CANCELLED = 'CANCELLED'
    ERROR = 'ERROR'


class Certainty(str, Enum):
    CONFIRMED = 'CONFIRMED'
    APPROXIMATE = 'APPROXIMATE'


class ReplayOutcome(str, Enum):
    MATCHED = 'MATCHED'
    MISMATCH = 'MISMATCH'
    INCONCLUSIVE = 'INCONCLUSIVE'
    NOT_RUN = 'NOT_RUN'


class DiagnosticCode(str, Enum):
    UNSUPPORTED_IL = 'unsupported_il'
    SOLVER_UNKNOWN = 'solver_unknown'
    BUDGET_CUTOFF = 'budget_cutoff'
    ADDRESS_SPECIALIZED = 'address_specialized'
    UNDERCONSTRAINED_POINTER = 'underconstrained_pointer'
    UNRESOLVED_CALL = 'unresolved_call'
    # Deprecated.  Older reports contain it, but no current run produces it.
    CALL_STACK_APPROXIMATION = 'call_stack_approximation'
    REPLAY_MISMATCH = 'replay_mismatch'
    UNDECLARED_SYMBOLIC_READ = 'undeclared_symbolic_read'
    SUMMARY_APPROXIMATION = 'summary_approximation'
    EXECUTION_ERROR = 'execution_error'
    INVALID_REQUEST = 'invalid_request'


@dataclass(frozen=True)
class RunDiagnostic:
    """A trust limitation at its originating location, not the callee's entry."""

    code: DiagnosticCode
    message: str
    path_id: int | None = None
    function_address: int | None = None
    il_index: int | None = None
    machine_address: int | None = None


@dataclass(frozen=True)
class ConcreteArg:
    slot: int
    value: int


@dataclass(frozen=True)
class SymbolicScalar:
    slot: int
    name: str
    bits: int


@dataclass(frozen=True)
class SymbolicBuffer:
    slot: int
    name: str
    length: int
    address: int


@dataclass(frozen=True)
class RunBudgets:
    max_steps: int
    max_forks: int
    max_loop_iters: int
    max_depth: int
    max_call_depth: int
    max_solver_queries: int
    solver_timeout_ms: int


@dataclass(frozen=True, kw_only=True)
class SymbexRunRequest:
    """Normalized request: slots are zero-based, addresses are virtual, lengths are bytes."""

    binary_sha256: str
    image_base: int
    bn_build: str
    architecture: str
    abi: str
    il: ILLevel
    function_address: int
    arguments: tuple[ConcreteArg | SymbolicScalar | SymbolicBuffer, ...]
    find: tuple[int, ...]
    avoid: tuple[int, ...]
    budgets: RunBudgets

    def __post_init__(self) -> None:
        object.__setattr__(self, 'arguments', tuple(sorted(self.arguments, key=lambda a: a.slot)))
        object.__setattr__(self, 'find', tuple(sorted(set(self.find))))
        object.__setattr__(self, 'avoid', tuple(sorted(set(self.avoid))))

    def to_dict(self) -> dict:
        data = asdict(self)
        kinds = {ConcreteArg: 'concrete', SymbolicScalar: 'scalar', SymbolicBuffer: 'buffer'}
        data['arguments'] = [dict(kind=kinds[type(arg)], **row)
                             for arg, row in zip(self.arguments, data['arguments'])]
        data['find'] = list(self.find)
        data['avoid'] = list(self.avoid)
        return data


@dataclass(frozen=True)
class SolvedInput:
    name: str
    value: int | bytes


@dataclass(frozen=True)
class SymbexFinding:
    path_id: int
    target_address: int
    model: tuple[SolvedInput, ...]
    replay: ReplayOutcome
    diagnostics: tuple[RunDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'model', tuple(self.model))
        object.__setattr__(self, 'diagnostics', tuple(self.diagnostics))
        if len({v.name for v in self.model}) != len(self.model):
            raise ValueError('model input names must be unique')

    @property
    def certainty(self) -> Certainty:
        if self.replay == ReplayOutcome.MATCHED and not self.diagnostics:
            return Certainty.CONFIRMED
        return Certainty.APPROXIMATE

    def to_dict(self) -> dict:
        return {
            'path_id': self.path_id, 'target_address': self.target_address,
            'model': _model_dict(self.model),
            'replay': self.replay, 'certainty': self.certainty,
            'diagnostics': [asdict(d) for d in self.diagnostics],
        }


def _model_dict(inputs: tuple[SolvedInput, ...]) -> dict[str, int | str]:
    return {item.name: item.value.hex() if isinstance(item.value, bytes) else item.value
            for item in inputs}


@dataclass(frozen=True, kw_only=True)
class RunProgress:
    steps: int = 0
    forks: int = 0
    solver_queries: int = 0
    elapsed_ms: int = 0
    active: int = 0
    deadended: int = 0
    found: int = 0
    avoided: int = 0
    unsat: int = 0
    unknown: int = 0
    unsupported: int = 0
    cutoff: int = 0
    errored: int = 0
    cancelled: int = 0


@dataclass(frozen=True)
class SymbexRunResult:
    request: SymbexRunRequest
    stop_reason: StopReason
    progress: RunProgress
    findings: tuple[SymbexFinding, ...] = ()
    diagnostics: tuple[RunDiagnostic, ...] = ()
    replay_outcome: ReplayOutcome | None = None
    replay_inputs: tuple[SolvedInput, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'findings', tuple(self.findings))
        object.__setattr__(self, 'diagnostics', tuple(self.diagnostics))
        object.__setattr__(self, 'replay_inputs', tuple(self.replay_inputs))

    @property
    def search_complete(self) -> bool:
        p = self.progress
        return (self.stop_reason == StopReason.WORKLIST_EMPTY
                and not any((p.active, p.unknown, p.unsupported, p.cutoff, p.errored, p.cancelled))
                and not self.diagnostics and p.found == len(self.findings)
                and all(f.certainty == Certainty.CONFIRMED for f in self.findings))

    @property
    def status(self) -> RunStatus:
        if self.stop_reason == StopReason.ERROR:
            return RunStatus.ERROR
        if self.stop_reason == StopReason.CANCELLED:
            return RunStatus.CANCELLED
        if self.findings:
            return RunStatus.FOUND
        return RunStatus.EXHAUSTED if self.search_complete else RunStatus.INCOMPLETE

    def to_dict(self) -> dict:
        """JSON-ready v1 record. Buffers are hex in increasing address order."""
        return {
            'schema_version': 1, 'request': self.request.to_dict(),
            'status': self.status, 'stop_reason': self.stop_reason,
            'search_complete': self.search_complete, 'progress': asdict(self.progress),
            'findings': [finding.to_dict() for finding in self.findings],
            'diagnostics': [asdict(d) for d in self.diagnostics],
            **({'replay_outcome': self.replay_outcome, 'replay_inputs': _model_dict(self.replay_inputs)}
               if self.replay_outcome is not None else {}),
        }
