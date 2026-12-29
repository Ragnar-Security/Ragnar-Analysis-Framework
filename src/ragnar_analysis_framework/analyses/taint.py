"""Taint reachability analysis — source/sink config over the Engine.

This module composes the core building blocks
into an *analysis* (as opposed to plain
emulation): seed taint labels into source registers, run the engine
under `TaintDomain`, watch every CALL instruction for a sink hit, and
return a `TaintReport` enumerating every (sink, tainted-arg) pair the
run observed.

How it wires together
---------------------

1. We build a `State[TaintedValue]` over `TaintDomain` (instead of the
   `ConcreteDomain` that `analyses.emulator` uses). Concrete arithmetic
   still works exactly as before — `TaintDomain` delegates value
   semantics to a `ConcreteDomain` instance under the hood — but every
   op also unions the operand label sets onto its result.
2. Each `TaintSource` says "register `X` carries label `L` at entry".
   We seed `state.regs[X] = tainted(0, L)`. The literal value is
   irrelevant for reachability — only the labels propagate; we pick
   `0` as a stable sentinel.
3. For sink detection we sit a thin wrapper, `TaintInterceptingAdapter`,
   in front of the normal LLIL / MLIL / HLIL adapter. The wrapper only
   overrides the call path: it resolves the callee name (honouring the
   leading-underscore Mach-O quirk via `core.procedures.callee_name`),
   checks it against the configured `TaintSinks`, records a `TaintHit`
   if any of the arg-carrying registers currently hold a non-empty
   label set, and *then* delegates to the inner adapter's `step` so the
   engine's normal call dispatch (procedure summary or recursion) still
   runs. Everything else — value evaluation, register width
   propagation, branches, returns — is reused verbatim from the
   underlying adapter.
4. We drive `Engine.run_function` and return the accumulated hits plus
   the engine's `RunStats` info.

What gets reported
------------------

Only sink call sites where *at least one* configured arg register
carries a non-empty label set are reported. A sink call with all clean
args is silently ignored — that matches the intuition of a taint
reachability report (we want *why* taint reached the sink, not "the
sink was called").

When a sink does fire, the `TaintHit` lists every arg register and its
*current* label set (some entries may be empty — useful for showing
which positional arg triggered the hit at a glance).

Out of scope
------------

* Cross-function source tracking via procedure summaries that *return*
  taint. The procedure-summary registry (`core/procedures.py`) writes
  its result through `state.domain.const(...)` (label set empty), so
  any taint carried in via a summarised library call is stripped at
  the return value. That's deliberate — the libc summaries are about
  modelling *side effects*, not about propagating taint. A future
  enhancement could let summaries return `TaintedValue` directly.
* sprintf/snprintf variadic-data taint. The `sprintf` / `snprintf`
  summaries in `core/procedures.py` only copy a literal (no-conversion)
  format string; they do not expand `%`-conversions, so a tainted
  *variadic value* reaching the output buffer via format expansion is
  not tracked. Detecting that needs format-string parsing, which is not
  implemented.

Memory and copy-summary flows
-----------------------------

Direct memory taint propagation AND taint through the libc
copy summaries are handled. `analyze_function` runs over a `TaintedMemory`
(`core/memory/tainted.py`) instead of the default `FlatByteMemory`, so a
tainted value stored to a stack slot / buffer and reloaded keeps its
labels (`[rbp-8] = tainted; eax = [rbp-8]`). The byte-granular shadow
means a partial load straddling a tainted byte picks up that byte's
labels. On top of that, the `strcpy` / `strncpy` / `strcat` / `memcpy`
summaries now copy through the domain value path (`state.load` /
`state.store`), so taint flows src->dst across a summarised copy:
`strcpy(buf, tainted); x = *buf; system(x)` is detected. Reachability
through register dataflow, direct store/load memory flows, AND
copy-summary flows are covered.

Import-time policy: this module lives in `analyses/`, which is allowed
to import `core/` but must stay importable without `binaryninja`. All
BN types are behind `TYPE_CHECKING`; logging goes through a lazy
`_log_warn` / `_log_debug` shim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

from ragnar_analysis_framework.core.arch import (
    CallABI,
    prepare_call,
    pushes_return_address,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.domain.taint import (
    TaintDomain,
    TaintedValue,
    tainted,
)
from ragnar_analysis_framework.core.engine import Engine, RunStats, StepResult, TraceEntry
from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
from ragnar_analysis_framework.core.il_adapter._visitor_base import _get_function_at
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
from ragnar_analysis_framework.core.memory.tainted import TaintedMemory
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    callee_name,
)
from ragnar_analysis_framework.core.report import (
    InstructionDiagnostic,
    caller_function_address,
    machine_address,
)
from ragnar_analysis_framework.core.state import State

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]


# ----------------------------------------------------------------------
# Logging shims — match the lazy pattern used across the package.
# ----------------------------------------------------------------------
def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr."""
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _log_debug(msg: str) -> None:
    """Route debug logs through BN's logger if available, else drop."""
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        # Debug logs are noise outside BN; quietly drop them.
        return


# ----------------------------------------------------------------------
# Public dataclasses — sources, sinks, hits, and the report.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class TaintSource:
    """Where taint enters the analysis.

    Attributes:
        register: A register / variable name whose initial value should
            be tagged with `label` when the analysis starts, such as
            `"x0"` on aarch64. A stack-passed argument is `"stack:0"`,
            `"stack:1"`, and so on, which is how i386 passes all of them.
            At MLIL and HLIL it can also be the name of a variable.
        label: The symbolic label used to track this source through
            the run. Arbitrary string — analyses typically pick
            `"argv"`, `"user_input"`, etc.

    Future source kinds (memory at a given address, return value of a
    specific library function, etc.) can be added as additional
    dataclasses without breaking this one; the analysis entry point
    just iterates over a list of sources and seeds state accordingly.
    """

    register: str
    label: str


@dataclass(frozen=True)
class TaintSink:
    """A call site that should be reported if reached with tainted args.

    Attributes:
        symbol: Symbol name of the callee (e.g. `"system"`, `"exec"`,
            `"sprintf"`). Matched against BN's `function.name` /
            `symbol.short_name` via `core.procedures.callee_name`,
            which also strips a single leading underscore (Mach-O /
            some PE platforms decorate C symbols this way — `_system`
            for `system`).
        arg_registers: Which registers carry the args we care about.
            Empty (the default) checks every argument that the callee's
            calling convention passes (see `argument_names`), including
            `"stack:N"` for the ones on the stack. Pass an explicit tuple to narrow the
            check — e.g. `("rdi",)` to only flag `system(tainted)` and
            ignore the otherwise-unused following registers.
    """

    symbol: str
    arg_registers: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaintHit:
    """Evidence that taint reached a sink.

    Attributes:
        sink: The `TaintSink` config object that matched.
        callee_name: The resolved callee name as reported by BN
            (after the underscore-stripping handled by
            `core.procedures.callee_name`).
        callee_start: The callee's start address — handy for grouping
            multiple hits on the same callee in UI / reports.
        tainted_args: `(register_name, labels)` pairs for every arg
            register the analysis checked. Registers with empty
            label sets are *included* so callers can see which
            positional slot was the dirty one without having to
            reconstruct the arg list themselves.
        at_instruction_index: The IL instruction index of the call
            site inside the function that was being run when the hit
            was recorded.
        caller_function_address: Native start of the function containing
            the call instruction, if available.
        machine_address: Native address of the call instruction, if available.
    """

    sink: TaintSink
    callee_name: str
    callee_start: int
    tainted_args: tuple[tuple[str, frozenset[str]], ...]
    at_instruction_index: int
    caller_function_address: Optional[int] = None
    machine_address: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sink": {"symbol": self.sink.symbol, "arg_registers": list(self.sink.arg_registers)},
            "callee_name": self.callee_name,
            "callee_start": self.callee_start,
            "tainted_args": [[register, sorted(labels)] for register, labels in self.tainted_args],
            "instruction_index": self.at_instruction_index,
            "caller_function_address": self.caller_function_address,
            "machine_address": self.machine_address,
        }


@dataclass
class TaintReport:
    """Result of `analyze_function` — every sink hit seen during the run.

    Attributes:
        hits: List of `TaintHit` entries, in the order they were
            recorded (i.e. CFG-walk order, not sorted).
        steps_executed: Number of adapter `step()` calls the engine
            made — surfaced for diagnostics (long runs, runaway loops).
        halted_at_step_budget: `True` if the engine bailed because the
            `max_steps` budget was exhausted, `False` if it returned
            cleanly. Mirrors `core.engine.RunStats.halted_at_step_budget`.
        halted_at_exit: `True` if an exit summary or syscall stopped execution.
        cancelled: `True` if a cancellation request stopped execution.
        diagnostics: The reason and pending cursor on cancellation or cutoff.
        trace: The opt-in executed-instruction trace.
        trace_truncated: The trace reached its cap before the run stopped.
        skipped_calls: Calls and jumps whose target did not run and has no
            summary, with a count for each.
        unchecked_sinks: Sinks that were called without anything to check,
            because their arguments are not known here, with a count for each.
            They are not clean.
        suspect_lifts: Instructions that ran and that BN is known to lift
            wrongly, with a count for each.
    """

    hits: list[TaintHit] = field(default_factory=list)
    steps_executed: int = 0
    halted_at_step_budget: bool = False
    halted_at_exit: bool = False
    cancelled: bool = False
    diagnostics: tuple[InstructionDiagnostic, ...] = ()
    trace: list[TraceEntry] = field(default_factory=list)
    trace_truncated: bool = False
    skipped_calls: dict[str, int] = field(default_factory=dict)
    unchecked_sinks: dict[str, int] = field(default_factory=dict)
    suspect_lifts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the v1 report with detached JSON-ready evidence."""
        return {
            "type": "taint",
            "schema_version": 1,
            "steps_executed": self.steps_executed,
            "halted_at_step_budget": self.halted_at_step_budget,
            "halted_at_exit": self.halted_at_exit,
            "cancelled": self.cancelled,
            "trace_truncated": self.trace_truncated,
            "trace": [entry.to_dict() for entry in self.trace],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
            "skipped_calls": dict(self.skipped_calls),
            "unchecked_sinks": dict(self.unchecked_sinks),
            "suspect_lifts": dict(self.suspect_lifts),
            "hits": [hit.to_dict() for hit in self.hits],
        }


# ----------------------------------------------------------------------
# Where arguments are passed.
# ----------------------------------------------------------------------
# Name of a stack-passed argument: "stack:0" is the first one.  It can be used
# wherever a source or a sink takes a register name.
STACK_ARGUMENT_PREFIX = "stack:"


def parse_source(text: str) -> TaintSource:
    """Read ``REGISTER:LABEL`` or ``stack:N:LABEL``, as users type it."""
    name, _, label = (part.strip() for part in text.partition(":"))
    if name == "stack":
        number, _, label = (part.strip() for part in label.partition(":"))
        name = STACK_ARGUMENT_PREFIX + number
        if not (number.isascii() and number.isdigit()):
            label = ""
    if not name or not label:
        raise ValueError(f"source {text.strip()!r} is not REGISTER:LABEL or stack:N:LABEL")
    return TaintSource(name, label)


# Stack arguments to consider when the number of parameters is not known.
_ASSUMED_STACK_ARGS = 4


def argument_names(
    bv: Any, function: Any = None, count: Optional[int] = None
) -> tuple[str, ...]:
    """Name the places where ``function`` receives its integer arguments.

    These are the argument registers of its calling convention, followed by
    ``"stack:N"`` names.  i386 passes every argument on the stack.  ``count`` is
    the number of parameters.  Without it, the result has every argument
    register, or a few stack slots if there are no argument registers.
    A compiler can pass the arguments of an internal function elsewhere.  If BN
    found that, the result has the places that BN found.  Stack slots before
    the first one of the convention have negative numbers.
    Returns an empty tuple for an architecture without a known convention.
    """
    abi = resolve_call_abi(SimpleNamespace(bv=bv), function)  # type: ignore[arg-type]
    registers = abi.arg_regs
    if not registers and (abi.ret_reg is None or abi.sp_reg is None):
        return ()
    found = _recovered_argument_names(bv, function, abi)
    if (count is None or count <= len(found)) and any(
        name.startswith(f"{STACK_ARGUMENT_PREFIX}-")
        or not (name.startswith(STACK_ARGUMENT_PREFIX) or name in registers)
        for name in found
    ):
        return found[:count]
    if count is None:
        count = len(registers) or _ASSUMED_STACK_ARGS
    on_stack = max(0, count - len(registers))
    return registers + tuple(f"{STACK_ARGUMENT_PREFIX}{i}" for i in range(on_stack))


def _recovered_argument_names(bv: Any, function: Any, abi: CallABI) -> tuple[str, ...]:
    """Name the places where BN found the parameters of ``function``."""
    state: Any = SimpleNamespace(bv=bv)
    first = abi.stack_arg_addr(0, abi.ptr_size if pushes_return_address(state) else 0)
    names = []
    try:
        for variable in function.parameter_vars:
            if variable.source_type.name == "RegisterVariableSourceType":
                names.append(str(bv.arch.get_reg_name(variable.storage)))
            elif variable.source_type.name == "StackVariableSourceType":
                index = (variable.storage - first) // abi.ptr_size
                names.append(f"{STACK_ARGUMENT_PREFIX}{index}")
    except (AttributeError, KeyError, TypeError):
        return ()
    return tuple(names)


def _parameter_count(function: Any) -> Optional[int]:
    """Number of parameters that BN knows for ``function``, or ``None``."""
    try:
        return len(function.parameter_vars)
    except (AttributeError, TypeError):
        return None


def _stack_argument_address(
    state: State[TaintedValue], function: Any, name: str, skipped: int = 0
) -> Optional[int]:
    """Address of the argument ``"stack:N"``.

    ``skipped`` is the size of what lies between the stack pointer and the
    place where it was at the call site, such as a return address.
    """
    abi = resolve_call_abi(state, function)
    if abi.sp_reg is None:
        return None
    sp = state.domain.try_concretize(state.get_reg(abi.sp_reg))
    if sp is None:
        return None
    return abi.stack_arg_addr(int(name[len(STACK_ARGUMENT_PREFIX):]), sp + skipped)


def _return_address_size(state: State[TaintedValue]) -> int:
    return resolve_call_abi(state).ptr_size if pushes_return_address(state) else 0


def _seed_source(
    state: State[TaintedValue], function: Any, source: TaintSource, il_level: ILLevel
) -> None:
    value = tainted(0, source.label)
    name = source.register
    if not name.startswith(STACK_ARGUMENT_PREFIX):
        # `set_reg` also taints the parts of the register, such as `eax` in `rax`.
        state.set_reg(name, value)
        if il_level is not ILLevel.LLIL:
            state.set_scoped_reg(name, value)
        return
    address = _stack_argument_address(state, function, name, _return_address_size(state))
    if address is None:
        raise ValueError(f"cannot taint {name!r}: the stack pointer is not known")
    state.store(address, value, resolve_call_abi(state).ptr_size)


# ----------------------------------------------------------------------
# The interception adapter.
# ----------------------------------------------------------------------
class TaintInterceptingAdapter:
    """ILAdapter wrapper that watches CALL sites for sink hits.

    Holds an inner adapter (LLIL or MLIL) plus the sink list. On each
    `step()` it forwards to the inner adapter and, when the inner
    adapter signals a callee resolution (either by returning a
    `call_target` or by handling the call via a procedure summary —
    i.e. fall-through after a CALL instruction), inspects the
    *current* state of the configured arg registers to decide whether
    a hit should be recorded.

    We pre-peek the IL instruction at `(function, index)` to identify
    CALL instructions before letting the inner adapter mutate state.
    The arg registers we read are sampled *before* delegating, so the
    labels reflect "what was being passed to the callee", not "what
    the callee's return value or summary wrote back". For summarised
    calls (`apply_summary_if_any` overwrites the return reg with a
    clean value) this distinction matters.

    The wrapper is otherwise transparent: every non-CALL instruction
    is handled by the inner adapter unchanged. We do *not* implement
    the `_VisitorAdapter` interface — we only need the `step()` method
    the Engine calls.
    """

    def __init__(
        self,
        inner: Any,  # LLILAdapter[TaintedValue] or MLILAdapter[TaintedValue]
        sinks: list[TaintSink],
        report: TaintReport,
        il_level: ILLevel = ILLevel.LLIL,
    ) -> None:
        self._inner = inner
        self._sinks = sinks
        self._report = report
        # IL level drives default-arg sampling. At HLIL, call arguments
        # are the HLIL_CALL's `.params` expression nodes (not ABI register
        # names), so with the default empty `arg_registers` we sample taint
        # from those param expressions instead of the ABI registers.
        self._il_level = il_level
        # Pre-index sinks by symbol for O(1) name lookups. Multiple
        # sinks can share a symbol (different arg-reg configs); we keep
        # them in a list per name so all matching configs get checked.
        self._sinks_by_name: dict[str, list[TaintSink]] = {}
        for s in sinks:
            self._sinks_by_name.setdefault(s.symbol, []).append(s)
        # LLIL reaches a callee in many ways: calls, tail calls, computed jumps
        # and changed return addresses.  Its adapter reports each of them.
        self._site: tuple[Any, int] = (None, 0)
        self._reports_calls = hasattr(inner, "on_call")
        if self._reports_calls:
            inner.on_call = self._on_call

    # ------------------------------------------------------------------
    # ILAdapter Protocol
    # ------------------------------------------------------------------
    def step(
        self,
        state: State[TaintedValue],
        function: Any,
        index: int,
    ) -> StepResult:
        """Forward to the inner adapter; intercept CALL instructions.

        The flow for a CALL is:

          1. Peek the instruction to confirm it's a CALL and to resolve
             the call target's address (via the inner adapter's
             `_eval`).
          2. Look up the BN `Function` at that address through `bv`.
          3. Pull its canonical name via `procedures.callee_name`
             (handles the leading-underscore quirk).
          4. If that name matches any registered sink, sample the
             configured arg registers from `state.regs` *now* (before
             handing control to the inner adapter, which may overwrite
             them via a procedure summary).
          5. Record a `TaintHit` iff at least one sampled register
             carries a non-empty label set.
          6. Let the inner adapter handle the call normally — it'll
             either apply a procedure summary, push a frame, or fall
             through depending on its registry config.

        Any failure along the way (instruction not a CALL, target
        unresolvable, etc.) skips straight to delegation.
        """
        if self._reports_calls:
            self._site = function, index
            return self._inner.step(state, function, index)
        instruction = self._peek(function, index)
        if instruction is not None and self._is_call(instruction):
            self._maybe_record_hit(state, function, instruction, index)
        return self._inner.step(state, function, index)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _on_call(self, state: State[TaintedValue], callee: Any) -> None:
        function, index = self._site
        self._check_sinks(state, function, self._peek(function, index), index, callee)

    @staticmethod
    def _peek(function: Any, index: int) -> Any:
        """Pull instruction at `(function, index)` without throwing.

        Mirrors the engine's defensive `step`-level guard: the call
        site can be at the end of the function or otherwise unreachable
        (e.g. when a fake test passes a short list); we don't want to
        explode here.
        """
        try:
            return function[index]
        except (IndexError, KeyError, TypeError):
            return None

    @staticmethod
    def _is_call(instruction: Any) -> bool:
        """True if `instruction.operation.name` looks like a call op.

        Covers LLIL, MLIL and HLIL spellings. `LLILAdapter` reports calls
        itself, so its instructions are not looked at.
        Tail-call hits *are* worth reporting: they reach the sink as much as a
        regular call does.

        Limitation: only addressable call targets (HLIL_CALL /
        HLIL_TAILCALL) are intercepted. `HLIL_INTRINSIC` and
        `HLIL_SYSCALL` are not yet recognised as sinks here — users
        registering sinks on intrinsic- or syscall-backed symbols will
        not receive hits. Track as a future enhancement.
        """
        op = getattr(instruction, "operation", None)
        op_name = getattr(op, "name", None)
        if not isinstance(op_name, str):
            return False
        return op_name in (
            "LLIL_CALL",
            "LLIL_CALL_STACK_ADJUST",
            "LLIL_TAILCALL",
            "MLIL_CALL",
            "MLIL_TAILCALL",
            "HLIL_CALL",
            "HLIL_TAILCALL",
        )

    def _maybe_record_hit(
        self,
        state: State[TaintedValue],
        function: Any,
        instruction: Any,
        index: int,
    ) -> None:
        """Resolve callee, check sinks, append a hit if appropriate."""
        # Reuse the inner adapter's value-recursion to evaluate the
        # call target. The result is a TaintedValue whose `.value` is
        # the callee address (or None if the eval failed).
        dest = getattr(instruction, "dest", None)
        if dest is None:
            return
        target_value = self._inner._eval(state, dest)
        if target_value is None:
            return
        callee = _get_function_at(state, target_value)
        if callee is not None:
            self._check_sinks(state, function, instruction, index, callee)

    def _check_sinks(
        self, state: State[TaintedValue], function: Any, instruction: Any, index: int, callee: Any
    ) -> None:
        """Append a hit for each sink that matches ``callee`` and gets taint."""
        name = callee_name(callee)
        if name is None:
            return

        matches = self._lookup_sinks(name)
        if not matches:
            return

        default_names = argument_names(state.bv, callee, _parameter_count(callee))

        # At HLIL with the default (empty) arg_registers, sample the call's
        # `.params` expressions — that is where HLIL arguments actually live
        # (e.g. `HLIL_VAR: x19`), keyed by var name. ABI register names like
        # x0/rdi are never populated under HLIL's name-keyed variable
        # storage, so the LLIL/MLIL default-reg sampling would miss every
        # HLIL call. Computed once per call site and reused across sinks.
        # MLIL arguments are expressions too, one for each argument.
        mlil_param_samples: Optional[list[tuple[str, frozenset[str]]]] = None
        if self._il_level is ILLevel.MLIL and getattr(instruction, "params", None):
            mlil_param_samples = self._sample_mlil_params(state, callee, instruction)
        hlil_param_samples: Optional[list[tuple[str, frozenset[str]]]] = None
        if self._il_level is ILLevel.HLIL:
            hlil_param_samples = self._sample_hlil_params(state, instruction)

        for sink in matches:
            if mlil_param_samples is not None:
                sampled = [
                    sample for sample in mlil_param_samples
                    if not sink.arg_registers or sample[0] in sink.arg_registers
                ]
            elif sink.arg_registers:
                sampled = self._sample_names(state, callee, sink.arg_registers)
            elif hlil_param_samples is not None:
                # HLIL default: use the call's param expressions.
                sampled = hlil_param_samples
            elif default_names:
                sampled = self._sample_names(state, callee, default_names)
            else:
                # Nothing to check: no explicit names, and the calling
                # convention is not known. Record that instead of letting the
                # call look clean.
                unchecked = self._report.unchecked_sinks
                unchecked[name] = unchecked.get(name, 0) + 1
                continue
            saw_taint = any(labels for _, labels in sampled)
            if not saw_taint:
                continue
            callee_start = self._function_start(callee)
            self._report.hits.append(
                TaintHit(
                    sink=sink,
                    callee_name=name,
                    callee_start=callee_start,
                    tainted_args=tuple(sampled),
                    at_instruction_index=index,
                    caller_function_address=caller_function_address(function),
                    machine_address=machine_address(instruction),
                )
            )
            _log_debug(
                f"taint: hit on sink {name!r} at index {index}; "
                f"tainted args = "
                f"{[(r, sorted(ls)) for r, ls in sampled if ls]!r}"
            )

    def _sample_names(
        self, state: State[TaintedValue], callee: Any, names: tuple[str, ...]
    ) -> list[tuple[str, frozenset[str]]]:
        """Sample label sets for each register, variable or stack argument."""
        sampled: list[tuple[str, frozenset[str]]] = []
        for name in names:
            value = state.regs.get(name)
            if name.startswith(STACK_ARGUMENT_PREFIX):
                address = _stack_argument_address(state, callee, name)
                size = resolve_call_abi(state, callee).ptr_size
                value = None if address is None else state.load(address, size)
            sampled.append((name, self._labels_of(value)))
        return sampled

    def _sample_mlil_params(
        self, state: State[TaintedValue], callee: Any, instruction: Any
    ) -> list[tuple[str, frozenset[str]]]:
        """Sample the arguments of an MLIL call, named by where they are passed."""
        params = instruction.params
        names = argument_names(state.bv, callee, len(params))
        return [
            (name, self._labels_of(self._inner._eval(state, param)))
            for name, param in zip(names, params)
        ]

    # Opcodes that are safe to _eval in a read-only sampling context.
    # These are HLIL *expression* nodes — they read values but do not write
    # to state.regs or state.memory.  The two mutating statement opcodes
    # (HLIL_VAR_INIT and HLIL_ASSIGN) are intentionally absent so that a
    # future BN lift change that places one of them inside a call's .params
    # list cannot corrupt the state during sink inspection.
    _PURE_HLIL_PARAM_OPS: frozenset[str] = frozenset({
        "HLIL_VAR",
        "HLIL_CONST",
        "HLIL_CONST_PTR",
        "HLIL_IMPORT",
        "HLIL_DEREF",
        "HLIL_ADD",
        "HLIL_SUB",
        "HLIL_AND",
        "HLIL_OR",
        "HLIL_XOR",
        "HLIL_MUL",
        "HLIL_LSL",
        "HLIL_LSR",
        "HLIL_ASR",
        "HLIL_DIVU",
        "HLIL_DIVS",
        "HLIL_MODU",
        "HLIL_MODS",
        "HLIL_NEG",
        "HLIL_NOT",
        "HLIL_SX",
        "HLIL_ZX",
        "HLIL_CMP_E",
        "HLIL_CMP_NE",
        "HLIL_CMP_SLT",
        "HLIL_CMP_SLE",
        "HLIL_CMP_SGT",
        "HLIL_CMP_SGE",
        "HLIL_CMP_ULT",
        "HLIL_CMP_ULE",
        "HLIL_CMP_UGT",
        "HLIL_CMP_UGE",
        "HLIL_ADDRESS_OF",
        "HLIL_ARRAY_INDEX",
        "HLIL_STRUCT_FIELD",
        "HLIL_INTRINSIC",
        "HLIL_UNDEF",
        "HLIL_UNIMPL",
    })

    def _sample_hlil_params(
        self, state: State[TaintedValue], instruction: Any
    ) -> list[tuple[str, frozenset[str]]]:
        """Sample label sets from an HLIL_CALL's `.params` expressions.

        Each param is an HLIL expression node; we evaluate it through the
        inner adapter's `_eval` (under TaintDomain) and read its labels.
        Params are keyed by their source variable name when the param is a
        bare `HLIL_VAR` (the common case — `sink(x19)`), otherwise by a
        positional `argN` label so the hit still names the dirty slot.

        Guard: only opcodes listed in `_PURE_HLIL_PARAM_OPS` are evaluated.
        Any param whose opcode is not in the allow-list (e.g. a future BN
        lift change that places `HLIL_VAR_INIT` or `HLIL_ASSIGN` inside a
        call's param list) is skipped with a debug log and recorded as
        `frozenset()` (clean).  This ensures sink inspection is provably
        side-effect-free regardless of future BN lift changes.
        """
        params = getattr(instruction, "params", None)
        if not params:
            return []
        sampled: list[tuple[str, frozenset[str]]] = []
        for pos, param in enumerate(params, start=1):
            key = self._param_key(param, pos)
            op_name = getattr(getattr(param, "operation", None), "name", "")
            if op_name not in self._PURE_HLIL_PARAM_OPS:
                # Mutating or unknown opcode: skip evaluation to avoid
                # side effects during sink inspection.
                _log_debug(
                    f"taint._sample_hlil_params: skipping param {pos} "
                    f"with non-pure op {op_name!r} (not in allow-list)"
                )
                sampled.append((key, frozenset()))
                continue
            try:
                value = self._inner._eval(state, param)
            except Exception:  # pragma: no cover - defensive
                value = None
            sampled.append((key, self._labels_of(value)))
        return sampled

    @staticmethod
    def _param_key(param: Any, pos: int) -> str:
        """Name for a call param: its variable name if HLIL_VAR, else argN."""
        op_name = getattr(getattr(param, "operation", None), "name", "")
        if op_name == "HLIL_VAR":
            var = getattr(param, "var", None)
            var_name = getattr(var, "name", None)
            if isinstance(var_name, str):
                return var_name
        return f"arg{pos}"

    def _lookup_sinks(self, name: str) -> list[TaintSink]:
        """Find sinks matching `name`, honoring the `_` prefix quirk.

        Mirrors `ProcedureRegistry.lookup`'s two-tier match: exact
        first, then with a leading underscore stripped. We do this on
        the *callee* name rather than on the sink's `symbol` so users
        can register sinks under the bare name (`"system"`) and still
        catch `_system` on Mach-O.
        """
        if name in self._sinks_by_name:
            return self._sinks_by_name[name]
        if name.startswith("_") and name[1:] in self._sinks_by_name:
            return self._sinks_by_name[name[1:]]
        return []

    @staticmethod
    def _labels_of(value: Any) -> frozenset[str]:
        """Extract the label set from a `TaintedValue`, else empty."""
        if isinstance(value, TaintedValue):
            return value.labels
        return frozenset()

    @staticmethod
    def _function_start(callee: Any) -> int:
        """Pull the callee's start address; 0 if not available."""
        start = getattr(callee, "start", None)
        if isinstance(start, int):
            return start
        return 0


# ----------------------------------------------------------------------
# Top-level analysis entry point.
# ----------------------------------------------------------------------
def analyze_function(
    bv: "BinaryView",
    function: "Function",
    sources: list[TaintSource],
    sinks: list[TaintSink],
    *,
    max_steps: int = 100_000,
    il_level: ILLevel = ILLevel.LLIL,
    registry: Optional[ProcedureRegistry] = None,
    trace: bool = False,
    trace_limit: int = 10_000,
    is_cancelled: Callable[[], bool] | None = None,
) -> TaintReport:
    """Run taint reachability on `function` and return every sink hit.

    Builds a `State[TaintedValue]` over `TaintDomain`, seeds each
    `TaintSource.register` with `tainted(0, source.label)`, wraps the
    appropriate IL adapter in a `TaintInterceptingAdapter`, and drives
    the engine until it returns or `max_steps` is exhausted.

    `registry` is forwarded to the inner adapter so callers can swap
    in a custom procedure-summary set (e.g. one whose summaries
    propagate taint instead of stripping it). `None` uses the default
    libc registry — note that the built-in summaries write clean
    `state.domain.const(...)` return values, which strips any
    incoming taint at the return register. That's acceptable for
    reachability of taint *to* the sink, which is what this analysis
    reports.

    HLIL is supported via the same `HLILAdapter` used by the symbex
    and concrete emulation analyses. Unmodeled HLIL ops degrade
    gracefully (taint not propagated, no crash) per the framework's
    None-tolerant convention. Exact hit sets may differ from LLIL/MLIL
    because HLIL variables use name-keyed storage rather than registers;
    seed sources by the variable name BN assigns, not by raw register
    name, when using HLIL.

    The returned `TaintReport.hits` is in CFG-walk order. Optional
    `trace=True` records up to `trace_limit` executed instructions.
    `is_cancelled` is polled before each instruction. A cancellation
    or step-budget cutoff preserves hits and trace entries already
    collected; absence of hits in a partial run is not a negative result.
    """
    # 1. Build the state.  Swap the default FlatByteMemory for a
    #    TaintedMemory so a tainted value spilled to a stack slot / buffer and
    #    reloaded keeps its labels (FlatByteMemory round-trips through bytes and
    #    drops the labels — see core/memory/tainted.py).  This makes direct
    #    store/load taint flows detectable; the libc copy summaries
    #    (strcpy/strncpy/strcat/memcpy) ALSO carry taint src->dst,
    #    because they copy through the domain value path over this same
    #    TaintedMemory.  sprintf/snprintf variadic-data taint remains unhandled.
    state: State[TaintedValue] = State(bv=bv, domain=TaintDomain())
    state.mem = TaintedMemory()

    # 2. Seed sources. The concrete value doesn't affect reachability
    #    — the labels are what propagate. We pick 0 as a stable
    #    sentinel; tests assert on labels, not on the value.
    prepare_call(state, function)
    for source in sources:
        _seed_source(state, function, source, il_level)

    # 3. Pick inner adapter + IL function. Mirror
    #    `analyses.emulator._build_adapter_and_il`'s test-friendly
    #    fallback: if `function` doesn't expose `low_level_il` /
    #    `medium_level_il` (e.g. a fake list-of-instructions in tests),
    #    treat `function` itself as the IL function.
    inner, il_function = _build_inner(function, il_level, registry)

    # 4. Wrap in the interception adapter. Thread the IL level through so
    #    the default-arg sampling can use HLIL call-param expressions
    #    instead of ABI register names when running at HLIL.
    report = TaintReport()
    adapter = TaintInterceptingAdapter(
        inner=inner, sinks=sinks, report=report, il_level=il_level
    )

    # 5. Drive the engine.
    engine = Engine(state=state, adapter=adapter)
    stats: RunStats = engine.run_function(
        il_function,
        max_steps=max_steps,
        trace=trace,
        trace_limit=trace_limit,
        is_cancelled=is_cancelled,
    )
    report.steps_executed = stats.steps_executed
    report.halted_at_step_budget = stats.halted_at_step_budget
    report.halted_at_exit = stats.halted_at_exit
    report.cancelled = stats.cancelled
    report.diagnostics = stats.diagnostics
    report.trace = stats.trace
    report.trace_truncated = stats.trace_truncated
    report.skipped_calls = dict(inner.skipped_calls)
    report.suspect_lifts = dict(inner.suspect_lifts)

    if report.halted_at_step_budget:
        _log_warn(
            f"taint.analyze_function: step budget exhausted; "
            f"report may be incomplete (hits={len(report.hits)})"
        )

    return report


def _build_inner(
    function: Any,
    il_level: ILLevel,
    registry: Optional[ProcedureRegistry],
) -> tuple[Any, Any]:
    """Construct the inner LLIL / MLIL / HLIL adapter and pick the IL function.

    Returns `(adapter, il_function)`. Delegates to
    `core.il_adapter._dispatch.build_adapter_and_il` for all three IL levels
    so the IL-function selection logic is shared with the other analyses
    (emulator, symbex). LLIL/MLIL branches keep their direct
    construction paths for the test-fake fallback (the dispatch module
    does the same `getattr` dance, so behaviour is identical).
    """
    if il_level is ILLevel.LLIL:
        il_function = getattr(function, "low_level_il", function)
        return LLILAdapter(registry=registry), il_function
    if il_level is ILLevel.MLIL:
        il_function = getattr(function, "medium_level_il", function)
        return MLILAdapter(registry=registry), il_function
    if il_level is ILLevel.HLIL:
        # Delegate to the shared dispatch helper — it selects HLILAdapter
        # and resolves the high_level_il function (or falls back to the
        # function itself for test fakes that don't expose .high_level_il).
        return build_adapter_and_il(function, ILLevel.HLIL, registry)
    raise ValueError(f"unknown IL level: {il_level!r}")


__all__ = [
    "TaintSource",
    "TaintSink",
    "TaintHit",
    "TaintReport",
    "TaintInterceptingAdapter",
    "argument_names",
    "analyze_function",
]
