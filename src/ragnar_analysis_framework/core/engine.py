"""IL-agnostic worklist driver.

The Engine knows how to walk a function instruction-by-instruction,
follow control flow, and manage the call stack — but it knows *nothing*
about LLIL/MLIL/HLIL opcodes. All per-instruction work is delegated to
an `ILAdapter` injected by the caller. This module just defines the
protocol the Engine calls.

Why a separate `ILAdapter` protocol here (vs. the one in
`core/il_adapter/base.py`)? The latter is a low-level helper module
for picking IL functions off a BN `Function` (used by ML feature
extraction, which doesn't run the engine). The Engine needs a
richer per-step interface — it doesn't make sense to overload the
feature-extraction module with engine plumbing. Keeping the two
distinct preserves the "core stays import-clean" property: the Engine
protocol lives next to the Engine.

Control-flow contract:

* The outer loop unconditionally advances `state.curr_index` by 1
  after each step **unless** the adapter sets `next_index` on its
  `StepResult`.
* `next_index = None` means "this instruction is a return" — pop a
  call frame and resume the caller; if the stack is empty, the engine
  exits.
* `call_target is not None` means "we're entering a callee" — push
  the current frame (with the *post-increment* return index) and swap
  `curr_function` to the target with `curr_index = 0`.  A tail call swaps
  without pushing, so the callee returns to the caller's caller.
* A hard `max_steps` budget guards against pathological loops in
  headless / CI runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Generic, Optional, Protocol

from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.report import (
    InstructionDiagnostic,
    caller_function_address,
    machine_address,
)

if TYPE_CHECKING:
    from ragnar_analysis_framework.core.state import State


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Lazy-imports `binaryninja.log_warn` so this module stays importable
    in CI without BN.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


@dataclass(frozen=True)
class TraceEntry:
    """One executed-instruction record for an opt-in execution trace.

    * `step` — the 1-based step counter at the time the instruction ran
      (matches `RunStats.steps_executed` for the final entry).
    * `index` — the IL instruction index within `function` that ran.
    * `address` — the instruction's `.address` if BN exposes one, else
      `None`. Fakes / synthetic instructions that lack an `.address`
      attribute record `None` rather than crashing the run.
    * `caller_function_address` — native start of the function containing
      the instruction, or `None` if unavailable.

    The trace is collected only when `Engine.run_function(..., trace=True)`;
    with tracing off, no `TraceEntry` is ever allocated.
    """

    step: int
    index: int
    address: Optional[int]
    caller_function_address: Optional[int] = None

    @property
    def machine_address(self) -> Optional[int]:
        """The executed instruction's machine address, if known."""
        return self.address

    def to_dict(self) -> dict[str, int | None]:
        return {
            "step": self.step,
            "instruction_index": self.index,
            "caller_function_address": self.caller_function_address,
            "machine_address": self.machine_address,
        }


@dataclass(frozen=True)
class StepResult:
    """The Engine's view of what one IL instruction did.

    * `next_index = None` — the instruction was a return; the engine
      will pop the call stack (or halt if empty).
    * `next_index = <int>` — the engine will set `state.curr_index`
      directly to this value and NOT post-increment. Use this for
      GOTO/IF targets.
    * `next_index` omitted (the default-sentinel `_FALLTHROUGH`) — the
      engine will fall through to `curr_index + 1`.
    * `next_index` with `is_return` — continue there in the caller, instead of
      after the call.
    * `call_target` — the BN `Function` we're entering; the engine
      pushes a frame and swaps to it. It starts at `next_index`, or at the
      beginning (the call returns to `curr_index + 1` of the *caller*, saved
      in the frame).
    * `is_tail_call` — with `call_target`, the callee replaces the current
      function: no frame is pushed, so it returns to the caller's caller.
    * `return_address` — with `call_target`, the machine address after the
      call, saved in the frame.
    * `stack_pointer` — with `call_target`, its value when the callee starts.
    * `unresolved` — control went to a target that cannot run, named here.
      With `is_return`, the target counts as a skipped call and the caller
      continues.  Without it, the path ends.
    * `target` — the domain value of a computed jump or return address, for
      drivers that record or solve for it.
    * `choices` — `(address, result)` for each address that `target` could
      equal, when the domain cannot decide.  Every other address is
      `unresolved`.
    * `return_value` — informational; carried so taint/symbolic
      domains can propagate call results. The concrete engine doesn't
      use it directly.
    """

    next_index: Optional[int] = None
    call_target: Any = None  # BN `Function`; Any to avoid hard BN import.
    return_value: Any = None
    # Distinguish "explicit None means return" from "no next_index set".
    is_return: bool = False
    is_tail_call: bool = False
    return_address: Optional[int] = None
    stack_pointer: Any = None
    unresolved: Optional[str] = None
    target: Any = None
    choices: tuple[tuple[int, "StepResult"], ...] = ()

    def enter_callee(self, state: "State[Any]", index: int) -> None:
        """Save the caller at IL index ``index`` before the callee runs."""
        if self.is_tail_call:
            state.tail_call()
        else:
            state.push_call(index + 1, self.return_address, self.stack_pointer)


class ILAdapter(Protocol[V]):
    """Per-instruction dispatch interface for the Engine.

    Implementations decode one IL instruction at `(function, index)`,
    mutate `state` as needed (set registers, store memory, etc.), and
    return a `StepResult` describing the control-flow effect.
    """

    def step(
        self, state: "State[V]", function: Any, index: int
    ) -> StepResult:
        """Execute the instruction at `function`'s IL index `index`."""
        ...


class Engine(Generic[V]):
    """IL-agnostic worklist driver.

    Holds a `State[V]` and an `ILAdapter[V]`. `run_function` walks the
    IL of a function, dispatching each instruction through the adapter
    and consuming the resulting `StepResult` to drive control flow.
    """

    def __init__(self, state: "State[V]", adapter: ILAdapter[V]) -> None:
        self.state = state
        self.adapter = adapter

    def run_function(
        self,
        function: Any,
        *,
        max_steps: int = 100_000,
        trace: bool = False,
        trace_limit: int = 10_000,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> "RunStats":
        """Walk `function` until return, `exit()`, cancellation, or cutoff.

        On entry, sets `state.curr_function = function` and
        `state.curr_index = 0`. On exit, the state reflects wherever
        the engine stopped (caller can inspect `regs`, `memory`, etc.).

        If provided, `is_cancelled` is polled before each instruction.
        Cancellation takes precedence over a simultaneously exhausted budget
        and does not interrupt an instruction in progress. Cancellation and
        cutoff retain the preceding trace and diagnose the pending cursor.

        Returns a `RunStats` describing how the run ended:

        * `steps_executed` — count of adapter `step()` calls.
        * `halted_at_step_budget` — `True` only if a pending step could not
          run because `max_steps` was reached. A clean return on exactly
          the budget's last step is legitimate.
        * `halted_at_exit` — `True` if a summarised `exit()` (or a raw
          `exit`/`exit_group` syscall) set `state.globals["_exited"]`,
          halting the run before its natural return. The companion
          `state.globals["_exit_status"]` carries the exit code (surfaced
          on `EmulatorResult.exit_code`).
        * `trace` — the collected `list[TraceEntry]` when `trace=True`,
          else an empty list. `trace_truncated` is `True` if the trace
          hit `trace_limit` and stopped recording (the run itself
          continues uncapped).

        With tracing off or capped, per-step location lookup and trace
        entry allocation are skipped.
        """
        self.state.curr_function = function
        self.state.curr_index = 0
        # Clear any stale exit flag from a PRIOR run on a reused State. Our
        # entry points build a fresh State per call, but a custom multi-function
        # driver (or a test) might reuse one — without this, a second run would
        # halt at step 1 with a bogus halted_at_exit. Guarded like `_exited()`.
        try:
            g = getattr(self.state, "globals", None)
            if g is not None:
                for k in ("_exited", "_exit_status"):
                    try:
                        del g[k]
                    except (KeyError, TypeError):
                        pass
        except Exception:  # pragma: no cover - defensive
            pass

        # No per-instruction trace storage is needed unless tracing is enabled.
        trace_entries: list[TraceEntry] = []
        trace_truncated = False

        steps = 0
        while True:
            cancelled = is_cancelled is not None and is_cancelled()
            if cancelled or steps >= max_steps:
                if cancelled:
                    message = "analysis cancelled before the next instruction"
                else:
                    message = f"step budget ({max_steps}) exhausted"
                    _log_warn(f"Engine.run_function: {message}; aborting")
                function_at_stop = self.state.curr_function
                index_at_stop = self.state.curr_index
                diagnostic = InstructionDiagnostic(
                    code="cancelled" if cancelled else "budget_cutoff",
                    message=message,
                    instruction_index=index_at_stop,
                    caller_function_address=caller_function_address(function_at_stop),
                    machine_address=self._trace_address(function_at_stop, index_at_stop),
                )
                return RunStats(
                    steps_executed=steps,
                    halted_at_step_budget=not cancelled,
                    trace=trace_entries,
                    trace_truncated=trace_truncated,
                    cancelled=cancelled,
                    diagnostics=(diagnostic,),
                )
            steps += 1

            # Capture the current frame before a call or return can change it.
            if trace and not trace_truncated:
                if len(trace_entries) >= trace_limit:
                    trace_truncated = True
                else:
                    cur_index = self.state.curr_index
                    cur_function = self.state.curr_function
                    trace_entries.append(
                        TraceEntry(
                            step=steps,
                            index=cur_index,
                            address=self._trace_address(cur_function, cur_index),
                            caller_function_address=caller_function_address(cur_function),
                        )
                    )

            result = self.adapter.step(
                self.state, self.state.curr_function, self.state.curr_index
            )

            # exit() / exit syscall: a procedure summary (or the raw-syscall
            # path) sets `state.globals["_exited"]`. Halt cleanly — this is
            # NOT a step-budget abort. Checked after the step so the
            # summary that sets the flag has run. `globals` may be absent on
            # exotic states, so guard the access.
            if self._exited():
                return RunStats(
                    steps_executed=steps,
                    halted_at_step_budget=False,
                    halted_at_exit=True,
                    trace=trace_entries,
                    trace_truncated=trace_truncated,
                )

            # Entering a callee: save return point (next instruction in
            # caller), swap to callee, restart at index 0.
            if result.call_target is not None:
                result.enter_callee(self.state, self.state.curr_index)
                self.state.curr_function = result.call_target
                self.state.curr_index = result.next_index or 0
                continue

            # Return: pop a frame, resume in caller. Empty stack = halt.
            if result.is_return:
                frame = self.state.pop_call()
                if frame is None:
                    return RunStats(
                        steps_executed=steps,
                        halted_at_step_budget=False,
                        halted_at_exit=False,
                        trace=trace_entries,
                        trace_truncated=trace_truncated,
                    )
                self.state.curr_function = frame.function
                self.state.curr_index = (
                    frame.return_index if result.next_index is None else result.next_index
                )
                continue

            # Explicit branch (GOTO/IF target).
            if result.next_index is not None:
                self.state.curr_index = result.next_index
                continue

            if result.unresolved is not None:
                return RunStats(
                    steps_executed=steps,
                    halted_at_step_budget=False,
                    halted_at_unknown_target=True,
                    trace=trace_entries,
                    trace_truncated=trace_truncated,
                )

            # Fall through.
            self.state.curr_index += 1

    # ------------------------------------------------------------------
    # Halt / trace helpers
    # ------------------------------------------------------------------
    def _exited(self) -> bool:
        """Return True if a summarised `exit()` requested a clean halt.

        Reads `state.globals["_exited"]`, set by `procedures._summary_exit`
        (libc `exit`) and the raw `exit`/`exit_group` syscall path. Guarded
        because `state.globals` is a lazily-created plugin that exotic /
        minimal states may not provide.
        """
        try:
            globals_plugin = self.state.globals
        except Exception:  # pragma: no cover - states without a globals plugin
            return False
        try:
            return bool(globals_plugin.get("_exited"))
        except Exception:  # pragma: no cover - non-dict globals
            return False

    @staticmethod
    def _trace_address(function: Any, index: int) -> Optional[int]:
        """Read the machine address at the current IL index, if available."""
        if index < 0:
            return None
        try:
            instruction = function[index]
        except Exception:  # pragma: no cover - defensive; fakes / OOB
            return None
        return machine_address(instruction)


@dataclass(frozen=True)
class RunStats:
    """Outcome statistics returned by `Engine.run_function`.

    Separate from `StepResult` because `StepResult` describes one
    instruction's effect; `RunStats` describes the whole run.

    * `halted_at_exit`, `halted_at_step_budget`, `cancelled`,
      `halted_at_unknown_target` — mutually exclusive stop flags. All are
      `False` on a clean return. The last one means that a jump or return went
      to an address without known code.
    * `diagnostics` — cancellation or budget cutoff with the cursor where
      the run stopped. Empty on return or explicit exit.
    * `trace` — the collected `TraceEntry` list (empty unless the run was
      started with `trace=True`).
    * `trace_truncated` — `True` if the trace hit `trace_limit` and
      stopped recording further entries (the run itself was not
      truncated).
    """

    steps_executed: int
    halted_at_step_budget: bool
    halted_at_exit: bool = False
    trace: list[TraceEntry] = field(default_factory=list)
    trace_truncated: bool = False
    cancelled: bool = False
    diagnostics: tuple[InstructionDiagnostic, ...] = ()
    halted_at_unknown_target: bool = False


__all__ = ["Engine", "ILAdapter", "RunStats", "StepResult", "TraceEntry"]
