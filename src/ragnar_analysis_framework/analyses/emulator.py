"""Concrete IL emulator built on the generic Engine + ConcreteDomain.

This module is the thin wiring layer over the core. There is no per-opcode
logic here — that lives in the `core/il_adapter` adapters. We just build a
`State[int]` over a `ConcreteDomain`, hand it to an `Engine` along with the
chosen IL adapter, and drive `Engine.run_function`.

The `il_level` kwarg picks which IL Binary Ninja exposes (LLIL, MLIL or
HLIL) and which adapter we use.

Public API mirrors the plugin use cases: `emulate_function(bv, fn)`
for the "At Function" command and `emulate_entry(bv)` for the "Entry"
command. Both return an `EmulatorResult` so callers (CLI, UI command
handlers, tests) can inspect the final state and step count without
poking around at engine internals.

Import-time policy: this module is part of `analyses/`, which stays
importable without `binaryninjaui`. We do allow a
`binaryninja` runtime import via `TYPE_CHECKING`, but the module body
itself never touches BN — the engine and adapter handle BN lookups
lazily via the `bv` passed at the seam.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

from ragnar_analysis_framework.core.arch import entry_function, prepare_call, resolve_call_abi
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine, RunStats, TraceEntry
from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.il_adapter.mlil import FRAME_BASE
from ragnar_analysis_framework.core.procedures import ProcedureRegistry
from ragnar_analysis_framework.core.report import InstructionDiagnostic
from ragnar_analysis_framework.core.sim.mmio import MMIODevice
from ragnar_analysis_framework.core.state import State

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]


@dataclass
class EmulatorResult:
    """Outcome of one concrete-emulation run.

    * `final_state` — the `State[int]` after the engine returned. Holds
      register / variable and memory contents at the point the run
      halted.
    * `steps_executed` — how many adapter `step()` calls the engine
      made. Useful for tests and progress reporting.
    * `halted_at_step_budget` — `True` only if the next instruction
      could not run because `max_steps` was reached.
    * `halted_at_exit` — `True` if the run stopped because a summarised
      `exit()` (or raw `exit` syscall) requested a halt. Mutually
      exclusive with `halted_at_step_budget`.
    * `exit_code` — the integer status passed to `exit()` when
      `halted_at_exit` is `True` (may be `None` if the code wasn't a
      concrete int); `None` otherwise.
    * `trace` — the executed-instruction trace (a `list[TraceEntry]`),
      populated only when `emulate_function(..., trace=True)`. Empty
      otherwise.
    * `cancelled` — the caller's cancellation callback stopped the run
      before its next instruction. `diagnostics` identifies the cursor
      for cancellation or step cutoff.
    * `trace_truncated` — the trace stopped recording at `trace_limit`
      before execution ended.
    """

    final_state: State[int]
    steps_executed: int
    halted_at_step_budget: bool
    halted_at_exit: bool = False
    exit_code: Optional[int] = None
    trace: list[TraceEntry] = field(default_factory=list)
    trace_truncated: bool = False
    cancelled: bool = False
    diagnostics: tuple[InstructionDiagnostic, ...] = ()
    # Detached rows in (register name, frame, value) order.
    final_registers: tuple[tuple[str, int | None, int], ...] = ()
    # Opcodes that were skipped because no visitor handles them.  When this is
    # not empty, the final state is unreliable.
    unimplemented: dict[str, int] = field(default_factory=dict)
    # Intrinsics such as `mrs` and `wfe`.  Their outputs read as zero here.
    unmodeled_intrinsics: dict[str, int] = field(default_factory=dict)
    # Calls and jumps whose target did not run and has no summary.  When this is
    # not empty, the final state is incomplete.
    skipped_calls: dict[str, int] = field(default_factory=dict)
    # Instructions that ran and that BN is known to lift wrongly.  When this is
    # not empty, the final state can be wrong.
    suspect_lifts: dict[str, int] = field(default_factory=dict)
    # A jump or return went to an address without known code, which ended the
    # run.  `skipped_calls` has the address.
    halted_at_unknown_target: bool = False
    # The return register after the function returned, at pointer width.
    return_value: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the v1 report without serializing the live final state."""
        return {
            "type": "emulator",
            "schema_version": 1,
            "steps_executed": self.steps_executed,
            "halted_at_step_budget": self.halted_at_step_budget,
            "halted_at_exit": self.halted_at_exit,
            "cancelled": self.cancelled,
            "exit_code": self.exit_code,
            "trace_truncated": self.trace_truncated,
            "trace": [entry.to_dict() for entry in self.trace],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
            "unimplemented": dict(self.unimplemented),
            "unmodeled_intrinsics": dict(self.unmodeled_intrinsics),
            "skipped_calls": dict(self.skipped_calls),
            "suspect_lifts": dict(self.suspect_lifts),
            "halted_at_unknown_target": self.halted_at_unknown_target,
            "return_value": self.return_value,
            "final_registers": [
                {"register": name, "frame": frame, "value": value}
                for name, frame, value in self.final_registers
            ],
        }


def _is_flag(key: Any) -> bool:
    """True for a condition flag, which is stored beside the registers."""
    return isinstance(key, str) and key.startswith("flag:")


def _snapshot_registers(
    registers: Iterable[tuple[str | tuple[int, str], int]],
) -> tuple[tuple[str, int | None, int], ...]:
    """Capture concrete physical registers and frame-scoped variables."""
    rows: list[tuple[str, int | None, int]] = []
    for key, value in registers:
        if not isinstance(value, int) or _is_flag(key) or key[1:] == (FRAME_BASE,):
            continue
        if isinstance(key, str):
            rows.append((key, None, value))
        else:
            frame, name = key
            rows.append((name, frame, value))
    rows.sort(key=lambda row: (row[0], row[1] is not None, row[1] or 0))
    return tuple(rows)


def _build_adapter_and_il(
    function: Any,
    il_level: ILLevel,
    registry: Optional[ProcedureRegistry] = None,
):
    """Compatibility wrapper around the shared dispatch helper.

    The real implementation lives in
    `core/il_adapter/_dispatch.build_adapter_and_il` so the
    symbex driver can reuse the same selection logic without
    importing `analyses/emulator`. This wrapper preserves the original
    private-helper call sites (e.g. existing unit tests that may import
    `_build_adapter_and_il` directly) while keeping the canonical
    implementation in one place.
    """
    return build_adapter_and_il(function, il_level, registry)


def emulate_function(
    bv: "BinaryView",
    function: "Function",
    *,
    max_steps: int = 100_000,
    il_level: ILLevel = ILLevel.LLIL,
    registry: Optional[ProcedureRegistry] = None,
    trace: bool = False,
    trace_limit: int = 10_000,
    is_cancelled: Callable[[], bool] | None = None,
    devices: "Iterable[MMIODevice]" = (),
    args: Sequence[int] = (),
    enter_calls: bool = False,
) -> EmulatorResult:
    """Concrete-emulate `function` at the requested IL level.

    Builds the standard concrete pipeline (State[int] + ConcreteDomain
    + adapter + Engine) and drives `Engine.run_function` over the IL
    function selected by `il_level`. The returned `EmulatorResult`
    exposes the final state plus diagnostic counters.

    Note the engine walks the *IL function* (LLIL or MLIL), not the
    raw BN `Function`. We pass the IL function into `engine.run_function`
    so the adapter's `step()` indexes match.

    Engine.run_function returns a `RunStats` we surface unchanged.
    The authoritative `halted_at_step_budget` signal comes from the
    engine — comparing `steps_executed >= max_steps` from the outside
    can false-positive on a clean return that lands exactly on the
    budget boundary.

    `trace=True` records a per-instruction execution trace (capped at
    `trace_limit`) on the result. It is off by default — the engine's
    hot path allocates nothing when tracing is disabled. The exit code
    (when the run halted via `exit()`) is read back from
    `state.globals["_exit_status"]`, which `procedures._summary_exit`
    populates alongside the halt flag.

    `is_cancelled` is polled at instruction boundaries; cancellation
    preserves the partial concrete state and any recorded trace.

    `devices` are memory-mapped peripherals for bare-metal targets, for
    example `PL011(0x3F201000, rx=b"hello\\r")` from `core.sim.mmio`.

    `args` are passed as the function's calling convention requires, in
    registers and then on the stack.  Each one fills one register or one stack
    slot, so split a 64-bit value on a 32-bit target as its ABI does.  The
    stack pointer and return address are always set up.

    `enter_calls` applies to MLIL.  LLIL always enters functions that have no
    summary.  MLIL skips them and records them in `skipped_calls`, unless this
    is set; see `core.il_adapter.mlil` for what that needs.
    """
    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    for device in devices:
        state.mmio.map(device)
    prepare_call(state, function, args)

    adapter, il_function = _build_adapter_and_il(function, il_level, registry)
    if enter_calls and il_level is ILLevel.MLIL:
        adapter.enter_calls = True

    state.curr_function = il_function
    state.curr_index = 0

    engine = Engine(state=state, adapter=adapter)
    stats: RunStats = engine.run_function(
        il_function,
        max_steps=max_steps,
        trace=trace,
        trace_limit=trace_limit,
        is_cancelled=is_cancelled,
    )

    exit_code: Optional[int] = None
    if stats.halted_at_exit:
        try:
            status = state.globals.get("_exit_status")
            exit_code = status if isinstance(status, int) else None
        except Exception:  # pragma: no cover - states without globals
            exit_code = None

    return EmulatorResult(
        final_state=state,
        steps_executed=stats.steps_executed,
        halted_at_step_budget=stats.halted_at_step_budget,
        halted_at_exit=stats.halted_at_exit,
        exit_code=exit_code,
        trace=stats.trace,
        trace_truncated=stats.trace_truncated,
        cancelled=stats.cancelled,
        diagnostics=stats.diagnostics,
        final_registers=_snapshot_registers(state.regs.items()),
        unimplemented=dict(adapter.unimplemented),
        unmodeled_intrinsics=dict(adapter.unmodeled_intrinsics),
        skipped_calls=dict(adapter.skipped_calls),
        suspect_lifts=dict(adapter.suspect_lifts),
        halted_at_unknown_target=stats.halted_at_unknown_target,
        return_value=_return_value(state, function, stats),
    )


def _return_value(state: State[int], function: Any, stats: RunStats) -> Optional[int]:
    """The integer return register, if the function returned."""
    if (
        stats.halted_at_exit or stats.halted_at_step_budget or stats.cancelled
        or stats.halted_at_unknown_target
    ):
        return None
    register = resolve_call_abi(state, function).ret_reg
    value = None if register is None else state.regs.get(register)
    return value if isinstance(value, int) else None


def _halt_reason(result: EmulatorResult) -> str:
    """One-line, human-readable description of why the run stopped."""
    if result.cancelled:
        return "cancelled"
    if result.halted_at_exit:
        code = result.exit_code
        return f"exit({code})" if code is not None else "exit(<unknown>)"
    if result.halted_at_step_budget:
        return "step budget exhausted"
    if result.halted_at_unknown_target:
        return "jump or return to an address without known code"
    return "clean return (RET / empty call stack)"


def format_result(
    result: EmulatorResult,
    *,
    max_regs: int = 24,
    trace_lines: int = 20,
) -> str:
    """Render an `EmulatorResult` as a readable summary.

    This is a debugging view, NOT a `repr` dump — it shows the
    information a reverse engineer actually wants after a run:

    * the step count and the halt reason (clean ret / `exit(code)` /
      step-budget);
    * the non-zero / interesting registers, in hex, capped at `max_regs`
      (uninitialised registers read as 0 under `ConcreteDomain`, so a
      register only appears here if something wrote a non-zero value);
    * a one-line memory-write summary — how many cells were written and a
      few of the lowest addresses;
    * when a trace is present, the first and last `trace_lines` entries
      (eliding the middle for long traces).

    Only physical registers (bare-string keys) are shown; MLIL/HLIL
    scoped variables (tuple keys) are summarised as a count so the output
    stays legible. The string is deterministic (registers and addresses
    sorted) so it is safe to snapshot in tests.
    """
    state = result.final_state
    lines: list[str] = []

    lines.append("=== Emulation result ===")
    lines.append(f"steps executed : {result.steps_executed}")
    lines.append(f"halt reason    : {_halt_reason(result)}")
    if result.unimplemented:
        skipped = ", ".join(f"{op} x{n}" for op, n in sorted(result.unimplemented.items()))
        lines.append(f"skipped opcodes: {skipped} (result is unreliable)")
    if result.skipped_calls:
        names = ", ".join(f"{name} x{n}" for name, n in sorted(result.skipped_calls.items()))
        lines.append(f"skipped calls  : {names} (result is incomplete)")
    if result.suspect_lifts:
        names = ", ".join(sorted(result.suspect_lifts))
        lines.append(f"warning: Binary Ninja lifts these wrongly: {names}")
    if result.unmodeled_intrinsics:
        names = ", ".join(f"{op} x{n}" for op, n in sorted(result.unmodeled_intrinsics.items()))
        lines.append(f"intrinsics     : {names} (outputs read as zero)")

    # --- Registers -----------------------------------------------------
    # Physical registers are bare-string keys; MLIL/HLIL scoped vars are
    # (scope, name) tuples. Show the former, count the latter.
    phys: list[tuple[str, Any]] = []
    scoped = 0
    for key, value in state.regs.items():
        if _is_flag(key):
            continue
        if isinstance(key, str):
            phys.append((key, value))
        else:
            scoped += 1

    def _is_nonzero(v: Any) -> bool:
        try:
            return int(v) != 0
        except (TypeError, ValueError):
            return True  # non-int (e.g. taint/symbolic) — show it

    interesting = sorted(
        (kv for kv in phys if _is_nonzero(kv[1])), key=lambda kv: kv[0]
    )
    shown = interesting[:max_regs]
    hidden = len(interesting) - len(shown)

    lines.append("")
    header = f"registers (non-zero, {len(interesting)} of {len(phys)})"
    if scoped:
        header += f" [+{scoped} scoped var(s)]"
    lines.append(header + ":")
    if shown:
        for name, value in shown:
            try:
                rendered = f"{int(value) & ((1 << 64) - 1):#x}"
            except (TypeError, ValueError):
                rendered = repr(value)
            lines.append(f"  {name:<8} = {rendered}")
        if hidden > 0:
            lines.append(f"  ... ({hidden} more)")
    else:
        lines.append("  (all zero / uninitialised)")

    # --- Memory --------------------------------------------------------
    try:
        cell_count = len(state.memory)
    except Exception:  # pragma: no cover - exotic memory model
        cell_count = -1
    lines.append("")
    if cell_count < 0:
        lines.append("memory writes  : <unavailable>")
    elif cell_count == 0:
        lines.append("memory writes  : 0 cells")
    else:
        try:
            addrs = sorted(int(a) for a in state.memory.keys())
        except Exception:  # pragma: no cover - exotic memory model
            addrs = []
        preview = ", ".join(f"{a:#x}" for a in addrs[:5])
        more = f", +{len(addrs) - 5} more" if len(addrs) > 5 else ""
        lines.append(f"memory writes  : {cell_count} cell(s) [{preview}{more}]")

    # --- Trace ---------------------------------------------------------
    if result.trace:
        lines.append("")
        n = len(result.trace)
        lines.append(f"trace ({n} entr{'y' if n == 1 else 'ies'}):")

        def _fmt(entry: TraceEntry) -> str:
            addr = f"{entry.address:#x}" if entry.address is not None else "?"
            return f"  step {entry.step:<5} idx {entry.index:<4} @ {addr}"

        if n <= trace_lines * 2:
            for entry in result.trace:
                lines.append(_fmt(entry))
        else:
            for entry in result.trace[:trace_lines]:
                lines.append(_fmt(entry))
            lines.append(f"  ... ({n - trace_lines * 2} entries elided) ...")
            for entry in result.trace[-trace_lines:]:
                lines.append(_fmt(entry))

    return "\n".join(lines)


def emulate_entry(bv: "BinaryView", **kwargs: Any) -> EmulatorResult:
    """Concrete-emulate from `bv.entry_point`'s function.

    Backs the plugin's `Entry` command: looks up the function
    containing `bv.entry_point` and hands it to `emulate_function`.
    Extra keyword arguments (e.g. `max_steps`, `il_level`) are forwarded.

    Raises `ValueError` if BN can't resolve a function at the entry
    point — preserving today's behaviour of failing loudly rather than
    silently emulating nothing.
    """
    entry_point = getattr(bv, "entry_point", None)
    if entry_point is None:
        raise ValueError("bv.entry_point is None; cannot emulate entry")
    function = entry_function(bv)
    if function is None:
        raise ValueError(
            f"no function at entry point {entry_point:#x}"
        )
    return emulate_function(bv, function, **kwargs)


__all__ = [
    "EmulatorResult",
    "ILLevel",
    "TraceEntry",
    "emulate_function",
    "emulate_entry",
    "format_result",
]
