"""Unit tests for the new concrete-emulator features (BN-less).

Covers the four additions landed alongside the emulator-feature work:

1. `exit()` halts the run — both the libc `_summary_exit` summary and the
   engine's post-step `state.globals["_exited"]` poll.
2. The opt-in execution trace — `Engine.run_function(trace=True)` records a
   `TraceEntry` per executed instruction, in order, capped at `trace_limit`
   with a truncation flag.
3. `analyses.emulator.format_result` — the human-readable summary string.
4. A sampling of the new concrete libc summaries (`memset`, `strcmp`,
   `atoi`, `calloc`, `getenv`) behaving sanely.

Everything here runs without `binaryninja` — we drive the engine with a
scripted fake adapter (mirroring `test_engine.py`) and call the concrete
summaries directly against a `State[int]` over `ConcreteDomain`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


from ragnar_analysis_framework.analyses.emulator import (
    EmulatorResult,
    format_result,
)
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine, StepResult, TraceEntry
from ragnar_analysis_framework.core.procedures import (
    _summary_atoi,
    _summary_calloc,
    _summary_exit,
    _summary_getenv,
    _summary_memset,
    _summary_strcmp,
)
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Fakes (mirror test_engine.py)
# ----------------------------------------------------------------------
@dataclass
class _FakeFunction:
    """Stand-in for a BN IL function — a list of fake instructions.

    Subscriptable like BN's IL function so `Engine._trace_address` can read
    `function[index].address`. Each instruction is a SimpleNamespace with an
    `.address` so the trace records real addresses.
    """

    name: str
    instrs: list[Any] = field(default_factory=list)

    def __getitem__(self, index: int) -> Any:
        return self.instrs[index]

    def __hash__(self) -> int:
        return hash(self.name)


@dataclass
class _ScriptedAdapter:
    """Adapter that returns a queued sequence of `StepResult`s by index."""

    script: dict[int, StepResult] = field(default_factory=dict)

    def step(self, state, function, index) -> StepResult:
        return self.script.get(index, StepResult())


def _bv() -> SimpleNamespace:
    """Minimal x86_64-shaped BV fake so the ABI arg/ret tables resolve."""
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))


def _state() -> State[int]:
    return State(bv=_bv(), domain=ConcreteDomain())


# ----------------------------------------------------------------------
# 1. exit() halts the run
# ----------------------------------------------------------------------
class TestExitHalts:
    def test_summary_exit_sets_globals(self):
        """`_summary_exit` records the halt flag and the exit status."""
        state = _state()
        state.set_reg("rdi", 7)  # exit(7): rdi is the x86_64 first arg
        ret = _summary_exit(state, state.bv, callee=None)
        assert ret is None  # exit is noreturn
        assert state.globals.get("_exited") is True
        assert state.globals.get("_exit_status") == 7

    def test_engine_halts_when_exited_flag_set(self):
        """A step that sets `_exited` halts the run before the budget."""

        class _ExitingAdapter:
            """Step 0 simulates a call to exit(); later steps would loop."""

            def step(self, state, function, index) -> StepResult:
                if index == 0:
                    state.globals["_exited"] = True
                    state.globals["_exit_status"] = 42
                    return StepResult()  # falls through, but engine halts
                return StepResult(next_index=0)  # would spin forever

            def __init__(self) -> None:
                pass

        state = _state()
        engine = Engine(state, _ExitingAdapter())
        checks = iter((False, True))
        stats = engine.run_function(
            _FakeFunction("f"), max_steps=1, is_cancelled=lambda: next(checks)
        )

        assert stats.halted_at_exit is True
        assert stats.halted_at_step_budget is False
        assert stats.cancelled is False
        assert stats.diagnostics == ()
        assert stats.steps_executed == 1  # halted right after the exit step

    def test_no_exit_means_clean_return(self):
        """Without an `_exited` flag, a RET halts cleanly (regression)."""
        adapter = _ScriptedAdapter(script={0: StepResult(is_return=True)})
        state = _state()
        engine = Engine(state, adapter)
        stats = engine.run_function(_FakeFunction("f"), max_steps=10)
        assert stats.halted_at_exit is False
        assert stats.halted_at_step_budget is False


# ----------------------------------------------------------------------
# 2. Execution trace
# ----------------------------------------------------------------------
def _linear_function(n: int) -> _FakeFunction:
    """A function of `n` instructions, each with a distinct address."""
    instrs = [SimpleNamespace(address=0x1000 + i * 4) for i in range(n)]
    return _FakeFunction("lin", instrs)


class TestTrace:
    def test_trace_off_by_default_is_empty(self):
        adapter = _ScriptedAdapter(script={2: StepResult(is_return=True)})
        state = _state()
        stats = Engine(state, adapter).run_function(_linear_function(3))
        assert stats.trace == []
        assert stats.trace_truncated is False

    def test_trace_records_executed_instructions_in_order(self):
        # Three fallthrough instructions then a return at index 3.
        adapter = _ScriptedAdapter(script={3: StepResult(is_return=True)})
        state = _state()
        stats = Engine(state, adapter).run_function(
            _linear_function(4), trace=True
        )
        # Steps 1..4 ran at indices 0..3, addresses 0x1000, 0x1004, ...
        assert [e.index for e in stats.trace] == [0, 1, 2, 3]
        assert [e.step for e in stats.trace] == [1, 2, 3, 4]
        assert [e.address for e in stats.trace] == [
            0x1000,
            0x1004,
            0x1008,
            0x100C,
        ]
        assert stats.trace_truncated is False
        assert all(isinstance(e, TraceEntry) for e in stats.trace)

    def test_trace_caps_at_limit_and_flags_truncation(self):
        # A self-loop at index 0 runs forever; cap the trace well below the
        # step budget so we observe truncation without budget exhaustion.
        adapter = _ScriptedAdapter(script={0: StepResult(next_index=0)})
        state = _state()
        stats = Engine(state, adapter).run_function(
            _linear_function(1), max_steps=50, trace=True, trace_limit=10
        )
        assert len(stats.trace) == 10  # capped
        assert stats.trace_truncated is True
        # The run itself was NOT truncated — it kept going to the budget.
        assert stats.halted_at_step_budget is True
        assert stats.steps_executed == 50

    def test_trace_tolerates_missing_address(self):
        # Instruction without an `.address` attribute → address None, no crash.
        func = _FakeFunction("noaddr", [SimpleNamespace()])
        adapter = _ScriptedAdapter(script={0: StepResult(is_return=True)})
        state = _state()
        stats = Engine(state, adapter).run_function(func, trace=True)
        assert stats.trace[0].address is None


# ----------------------------------------------------------------------
# 3. format_result
# ----------------------------------------------------------------------
class TestFormatResult:
    def _result(self, **overrides: Any) -> EmulatorResult:
        state = _state()
        state.set_reg("rax", 0x1234)
        state.set_reg("rbx", 0)  # zero → omitted from the register section
        state.memory[0x4000] = 0xAA
        state.memory[0x4001] = 0xBB
        base = dict(
            final_state=state,
            steps_executed=12,
            halted_at_step_budget=False,
        )
        base.update(overrides)
        return EmulatorResult(**base)

    def test_contains_steps_halt_reason_and_registers(self):
        out = format_result(self._result())
        assert "steps executed : 12" in out
        assert "clean return" in out
        assert "rax" in out and "0x1234" in out
        # A zero register is filtered out of the non-zero section.
        assert "rbx" not in out
        # Memory write summary present.
        assert "memory writes" in out
        assert "0x4000" in out

    def test_exit_halt_reason_shows_code(self):
        out = format_result(
            self._result(halted_at_exit=True, exit_code=3)
        )
        assert "exit(3)" in out

    def test_budget_halt_reason(self):
        out = format_result(self._result(halted_at_step_budget=True))
        assert "step budget" in out

    def test_trace_section_present_when_traced(self):
        result = self._result(
            trace=[TraceEntry(step=1, index=0, address=0x1000)]
        )
        out = format_result(result)
        assert "trace (1 entry)" in out
        assert "0x1000" in out

    def test_trace_elides_middle_for_long_traces(self):
        trace = [
            TraceEntry(step=i + 1, index=i, address=0x1000 + i)
            for i in range(100)
        ]
        out = format_result(self._result(trace=trace), trace_lines=5)
        assert "elided" in out
        # First and last addresses shown; a middle one elided.
        assert "0x1000" in out
        assert hex(0x1000 + 99) in out
        assert hex(0x1000 + 50) not in out


# ----------------------------------------------------------------------
# 4. New concrete libc summaries
# ----------------------------------------------------------------------
def _store_cstr(state: State[int], addr: int, text: bytes) -> None:
    for i, b in enumerate(text):
        state.memory[addr + i] = b
    state.memory[addr + len(text)] = 0  # terminating NUL


class TestNewSummaries:
    def test_memset_fills_concrete_bytes(self):
        state = _state()
        state.set_reg("rdi", 0x5000)  # ptr
        state.set_reg("rsi", 0x41)  # 'A'
        state.set_reg("rdx", 4)  # n
        ret = _summary_memset(state, state.bv, None)
        assert ret == 0x5000  # returns ptr
        assert [state.memory.get(0x5000 + i) for i in range(4)] == [0x41] * 4

    def test_strcmp_equal_and_unequal(self):
        state = _state()
        _store_cstr(state, 0x6000, b"hello")
        _store_cstr(state, 0x6100, b"hello")
        _store_cstr(state, 0x6200, b"world")
        state.set_reg("rdi", 0x6000)
        state.set_reg("rsi", 0x6100)
        assert _summary_strcmp(state, state.bv, None) == 0  # equal

        state.set_reg("rsi", 0x6200)
        # "hello" < "world" → negative (0xFFFFFFFF two's-complement -1).
        assert _summary_strcmp(state, state.bv, None) == 0xFFFFFFFF

    def test_atoi_parses_signed_decimal(self):
        state = _state()
        _store_cstr(state, 0x7000, b"  -123abc")
        state.set_reg("rdi", 0x7000)
        # -123 as a 32-bit two's-complement value.
        assert _summary_atoi(state, state.bv, None) == (-123 & 0xFFFFFFFF)

    def test_atoi_non_numeric_returns_zero(self):
        state = _state()
        _store_cstr(state, 0x7100, b"xyz")
        state.set_reg("rdi", 0x7100)
        assert _summary_atoi(state, state.bv, None) == 0

    def test_calloc_returns_zeroed_block(self):
        state = _state()
        state.set_reg("rdi", 4)  # nmemb
        state.set_reg("rsi", 8)  # size → 32 bytes
        addr = _summary_calloc(state, state.bv, None)
        assert isinstance(addr, int) and addr != 0
        assert all(state.memory.get(addr + i) == 0 for i in range(32))

    def test_getenv_returns_null(self):
        state = _state()
        _store_cstr(state, 0x8000, b"PATH")
        state.set_reg("rdi", 0x8000)
        assert _summary_getenv(state, state.bv, None) == 0
