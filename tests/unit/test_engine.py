"""Unit tests for `core.engine.Engine`.

A scripted fake `ILAdapter` lets us verify control-flow handling
without any binaryninja IL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine, RunStats, StepResult
from ragnar_analysis_framework.core.state import State


@dataclass
class _FakeFunction:
    """Stand-in for a BN `Function` — just an identifier."""

    name: str
    instructions: tuple = ()
    source_function: SimpleNamespace | None = None

    def __getitem__(self, index):
        return self.instructions[index]

    def __hash__(self) -> int:
        return hash(self.name)


@dataclass
class _ScriptedAdapter:
    """Adapter that returns a queued sequence of `StepResult`s.

    The script is keyed by `(function.name, index)` so we can simulate
    branching and cross-function calls deterministically.
    """

    script: dict[tuple[str, int], StepResult] = field(default_factory=dict)
    trace: list[tuple[str, int]] = field(default_factory=list)

    def step(self, state, function, index) -> StepResult:
        self.trace.append((function.name, index))
        return self.script.get((function.name, index), StepResult())


@pytest.fixture
def state() -> State[int]:
    return State(bv=object(), domain=ConcreteDomain())


class TestFallthrough:
    def test_advances_index_then_halts_on_return(self, state):
        f = _FakeFunction("f")
        adapter = _ScriptedAdapter(
            script={
                # idx 0 falls through (no scripted result -> default)
                # idx 1 falls through
                ("f", 2): StepResult(is_return=True),  # return
            }
        )
        engine = Engine(state, adapter)
        engine.run_function(f)
        assert adapter.trace == [("f", 0), ("f", 1), ("f", 2)]


class TestBranchNextIndex:
    def test_explicit_next_index_overrides_fallthrough(self, state):
        f = _FakeFunction("f")
        adapter = _ScriptedAdapter(
            script={
                ("f", 0): StepResult(next_index=5),  # GOTO 5
                ("f", 5): StepResult(is_return=True),
            }
        )
        engine = Engine(state, adapter)
        engine.run_function(f)
        # We skipped 1..4 entirely.
        assert adapter.trace == [("f", 0), ("f", 5)]

    def test_backward_branch(self, state):
        f = _FakeFunction("f")
        # Loop: 0 -> 1 -> 0 -> 1 -> return
        seen = {"count": 0}

        class _Loop:
            def step(self, state, function, index):
                if index == 1:
                    seen["count"] += 1
                    if seen["count"] >= 2:
                        return StepResult(is_return=True)
                    return StepResult(next_index=0)
                return StepResult()  # fallthrough at idx 0

        engine = Engine(state, _Loop())
        engine.run_function(f, max_steps=20)
        # Loop terminates cleanly.
        assert seen["count"] == 2


class TestCalls:
    def test_call_pushes_frame_and_swaps_function(self, state):
        caller = _FakeFunction("caller")
        callee = _FakeFunction("callee")
        adapter = _ScriptedAdapter(
            script={
                ("caller", 0): StepResult(call_target=callee),
                ("callee", 0): StepResult(is_return=True),
                # On return to caller we resume at index 1 (= 0 + 1).
                ("caller", 1): StepResult(is_return=True),
            }
        )
        engine = Engine(state, adapter)
        engine.run_function(caller)
        assert adapter.trace == [
            ("caller", 0),
            ("callee", 0),
            ("caller", 1),
        ]

    def test_call_stack_empty_after_return(self, state):
        caller = _FakeFunction("caller")
        callee = _FakeFunction("callee")
        adapter = _ScriptedAdapter(
            script={
                ("caller", 0): StepResult(call_target=callee),
                ("callee", 0): StepResult(is_return=True),
                ("caller", 1): StepResult(is_return=True),
            }
        )
        engine = Engine(state, adapter)
        engine.run_function(caller)
        assert state.call_stack == []

    def test_nested_calls(self, state):
        a = _FakeFunction("a")
        b = _FakeFunction("b")
        c = _FakeFunction("c")
        adapter = _ScriptedAdapter(
            script={
                ("a", 0): StepResult(call_target=b),
                ("b", 0): StepResult(call_target=c),
                ("c", 0): StepResult(is_return=True),
                ("b", 1): StepResult(is_return=True),
                ("a", 1): StepResult(is_return=True),
            }
        )
        engine = Engine(state, adapter)
        engine.run_function(a)
        assert adapter.trace == [
            ("a", 0),
            ("b", 0),
            ("c", 0),
            ("b", 1),
            ("a", 1),
        ]

    def test_top_level_return_halts(self, state):
        f = _FakeFunction("f")
        adapter = _ScriptedAdapter(
            script={("f", 0): StepResult(is_return=True)}
        )
        engine = Engine(state, adapter)
        engine.run_function(f)
        # Trace shows the single step then halt.
        assert adapter.trace == [("f", 0)]
        assert state.call_stack == []


class TestStepBudget:
    def test_budget_aborts_runaway_loop(self, state, capsys):
        f = _FakeFunction("f")

        class _SpinForever:
            def step(self, state, function, index):
                return StepResult(next_index=0)

        engine = Engine(state, _SpinForever())
        stats = engine.run_function(f, max_steps=10)
        captured = capsys.readouterr()
        assert "step budget" in captured.err
        assert isinstance(stats, RunStats)
        assert stats.halted_at_step_budget is True
        assert stats.steps_executed == 10

    def test_clean_return_reports_no_budget_halt(self, state):
        f = _FakeFunction("f")
        adapter = _ScriptedAdapter(
            script={("f", 0): StepResult(is_return=True)}
        )
        engine = Engine(state, adapter)
        stats = engine.run_function(f, max_steps=100)
        assert stats.halted_at_step_budget is False
        assert stats.steps_executed == 1

    def test_clean_return_exactly_at_budget_is_not_a_budget_halt(self, state):
        # Budget = 1: a function that returns on its first instruction
        # must report halted_at_step_budget=False even though steps == budget.
        f = _FakeFunction("f")
        adapter = _ScriptedAdapter(
            script={("f", 0): StepResult(is_return=True)}
        )
        engine = Engine(state, adapter)
        stats = engine.run_function(f, max_steps=1)
        assert stats.halted_at_step_budget is False
        assert stats.steps_executed == 1
        assert stats.cancelled is False
        assert stats.diagnostics == ()


@pytest.mark.parametrize(
    ("cancel", "diagnostic_code"),
    [(True, "cancelled"), (False, "budget_cutoff")],
)
def test_stop_diagnostic_points_to_pending_instruction_in_current_frame(
    state, cancel, diagnostic_code
):
    caller = _FakeFunction(
        "f", (SimpleNamespace(address=0x1004),), SimpleNamespace(start=0x1000)
    )
    nested = _FakeFunction(
        "g", (SimpleNamespace(address=0), SimpleNamespace(address=4)), SimpleNamespace(start=0)
    )
    adapter = _ScriptedAdapter(
        script={("f", 0): StepResult(call_target=nested)}
    )

    stats = Engine(state, adapter).run_function(
        caller, max_steps=2, trace=True,
        is_cancelled=lambda: cancel and len(adapter.trace) == 2,
    )

    assert stats.steps_executed == 2
    assert stats.cancelled is cancel
    assert stats.halted_at_step_budget is not cancel
    assert stats.halted_at_exit is False
    assert [entry.to_dict() for entry in stats.trace] == [
        {"step": 1, "instruction_index": 0,
         "caller_function_address": 0x1000, "machine_address": 0x1004},
        {"step": 2, "instruction_index": 0,
         "caller_function_address": 0, "machine_address": 0},
    ]
    (diagnostic,) = stats.diagnostics
    assert diagnostic.code == diagnostic_code
    assert diagnostic.instruction_index == 1
    assert diagnostic.caller_function_address == 0
    assert diagnostic.machine_address == 4
