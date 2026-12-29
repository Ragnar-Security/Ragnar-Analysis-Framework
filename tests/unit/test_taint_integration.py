"""Integration test: `TaintDomain` driving the generic `Engine`.

This is the smallest end-to-end exercise of the domain: build a `State` with
`TaintDomain`, seed a register with a taint label, run a tiny scripted
adapter that performs `add(arg0, const(5))` and stores the result, then
verify the destination register carries the seeded label.

The point is to demonstrate that label propagation works *through the
engine* — not just in isolated domain-op unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from ragnar_analysis_framework.core.domain.taint import (
    TaintDomain,
    TaintedValue,
    tainted,
)
from ragnar_analysis_framework.core.engine import Engine, StepResult
from ragnar_analysis_framework.core.state import State


@dataclass
class _FakeFunction:
    """Stand-in for a BN `Function` — engines only need a hashable id."""

    name: str

    def __hash__(self) -> int:
        return hash(self.name)


@dataclass
class _AddAndStoreAdapter:
    """Tiny scripted adapter: `dst = arg0 + 5; return`.

    At index 0 it reads `arg0`, adds a domain constant `5`, writes the
    result to `dst`. At index 1 it returns. We use the State directly
    rather than going through any real IL.
    """

    domain: TaintDomain
    trace: list[tuple[str, int]] = field(default_factory=list)

    def step(self, state: State[TaintedValue], function, index) -> StepResult:
        self.trace.append((function.name, index))
        if index == 0:
            arg0 = state.regs["arg0"]
            five = self.domain.const(5, 4)
            state.regs["dst"] = self.domain.add(arg0, five, 4)
            return StepResult()
        return StepResult(is_return=True)


@pytest.fixture
def domain() -> TaintDomain:
    return TaintDomain()


@pytest.fixture
def state(domain) -> State[TaintedValue]:
    return State(bv=object(), domain=domain)


def test_taint_flows_through_engine_add(domain, state):
    # Seed: arg0 is the taint source.
    state.regs["arg0"] = tainted(0x1234, "argv")

    adapter = _AddAndStoreAdapter(domain=domain)
    engine = Engine(state, adapter)
    engine.run_function(_FakeFunction("f"))

    dst = state.regs["dst"]
    assert dst.value == 0x1234 + 5
    # The "argv" label flowed through the add.
    assert dst.labels == frozenset({"argv"})


def test_untainted_constant_does_not_pollute_destination(domain, state):
    # Same scenario but arg0 carries no taint; result must also be clean.
    state.regs["arg0"] = domain.const(0x1234, 4)

    adapter = _AddAndStoreAdapter(domain=domain)
    engine = Engine(state, adapter)
    engine.run_function(_FakeFunction("f"))

    dst = state.regs["dst"]
    assert dst.value == 0x1234 + 5
    assert dst.labels == frozenset()
