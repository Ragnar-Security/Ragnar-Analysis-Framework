"""Fixed behavioral probes for the unsigned arithmetic leaves in this corpus.

The fixture ABI is known from construction. This is a benchmark observation,
not signature inference or native execution of an unknown program.
"""

from __future__ import annotations

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine
from ragnar_analysis_framework.core.il_adapter.strict_llil import (
    StrictLLILAdapter,
    UnsupportedILError,
)
from ragnar_analysis_framework.core.state import State
from ragnar_analysis_framework.symbex.simos import STACK_TOP

# Chosen before measuring: zero, small odd, mixed bits, and unsigned wrap boundary.
PROBES = (0, 3, 0x12345678, 0xFFFFFFFF)
MAX_STEPS = 64


class _LeafAdapter(StrictLLILAdapter[int]):
    def step(self, state, function, index):
        result = super().step(state, function, index)
        # Even a later clean RET cannot repair an uninitialized read or an
        # approximated call. Discard that probe rather than scoring a default.
        if self.notices or result.call_target is not None:
            raise UnsupportedILError("unsupported_il", "probe left the modeled leaf envelope")
        return result


def observe(bv, function) -> tuple[int | None, ...]:
    """Model the low 32 bits of RAX on return; None means not established."""
    il = function.low_level_il
    if il is None:
        return (None,) * len(PROBES)
    adapter = _LeafAdapter()
    observations = []
    for value in PROBES:
        state = State(bv=bv, domain=ConcreteDomain())
        state.set_reg("rdi", value)
        sp = STACK_TOP - 8
        state.set_reg("rsp", sp)
        state.store(sp, 0, 8)
        try:
            stats = Engine(state, adapter).run_function(il, max_steps=MAX_STEPS)
        except UnsupportedILError:
            observations.append(None)
            continue
        result = state.regs.get("rax")
        if stats.halted_at_step_budget or stats.halted_at_exit or result is None:
            observations.append(None)
        else:
            observations.append(result & 0xFFFFFFFF)
    return tuple(observations)


def agreement(left: tuple[int | None, ...], right: tuple[int | None, ...]) -> float | None:
    """Fraction of matching jointly observed outputs; no overlap means no evidence."""
    if len(left) != len(right):
        raise ValueError("behavior signatures use different probe counts")
    comparable = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    if not comparable:
        return None
    return sum(a == b for a, b in comparable) / len(comparable)
