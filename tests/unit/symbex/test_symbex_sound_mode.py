"""symbex_function threads sound_mode onto the auto-upgraded PagedSymbolicMemory."""
from __future__ import annotations

import inspect

from ragnar_analysis_framework.symbex.memory.concretization import AnyStrategy, EvalStrategy
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory


def test_sound_mode_false_keeps_eval_read():
    # Assert the public default: without sound_mode, reads are eval (unsound-fast).
    mem = PagedSymbolicMemory()
    assert mem.sound_mode is False
    assert isinstance(mem.read_strategy, EvalStrategy)


def test_sound_mode_true_backend_uses_any_reads():
    mem = PagedSymbolicMemory(sound_mode=True)
    assert isinstance(mem.read_strategy, AnyStrategy)


def test_sound_mode_kwarg_accepted_by_symbex_function():
    """The kwarg exists and is keyword-only (signature contract)."""
    from ragnar_analysis_framework.symbex.driver import symbex_function

    sig = inspect.signature(symbex_function)
    assert "sound_mode" in sig.parameters
    p = sig.parameters["sound_mode"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is False
