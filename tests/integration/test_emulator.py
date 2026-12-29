"""Integration test for the new analyses.emulator wiring against BN.

Skipped automatically when `binaryninja` isn't importable or the
required fixture binary hasn't been built yet.
"""

from __future__ import annotations

import os

import pytest

binaryninja = pytest.importorskip("binaryninja")


_FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
    "hello",
)


@pytest.mark.skipif(
    not os.path.exists(_FIXTURE),
    reason="requires tests/fixtures/hello -- see tests/fixtures/README.md",
)
def test_emulate_entry_on_hello_fixture():
    """End-to-end: load fixture, emulate the entry function, sanity-check
    the result. Doesn't assert specific register values (those depend
    on the binary) — just that the engine actually ran instructions and
    halted cleanly."""
    from ragnar_analysis_framework.analyses.emulator import emulate_entry

    bv = binaryninja.load(_FIXTURE)
    try:
        result = emulate_entry(bv, max_steps=10_000)
    finally:
        # `bv` may or may not need explicit teardown; the BN API is
        # liberal here. Best-effort.
        close = getattr(bv, "file", None)
        if close is not None:
            closer = getattr(close, "close", None)
            if closer is not None:
                try:
                    closer()
                except Exception:
                    pass

    assert result.steps_executed > 0
    assert result.halted_at_step_budget is False
