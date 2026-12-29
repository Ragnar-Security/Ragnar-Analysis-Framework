"""Integration: concrete string summaries read static (.rodata) literals.

Regression test: ``_read_concrete_byte``
only consulted ``state.memory.get`` and so returned ``None`` for static string
literals (which are never explicitly stored), making strcmp/strcpy/strlen dead
on real binaries. The fix falls back to the initialized binary image
(``read_image_bytes``), exactly like ``_read_cstring``.

BN-required (the whole point is a real binary with a real ``.rodata``).
"""

from __future__ import annotations

import pytest

pytest.importorskip("binaryninja")

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain  # noqa: E402
from ragnar_analysis_framework.core.procedures import (  # noqa: E402
    _concrete_strlen,
    _read_concrete_byte,
    _summary_strcpy,
)
from ragnar_analysis_framework.core.state import State  # noqa: E402
from ragnar_analysis_framework.headless import load_binary  # noqa: E402

_HELLO = "tests/fixtures/hello"


def _first_string(bv):
    for s in bv.strings:
        if s.length >= 2:
            return s
    pytest.skip("no usable string in the fixture")


def test_read_concrete_byte_reads_rodata_literal():
    bv = load_binary(_HELLO)
    assert bv is not None
    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    s = _first_string(bv)
    # The literal is never stored into state.memory — only the image fallback
    # can read it. Before the fix this returned None.
    first = _read_concrete_byte(state, s.start)
    assert first is not None, "static .rodata byte must be readable via the image"
    assert first == bv.read(s.start, 1)[0]


def test_concrete_strlen_over_rodata_literal():
    bv = load_binary(_HELLO)
    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    s = _first_string(bv)
    # BN's String.length excludes the NUL; _concrete_strlen counts to the NUL.
    assert _concrete_strlen(state, s.start) == s.length


def test_written_cell_shadows_the_image():
    bv = load_binary(_HELLO)
    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    s = _first_string(bv)
    state.memory[s.start] = 0x41  # 'A' — an explicit store wins over the image
    assert _read_concrete_byte(state, s.start) == 0x41


def test_strcpy_value_path_copies_rodata_literal_byte_identical():
    """The value-path strcpy copies a static .rodata literal byte-for-byte.

    strcpy copies via ``state.load`` / ``state.store``
    instead of the concrete-byte dict shim.  This guards that the new path is
    byte-IDENTICAL for concrete emulation: a ``.rodata`` source literal (read
    only via the image fallback — never explicitly stored) copies into a fresh
    fake-heap destination with exactly the source bytes, including the NUL.
    """
    bv = load_binary(_HELLO)
    state: State[int] = State(bv=bv, domain=ConcreteDomain())
    s = _first_string(bv)
    src = s.start
    dst = 0x7F_0001_0000  # fake-heap-ish scratch address, nothing mapped there
    # Drive the summary directly: x0/rdi = dst, x1/rsi = src.
    from ragnar_analysis_framework.core.procedures import _ARG_REGS

    a0, a1 = _ARG_REGS[bv.arch.name][:2]
    state.set_reg(a0, dst)
    state.set_reg(a1, src)
    _summary_strcpy(state, bv, None)
    expected = bv.read(src, s.length + 1)  # +1 for the NUL strcpy copies
    got = bytes(_read_concrete_byte(state, dst + i) for i in range(s.length + 1))
    assert got == expected, "value-path strcpy must be byte-identical to the source"
