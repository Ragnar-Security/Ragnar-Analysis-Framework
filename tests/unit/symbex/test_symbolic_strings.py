"""Unit tests for the constraint-linked symbolic string models .

These cover ``SimStrcmp`` / ``SimStrncmp`` and the ``strlen`` summary when both
pointers are concrete addresses but the buffer content is symbolic — the
``read()`` → ``strcmp()`` dataflow case.  The key assertion is that z3 can
SOLVE for the concrete input that makes the comparison return 0 (the result is
algebraically linked to the buffer bytes, not a fresh unconstrained BVS).

BN-less (no ``binaryninja`` import).  z3 is required for every test here, so the
whole module skips cleanly without the symbex extra via ``importorskip``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)
from ragnar_analysis_framework.symbex.memory.paged import (  # noqa: E402
    PagedSymbolicMemory,
)
from ragnar_analysis_framework.core.procedures import (  # noqa: E402
    apply_summary_if_any,
    default_registry,
)
from ragnar_analysis_framework.core.sim.procedures import (  # noqa: E402
    SimRead,
    SimStrcmp,
    SimStrncmp,
)
from ragnar_analysis_framework.core.state import State  # noqa: E402


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------

def _bv(arch_name: str = "aarch64") -> SimpleNamespace:
    return SimpleNamespace(arch=SimpleNamespace(name=arch_name, regs={}))


def _callee(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, symbol=SimpleNamespace(short_name=name))


def _sym_state() -> State:
    """A symbolic State backed by PagedSymbolicMemory (holds symbolic cells)."""
    return State(bv=_bv("aarch64"), domain=SymbolicDomain(), mem=PagedSymbolicMemory())


def _as_expr(value):
    """Pull the z3 expr out of a register value (SymbolicValue or raw BitVecRef).

    The return-register write unwraps a ``SymbolicValue`` through the register
    propagation seam, so a strcmp result read back from ``state.regs`` can be a
    bare z3 ``BitVecRef`` or a ``SymbolicValue`` depending on the path.
    """
    return value.expr if isinstance(value, SymbolicValue) else value


def _read_symbolic(state: State, buf: int, count: int) -> None:
    """Run SimRead to fill ``buf..buf+count`` with fresh symbolic bytes."""
    state.set_reg("x0", 0)       # fd
    state.set_reg("x1", buf)     # buf (concrete address)
    state.set_reg("x2", count)   # count
    SimRead().as_summary().apply(state, state.bv, _callee("read"))


def _write_cstring(state: State, addr: int, text: str) -> None:
    for i, b in enumerate(text.encode("latin-1") + b"\x00"):
        state.memory[addr + i] = b


# ----------------------------------------------------------------------
# read() -> strcmp() dataflow is constraint-linked.
# ----------------------------------------------------------------------

class TestStrcmpConstraintLinked:
    def test_strcmp_solves_for_secret_input(self):
        """read()->strcmp(): z3 solves the symbolic input that makes strcmp==0.

        The strcmp return value is
        algebraically linked to the (symbolic) buffer bytes, so constraining the
        result to 0 forces the solver to recover the concrete ``"secret"`` input.
        """
        st = _sym_state()
        # read() symbolic bytes into buf (room for "secret\0").
        _read_symbolic(st, buf=0x8000, count=16)
        # The concrete comparand at 0x2000.
        _write_cstring(st, 0x2000, "secret")

        st.set_reg("x0", 0x8000)  # symbolic buf
        st.set_reg("x1", 0x2000)  # concrete "secret"
        SimStrcmp().as_summary().apply(st, st.bv, _callee("strcmp"))

        expr = _as_expr(st.regs["x0"])
        assert expr.size() == 32  # 32-bit int result

        solver = z3.Solver()
        solver.add(expr == 0)
        assert solver.check() == z3.sat, "strcmp result must be solvable for ==0"

        model = solver.model()
        recovered = bytes(
            model.eval(st.mem._get_cell(0x8000 + i), model_completion=True).as_long()
            for i in range(7)
        )
        # The ONLY input that makes strcmp("?", "secret") == 0 is "secret\0".
        assert recovered == b"secret\x00", recovered

    def test_strcmp_not_unconstrained_bvs(self):
        """The linked result is NOT a fresh unconstrained BVS.

        A fresh ``strcmp_ret_N`` BVS would let ``expr != 0`` hold for *every*
        assignment of the buffer.  With the linked model, pinning the buffer to
        the matching string forces ``expr == 0`` — i.e. ``expr != 0`` is UNSAT
        once the buffer equals the comparand.
        """
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)
        _write_cstring(st, 0x2000, "pw")

        st.set_reg("x0", 0x8000)
        st.set_reg("x1", 0x2000)
        SimStrcmp().as_summary().apply(st, st.bv, _callee("strcmp"))
        expr = _as_expr(st.regs["x0"])

        solver = z3.Solver()
        # Pin the buffer to "pw\0".
        for i, b in enumerate(b"pw\x00"):
            solver.add(st.mem._get_cell(0x8000 + i) == b)
        solver.add(expr != 0)
        # If the model were unconstrained, this would be SAT.  Linked → UNSAT.
        assert solver.check() == z3.unsat

    def test_strcmp_mismatch_forces_nonzero(self):
        """Pinning the buffer to a non-matching string forces strcmp != 0."""
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)
        _write_cstring(st, 0x2000, "secret")

        st.set_reg("x0", 0x8000)
        st.set_reg("x1", 0x2000)
        SimStrcmp().as_summary().apply(st, st.bv, _callee("strcmp"))
        expr = _as_expr(st.regs["x0"])

        solver = z3.Solver()
        for i, b in enumerate(b"wrong\x00"):
            solver.add(st.mem._get_cell(0x8000 + i) == b)
        solver.add(expr == 0)
        assert solver.check() == z3.unsat

    def test_strcmp_unmapped_tail_not_spurious_match(self):
        """An UNMAPPED tail byte is NOT a terminator — no spurious ``==0`` win.

        Regression for the bug where ``_strcmp_expr`` ``break``s on the first
        unmapped byte and uses ``0`` (equal) as the base case, making an UNKNOWN
        tail indistinguishable from a PROVEN-EQUAL tail.

        Setup: only ONE buffer byte is mapped (``read(buf, 1)``) compared against
        the concrete, fully-mapped ``"ab\\0"``.  Real ``strcmp`` cannot return 0
        unless ``buf[0]=='a'`` AND ``buf[1]=='b'`` AND a NUL follows.  With the
        fix, the unmapped buf[1]/buf[2] are minted as fresh linked bytes, so:

        * pinning ``buf[0]=='a'`` and forcing the (fresh) next byte != ``'b'``
          must be UNSAT for ``==0`` — the spurious match is gone.
        * ``==0`` overall is still SAT (set the fresh bytes to ``'b'`` then NUL),
          confirming the model stays *linked* rather than severed.
        """
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=1)  # ONLY buf[0] mapped
        _write_cstring(st, 0x2000, "ab")          # concrete "ab\0" (3 bytes)

        st.set_reg("x0", 0x8000)
        st.set_reg("x1", 0x2000)
        SimStrcmp().as_summary().apply(st, st.bv, _callee("strcmp"))
        expr = _as_expr(st.regs["x0"])

        # The fix persisted a fresh BVS into the unmapped buf[1] cell.
        buf1 = st.mem._get_cell(0x8001)
        assert buf1 is not None, "unmapped tail byte should be minted + persisted"

        # Spurious-match guard: buf[0]='a' but next byte != 'b' ⇒ NOT equal.
        neg = z3.Solver()
        neg.add(st.mem._get_cell(0x8000) == ord("a"))
        neg.add(buf1 != ord("b"))
        neg.add(expr == 0)
        assert neg.check() == z3.unsat, "unmapped tail must not manufacture ==0"

        # Linkage sanity: ==0 is still reachable when the tail can match.
        pos = z3.Solver()
        pos.add(expr == 0)
        assert pos.check() == z3.sat


# ----------------------------------------------------------------------
# strncmp — same model, bounded by min(n, MAX_LEN).
# ----------------------------------------------------------------------

class TestStrncmpConstraintLinked:
    def test_strncmp_prefix_match_solvable(self):
        """strncmp(buf, "secretXX", 3) == 0 forces buf[0:3] == 'sec'."""
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)
        _write_cstring(st, 0x2000, "secretXX")

        st.set_reg("x0", 0x8000)
        st.set_reg("x1", 0x2000)
        st.set_reg("x2", 3)  # n
        SimStrncmp().as_summary().apply(st, st.bv, _callee("strncmp"))
        expr = _as_expr(st.regs["x0"])

        solver = z3.Solver()
        solver.add(expr == 0)
        assert solver.check() == z3.sat
        model = solver.model()
        recovered = bytes(
            model.eval(st.mem._get_cell(0x8000 + i), model_completion=True).as_long()
            for i in range(3)
        )
        assert recovered == b"sec", recovered

    def test_strncmp_beyond_n_unconstrained(self):
        """strncmp only constrains the first n bytes — byte n is free.

        With n=3, the 4th buffer byte is outside the compared window, so
        ``expr == 0`` must remain SAT for an arbitrary 4th byte.
        """
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)
        _write_cstring(st, 0x2000, "abcdef")

        st.set_reg("x0", 0x8000)
        st.set_reg("x1", 0x2000)
        st.set_reg("x2", 3)
        SimStrncmp().as_summary().apply(st, st.bv, _callee("strncmp"))
        expr = _as_expr(st.regs["x0"])

        solver = z3.Solver()
        solver.add(expr == 0)
        solver.add(st.mem._get_cell(0x8003) == ord("Z"))  # 4th byte != 'd'
        assert solver.check() == z3.sat


# ----------------------------------------------------------------------
# strlen over a symbolic buffer — bounded symbolic length, not undef.
# ----------------------------------------------------------------------

class TestStrlenSymbolic:
    def test_strlen_symbolic_length_is_linked(self):
        """strlen over a symbolic buffer returns a length linked to the bytes.

        Constraining the result to 3 forces a NUL at index 3 (and z3 keeps the
        earlier bytes non-NUL).  A bounded symbolic length — NOT ``undef``.
        """
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)

        reg = default_registry()
        st.set_reg("x0", 0x8000)
        applied = apply_summary_if_any(st, _callee("strlen"), reg)
        assert applied

        res = _as_expr(st.regs["x0"])
        # size_t width on aarch64 is 8 bytes → 64-bit expr.
        assert res.size() == 64

        solver = z3.Solver()
        solver.add(res == 3)
        assert solver.check() == z3.sat
        model = solver.model()
        # length 3 ⇒ NUL at index 3.
        assert model.eval(st.mem._get_cell(0x8003), model_completion=True).as_long() == 0

        # Negative assertion that FAILS under the broken `undef` fallback: a
        # length-3 result forces a NUL at index 3, so asserting every byte of
        # the read(16) buffer is non-zero must be UNSAT.  Under the unlinked
        # `undef` fallback (where `res` has no relation to the bytes) this would
        # be SAT — the linked model is what makes it contradictory.
        neg = z3.Solver()
        neg.add(res == 3)
        for i in range(16):
            neg.add(st.mem._get_cell(0x8000 + i) != 0)
        assert neg.check() == z3.unsat

    def test_strlen_zero_length_forces_leading_nul(self):
        """strlen == 0 forces buf[0] to be the NUL terminator."""
        st = _sym_state()
        _read_symbolic(st, buf=0x8000, count=16)
        reg = default_registry()
        st.set_reg("x0", 0x8000)
        apply_summary_if_any(st, _callee("strlen"), reg)
        res = _as_expr(st.regs["x0"])

        solver = z3.Solver()
        solver.add(res == 0)
        assert solver.check() == z3.sat
        model = solver.model()
        assert model.eval(st.mem._get_cell(0x8000), model_completion=True).as_long() == 0

        # Negative assertion (fails under broken fallback): res == 0 forces the
        # leading byte to be NUL, so pinning buf[0] non-zero must be UNSAT.
        neg = z3.Solver()
        neg.add(res == 0)
        neg.add(st.mem._get_cell(0x8000) != 0)
        assert neg.check() == z3.unsat

    def test_strlen_concrete_buffer_unchanged(self):
        """A fully-concrete buffer still returns a concrete length (fast path)."""
        st = _sym_state()
        _write_cstring(st, 0x3000, "hello")
        reg = default_registry()
        st.set_reg("x0", 0x3000)
        apply_summary_if_any(st, _callee("strlen"), reg)
        res = st.regs["x0"]
        # Concrete fast path → a concrete value (try_concretize resolves to 5).
        assert st.domain.try_concretize(res) == 5

    def test_strlen_genuinely_unmapped_is_undef(self):
        """strlen on a fully-unmapped concrete address still degrades to undef.

        No symbolic or concrete cell at the address ⇒ the symbolic model can't
        read a byte ⇒ fall back to ``undef`` (unconstrained), unchanged.
        """
        st = _sym_state()
        reg = default_registry()
        st.set_reg("x0", 0x9999_0000)  # nothing mapped here
        apply_summary_if_any(st, _callee("strlen"), reg)
        res = _as_expr(st.regs["x0"])
        # undef is a fresh unconstrained BVS — solvable for any value.
        solver = z3.Solver()
        solver.add(res == 42)
        assert solver.check() == z3.sat


# ----------------------------------------------------------------------
# Unconstrained fallback preserved for genuinely-symbolic pointers.
# ----------------------------------------------------------------------

class TestUnconstrainedFallback:
    def test_symbolic_pointer_falls_back_to_bvs(self):
        """A genuinely-symbolic pointer keeps the documented BVS fallback."""
        st = _sym_state()
        _write_cstring(st, 0x2000, "secret")
        st.set_reg("x0", z3.BitVec("sym_ptr", 64))  # symbolic pointer
        st.set_reg("x1", 0x2000)
        SimStrcmp().as_summary().apply(st, st.bv, _callee("strcmp"))
        res = _as_expr(st.regs["x0"])
        # Unconstrained BVS: both ==0 and !=0 satisfiable independently.
        s_eq = z3.Solver()
        s_eq.add(res == 0)
        s_ne = z3.Solver()
        s_ne.add(res != 0)
        assert s_eq.check() == z3.sat
        assert s_ne.check() == z3.sat
