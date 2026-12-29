"""Unit tests for symbolic register-width propagation + LLIL neg/not (Fixes #1, #4).

These cover the real-binary-symex enablers productized from the validated
int-overflow POC:

* **Fix #1** — ``_propagate_register_write`` now handles ``SymbolicValue`` via
  z3: a 32-bit sub-register write (``edi``) reaches the 64-bit full reg
  (``rdi``) with the x86-64 zero-extend quirk, a byte write (``al``) preserves
  the upper symbolic bits of ``rax``, and the concrete-``int`` path is
  unchanged.

* **Fix #4** — ``visit_llil_neg`` / ``visit_llil_not`` exist on the LLIL
  adapter (LLIL emits them; without the visitors they were a silent no-op that
  produced a wrong value).

All symbolic tests gate on z3 via ``importorskip`` so a venv without the
``symbex`` extra stays green.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain, SymbolicValue  # noqa: E402
from ragnar_analysis_framework.core.il_adapter.llil import (  # noqa: E402
    LLILAdapter,
    _propagate_register_write,
)
from ragnar_analysis_framework.core.state import State  # noqa: E402


# ----------------------------------------------------------------------
# Fakes — x86-64 rax/edi-shaped arch.regs (no binaryninja import)
# ----------------------------------------------------------------------
def _reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_X86_64_REGS = {
    # rax family
    "rax": _reg_info("rax", 0, 8),
    "eax": _reg_info("rax", 0, 4),
    "ax":  _reg_info("rax", 0, 2),
    "ah":  _reg_info("rax", 1, 1),
    "al":  _reg_info("rax", 0, 1),
    # rdi family (the ABI's first integer arg)
    "rdi": _reg_info("rdi", 0, 8),
    "edi": _reg_info("rdi", 0, 4),
    "di":  _reg_info("rdi", 0, 2),
    "dil": _reg_info("rdi", 0, 1),
}


def _x86_bv() -> SimpleNamespace:
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs=_X86_64_REGS))


def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _as_int(v: Any) -> int:
    """Simplify a SymbolicValue / raw BitVec to a concrete int (asserts concrete)."""
    expr = v.expr if isinstance(v, SymbolicValue) else v
    s = z3.simplify(expr)
    assert z3.is_bv_value(s), f"expected concrete bitvec, got {s}"
    return s.as_long()


@pytest.fixture
def sym_state() -> State[SymbolicValue]:
    return State(bv=_x86_bv(), domain=SymbolicDomain())


# ----------------------------------------------------------------------
# Fix #1 — symbolic register-width propagation
# ----------------------------------------------------------------------
class TestSymbolicRegPropagation:
    def test_edi_write_zero_extends_into_rdi(self, sym_state):
        """Writing a 32-bit sub-reg (edi) makes rdi == ZeroExt(edi) (the quirk).

        With a concrete BitVecVal 0xAABBCCDD into edi, rdi must read back the
        zero-extended 0x00000000AABBCCDD — proving the 32→64 zero-extend path.
        """
        val = SymbolicValue(expr=z3.BitVecVal(0xAABBCCDD, 32), size=4)
        # Mirror the visitor's contract: caller writes the dest reg, then
        # propagation mirrors it across the overlap layout.
        sym_state.set_reg("edi", val)
        _propagate_register_write(sym_state, "edi", val, 4)

        rdi = sym_state.regs["rdi"]
        assert isinstance(rdi, SymbolicValue)
        assert _as_int(rdi) == 0x00000000AABBCCDD
        # edi itself is the caller's write (left intact by propagation).
        assert _as_int(sym_state.regs["edi"]) == 0xAABBCCDD

    def test_edi_symbolic_arg_reaches_rdi(self, sym_state):
        """A genuinely-symbolic edi write makes rdi carry the same symbol.

        This is the exact ABI-arg case: scanf's output pointer is passed in
        edi/rdi.  After writing a fresh BVS to edi, reading rdi must yield an
        expression that mentions the BVS (not undef), so SimProcedure.arg(0)
        (which reads the full reg) sees the symbolic value.
        """
        sym = z3.BitVec("arg0", 32)
        edi_val = SymbolicValue(expr=sym, size=4)
        sym_state.set_reg("edi", edi_val)
        _propagate_register_write(sym_state, "edi", edi_val, 4)

        rdi = sym_state.regs["rdi"]
        assert isinstance(rdi, SymbolicValue)
        # rdi == ZeroExt(32, arg0); the symbol must appear in the expression.
        assert "arg0" in str(rdi.expr)
        # Constrain arg0 and confirm rdi tracks it.
        solver = z3.Solver()
        solver.add(sym == 0x1234)
        solver.add(rdi.expr != 0x1234)
        assert solver.check() == z3.unsat

    def test_al_write_preserves_upper_rax_bits(self, sym_state):
        """Writing al preserves the upper bytes of a symbolic rax."""
        # Seed rax with a known concrete-but-symbolic value.
        sym_state.regs["rax"] = SymbolicValue(
            expr=z3.BitVecVal(0xDEADBEEFCAFEBABE, 64), size=8
        )
        al_val = SymbolicValue(expr=z3.BitVecVal(0x11, 8), size=1)
        sym_state.set_reg("al", al_val)
        _propagate_register_write(sym_state, "al", al_val, 1)
        # Only the low byte changes.
        assert _as_int(sym_state.regs["rax"]) == 0xDEADBEEFCAFEBA11
        assert _as_int(sym_state.regs["ax"]) == 0xBA11
        assert _as_int(sym_state.regs["ah"]) == 0xBA
        assert _as_int(sym_state.regs["al"]) == 0x11

    def test_full_rax_write_refreshes_all_subs(self, sym_state):
        """Writing rax (full width) refreshes eax/ax/ah/al as Extract slices."""
        _propagate_register_write(
            sym_state,
            "rax",
            SymbolicValue(expr=z3.BitVecVal(0xDEADBEEFCAFEBABE, 64), size=8),
            8,
        )
        assert _as_int(sym_state.regs["eax"]) == 0xCAFEBABE
        assert _as_int(sym_state.regs["ax"]) == 0xBABE
        assert _as_int(sym_state.regs["ah"]) == 0xBA
        assert _as_int(sym_state.regs["al"]) == 0xBE

    def test_concrete_int_path_unchanged(self):
        """The concrete-int path is byte-identical (regression guard)."""
        state = State(bv=_x86_bv(), domain=ConcreteDomain())
        state.regs["rax"] = 0xDEADBEEFCAFEBABE
        state.set_reg("al", 0x11)
        _propagate_register_write(state, "al", 0x11, 1)
        assert state.regs["rax"] == 0xDEADBEEFCAFEBA11
        assert state.regs["ax"] == 0xBA11
        assert state.regs["al"] == 0x11
        # 32-bit write zero-extends.
        state.set_reg("eax", 0x11223344)
        _propagate_register_write(state, "eax", 0x11223344, 4)
        assert state.regs["rax"] == 0x0000000011223344

    def test_unset_register_keeps_one_value(self, sym_state):
        """Two reads of an unknown register, or of parts of it, agree."""
        import z3

        full, low = sym_state.get_reg("rax"), sym_state.get_reg("eax")
        assert sym_state.get_reg("rax") is full
        solver = z3.Solver()
        solver.add(z3.Extract(31, 0, full.expr) != low.expr)
        assert solver.check() == z3.unsat


    def test_missing_part_comes_from_a_seeded_register(self, sym_state):
        """Reading `eax` must not replace a value that only `rax` has."""
        import z3

        value = SymbolicValue(z3.BitVec("seed", 64), 8)
        state = State(bv=sym_state.bv, domain=sym_state.domain, regs={"rax": value})
        low = state.get_reg("eax")
        assert state.get_reg("rax") is value
        assert z3.eq(z3.simplify(low.expr), z3.simplify(z3.Extract(31, 0, value.expr)))

    def test_partial_write_leaves_the_other_bits_unknown(self, sym_state):
        import z3

        sym_state.set_reg("al", SymbolicValue(z3.BitVecVal(3, 8), 1), write_size=1)
        full = sym_state.get_reg("rax").expr
        solver = z3.Solver()
        solver.add(full == 0x1203)
        assert solver.check() == z3.sat
        solver.add(z3.Extract(7, 0, full) != 3)
        assert solver.check() == z3.unsat


# ----------------------------------------------------------------------
# Fix #4 — LLIL neg / not visitors
# ----------------------------------------------------------------------
class TestLLILNegNot:
    def test_llil_neg_symbolic(self, sym_state):
        """visit_llil_neg returns the two's-complement negate as a z3 expr."""
        adapter: LLILAdapter[Any] = LLILAdapter()
        operand = _inst("LLIL_CONST", constant=0x10, size=4)
        inst = _inst("LLIL_NEG", operands=[operand], size=4)
        result = adapter.visit_llil_neg(sym_state, inst, 0)
        assert isinstance(result, SymbolicValue)
        # neg(0x10) over 32 bits == 0xFFFFFFF0.
        assert _as_int(result) & 0xFFFFFFFF == 0xFFFFFFF0

    def test_llil_not_symbolic(self, sym_state):
        """visit_llil_not returns the bitwise complement as a z3 expr."""
        adapter: LLILAdapter[Any] = LLILAdapter()
        operand = _inst("LLIL_CONST", constant=0x0F0F0F0F, size=4)
        inst = _inst("LLIL_NOT", operands=[operand], size=4)
        result = adapter.visit_llil_not(sym_state, inst, 0)
        assert isinstance(result, SymbolicValue)
        assert _as_int(result) & 0xFFFFFFFF == 0xF0F0F0F0

    def test_llil_neg_concrete_matches_domain(self):
        """Concrete-domain neg via the visitor matches domain.neg directly."""
        state = State(bv=_x86_bv(), domain=ConcreteDomain())
        adapter: LLILAdapter[int] = LLILAdapter()
        operand = _inst("LLIL_CONST", constant=5, size=4)
        inst = _inst("LLIL_NEG", operands=[operand], size=4)
        result = adapter.visit_llil_neg(state, inst, 0)
        assert result == state.domain.neg(5, 4)

    def test_llil_neg_none_operand_propagates(self, sym_state):
        """An unimplemented sub-operand (None) makes neg/not return None."""
        adapter: LLILAdapter[Any] = LLILAdapter()
        # An opcode with no visitor → _eval returns None.
        operand = _inst("LLIL_TOTALLY_UNKNOWN", size=4)
        inst = _inst("LLIL_NEG", operands=[operand], size=4)
        assert adapter.visit_llil_neg(sym_state, inst, 0) is None


# ----------------------------------------------------------------------
# Regression: _propagate_register_write_symbolic defensive clamp
# An over-wide SymbolicValue (wider than the full register) must truncate
# instead of raising Z3Exception from a negative ZeroExt amount.
# ----------------------------------------------------------------------
class TestSymbolicRegPropClamp:
    def test_over_wide_value_truncates_not_raises(self, sym_state):
        """A 128-bit SymbolicValue written to a 64-bit register truncates silently.

        Before the defensive clamp, ``ZeroExt(full_bits - size_bits, ...)`` with
        ``size_bits > full_bits`` produced a negative amount → Z3Exception.  Now
        it truncates to the full-register width.
        """
        from ragnar_analysis_framework.core.il_adapter.llil import (
            _propagate_register_write,
        )

        # A 128-bit value written to rax (64-bit full register).
        wide_expr = z3.BitVecVal(0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0, 128)
        wide_val = SymbolicValue(expr=wide_expr, size=16)

        # Must not raise.
        _propagate_register_write(sym_state, "rax", wide_val, 16)

        # rax should hold the low 64 bits of the 128-bit value.
        rax = sym_state.regs.get("rax")
        assert isinstance(rax, SymbolicValue), "rax must be a SymbolicValue after propagation"
        result = _as_int(rax)
        assert result == 0x1234_5678_9ABC_DEF0, (
            f"Expected low 64 bits 0x1234_5678_9ABC_DEF0, got {result:#x}"
        )


# ----------------------------------------------------------------------
# LLIL arith/extend opcode visitors — symbolic cases.
# The MLIL adapter had MUL / shifts / DIV / MOD / SX / ZX; LLIL was missing
# them.  These mirror the concrete unit tests in test_llil_adapter.py with a
# genuinely-symbolic operand to confirm the z3 expression path.
# ----------------------------------------------------------------------
class TestLLILArithExtendsSymbolic:
    def _bin_sym(self, adapter, state, op_name, sym_expr, const_b, size=4):
        """Build LLIL <op>(<symbolic reg>, <const>) and eval to a SymbolicValue."""
        state.set_reg("eax", SymbolicValue(expr=sym_expr, size=size))
        lhs = _inst("LLIL_REG", src=SimpleNamespace(name="eax"), size=size)
        rhs = _inst("LLIL_CONST", constant=const_b, size=size)
        return adapter._eval(
            state, _inst(op_name, operands=[lhs, rhs], size=size)
        )

    def test_mul_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_MUL", x, 3)
        assert isinstance(res, SymbolicValue)
        # res == x * 3; solve a witness.
        solver = z3.Solver()
        solver.add(x == 4)
        solver.add(res.expr != 12)
        assert solver.check() == z3.unsat

    def test_lsl_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_LSL", x, 2)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        solver.add(x == 5)
        solver.add(res.expr != 20)  # 5 << 2
        assert solver.check() == z3.unsat

    def test_lsr_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_LSR", x, 4)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        solver.add(x == 0xF0)
        solver.add(res.expr != 0x0F)  # logical right shift
        assert solver.check() == z3.unsat

    def test_asr_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_ASR", x, 1)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        # -2 (0xFFFFFFFE) >> 1 arithmetic == -1 (0xFFFFFFFF).
        solver.add(x == 0xFFFFFFFE)
        solver.add(res.expr != 0xFFFFFFFF)
        assert solver.check() == z3.unsat

    def test_divu_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_DIVU", x, 7)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        solver.add(x == 100)
        solver.add(res.expr != 14)  # 100 / 7
        assert solver.check() == z3.unsat

    def test_modu_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_MODU", x, 7)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        solver.add(x == 100)
        solver.add(res.expr != 2)  # 100 % 7
        assert solver.check() == z3.unsat

    def test_divs_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_DIVS", x, 3)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        # -10 / 3 (signed, truncate toward zero) == -3 (0xFFFFFFFD).
        solver.add(x == 0xFFFFFFF6)
        solver.add(res.expr != 0xFFFFFFFD)
        assert solver.check() == z3.unsat

    def test_mods_symbolic(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("x", 32)
        res = self._bin_sym(adapter, sym_state, "LLIL_MODS", x, 3)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        # SymbolicDomain.mods uses z3.SRem (sign of DIVIDEND) to match C99 and
        # ConcreteDomain.mods.  -10 SRem 3 == -1 (0xFFFFFFFF as u32).
        # (z3 BitVec ``%`` is SMod — sign of DIVISOR — which would give 2; that
        # was the previous wrong behaviour.)
        solver.add(x == 0xFFFFFFF6)  # -10 as u32
        solver.add(res.expr != 0xFFFFFFFF)  # -1 as u32
        assert solver.check() == z3.unsat

    def test_sx_symbolic_sign_extends(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("xb", 8)
        sym_state.set_reg("al", SymbolicValue(expr=x, size=1))
        src = _inst("LLIL_REG", src=SimpleNamespace(name="al"), size=1)
        src.size = 1
        inst = _inst("LLIL_SX", src=src, size=4)
        res = adapter._eval(sym_state, inst)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        # 0xFF (high bit set) sign-extends to 0xFFFFFFFF.
        solver.add(x == 0xFF)
        solver.add(res.expr != 0xFFFFFFFF)
        assert solver.check() == z3.unsat

    def test_zx_symbolic_zero_extends(self, sym_state):
        adapter: LLILAdapter[Any] = LLILAdapter()
        x = z3.BitVec("xb", 8)
        sym_state.set_reg("al", SymbolicValue(expr=x, size=1))
        src = _inst("LLIL_REG", src=SimpleNamespace(name="al"), size=1)
        src.size = 1
        inst = _inst("LLIL_ZX", src=src, size=4)
        res = adapter._eval(sym_state, inst)
        assert isinstance(res, SymbolicValue)
        solver = z3.Solver()
        # 0xFF zero-extends to 0x000000FF.
        solver.add(x == 0xFF)
        solver.add(res.expr != 0x000000FF)
        assert solver.check() == z3.unsat
