"""Domain-op parity tests — ConcreteDomain vs SymbolicDomain agreement.

Covers every opcode covered by the LLIL adapter:
mul, lsl (shl), lsr (lshr), asr (ashr), divu, divs, modu, mods, sx (sext),
zx (zext).

For each op we evaluate both domains on a fixed set of representative operands
including negatives and boundary cases, then assert they produce the same
unsigned integer result.  This acts as a cross-domain regression harness: any
future semantic drift between ConcreteDomain and SymbolicDomain will fail here
rather than silently producing divergent symbolic and concrete paths.

How parity is measured:
- ConcreteDomain returns Python ints (already unsigned-masked per the domain
  contract).
- SymbolicDomain returns SymbolicValue whose expr simplifies to a BitVecVal;
  we pull the concrete integer via z3.simplify + as_long.
- Both are compared as unsigned ints at the declared result width.

Gated on z3 being installed (pytest.importorskip) — a venv without the symbex
extra skips this whole file cleanly.
"""

from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain, SymbolicValue  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SIZE = 4  # 32-bit — the common case; a few tests use 8 for edge cases.
_MASK32 = 0xFFFF_FFFF
_MASK64 = 0xFFFF_FFFF_FFFF_FFFF

_concrete = ConcreteDomain()
_symbolic = SymbolicDomain()


def _sym_int(v: SymbolicValue) -> int:
    """Simplify a SymbolicValue's expression to a concrete unsigned int."""
    simplified = z3.simplify(v.expr)
    assert z3.is_bv_value(simplified), (
        f"SymbolicDomain produced a non-concrete expression: {simplified!r}"
    )
    return simplified.as_long()


def _parity(c_result: int, s_result: SymbolicValue, mask: int = _MASK32) -> None:
    """Assert ConcreteDomain and SymbolicDomain agree (unsigned, at mask width)."""
    concrete_val = c_result & mask
    symbolic_val = _sym_int(s_result) & mask
    assert concrete_val == symbolic_val, (
        f"Concrete/symbolic divergence: concrete={concrete_val:#010x} "
        f"symbolic={symbolic_val:#010x}"
    )


# ---------------------------------------------------------------------------
# Unsigned operand helpers for SymbolicDomain
# ---------------------------------------------------------------------------

def _sc(v: int, size: int = _SIZE) -> SymbolicValue:
    """Lift a concrete int into a SymbolicValue constant."""
    return _symbolic.const(v, size)


def _cc(v: int, size: int = _SIZE) -> int:
    """Concrete const — just a masked int (ConcreteDomain.const)."""
    return _concrete.const(v, size)


# ---------------------------------------------------------------------------
# Parametrized parity cases
# ---------------------------------------------------------------------------

# Signed operands we care about (as unsigned 32-bit ints):
_NEG10_U32 = 0xFFFF_FFF6  # -10
_NEG1_U32  = 0xFFFF_FFFF  # -1
_NEG3_U32  = 0xFFFF_FFFD  # -3


class TestMulParity:
    @pytest.mark.parametrize("a,b,expected", [
        (0, 0, 0),
        (1, 1, 1),
        (6, 7, 42),
        (0xFFFF_FFFF, 2, 0xFFFF_FFFE),   # wraps: (-1)*2 = -2 = 0xFFFFFFFE
        (0x8000_0000, 2, 0),               # min_int * 2 wraps to 0
        (0xFFFF_FFFF, 0xFFFF_FFFF, 1),    # (-1)*(-1) wraps to 1 at 32 bits
        (100, 100, 10000),
    ])
    def test_mul_parity(self, a, b, expected):
        c = _concrete.mul(_cc(a), _cc(b), _SIZE)
        s = _symbolic.mul(_sc(a), _sc(b), _SIZE)
        assert c == expected & _MASK32, f"concrete wrong: {c:#010x}"
        _parity(c, s)


class TestShiftParity:
    @pytest.mark.parametrize("a,shift,expected_lsl,expected_lsr,expected_asr", [
        # (a, shift, expected_lsl, expected_lsr (logical), expected_asr (arith))
        (1,           3,  8,            0,             0),
        (0xFF,        4,  0xFF0,        0x0F,          0x0F),
        # Negative values: asr sign-extends, lsr zero-fills.
        # lsl(-1, 4) at 32 bits = 0xFFFFFFF0; lsr(-1,4) = 0x0FFFFFFF; asr(-1,4) = -1
        (_NEG1_U32,   4,  0xFFFF_FFF0,  0x0FFF_FFFF,  _NEG1_U32),
        # 0x80000000 << 1 wraps to 0; logical >>1 -> 0x40000000; arith >>1 -> 0xC0000000
        (0x8000_0000, 1,  0,            0x4000_0000,   0xC000_0000),
        (0,           0,  0,            0,             0),
        # 0xFF000000 << 8 wraps to 0; logical >>8 -> 0x00FF0000; arith >>8 -> 0xFFFF0000
        (0xFF00_0000, 8,  0,            0x00FF_0000,   0xFFFF_0000),
    ])
    def test_lsl_parity(self, a, shift, expected_lsl, expected_lsr, expected_asr):
        c = _concrete.shl(_cc(a), _cc(shift), _SIZE)
        s = _symbolic.shl(_sc(a), _sc(shift), _SIZE)
        assert c == expected_lsl & _MASK32, f"concrete lsl wrong: {c:#010x}"
        _parity(c, s)

    @pytest.mark.parametrize("a,shift,expected_lsl,expected_lsr,expected_asr", [
        (1,           3,  8,            0,             0),
        (0xFF,        4,  0xFF0,        0x0F,          0x0F),
        (_NEG1_U32,   4,  0xFFFF_FFF0,  0x0FFF_FFFF,  _NEG1_U32),
        (0x8000_0000, 1,  0,            0x4000_0000,   0xC000_0000),
        (0,           0,  0,            0,             0),
        (0xFF00_0000, 8,  0,            0x00FF_0000,   0xFFFF_0000),
    ])
    def test_lsr_parity(self, a, shift, expected_lsl, expected_lsr, expected_asr):
        c = _concrete.lshr(_cc(a), _cc(shift), _SIZE)
        s = _symbolic.lshr(_sc(a), _sc(shift), _SIZE)
        assert c == expected_lsr & _MASK32, f"concrete lsr wrong: {c:#010x}"
        _parity(c, s)

    @pytest.mark.parametrize("a,shift,expected_lsl,expected_lsr,expected_asr", [
        (1,           3,  8,            0,             0),
        (0xFF,        4,  0xFF0,        0x0F,          0x0F),
        (_NEG1_U32,   4,  0xFFFF_FFF0,  0x0FFF_FFFF,  _NEG1_U32),
        (0x8000_0000, 1,  0,            0x4000_0000,   0xC000_0000),
        (0,           0,  0,            0,             0),
        (0xFF00_0000, 8,  0,            0x00FF_0000,   0xFFFF_0000),
    ])
    def test_asr_parity(self, a, shift, expected_lsl, expected_lsr, expected_asr):
        c = _concrete.ashr(_cc(a), _cc(shift), _SIZE)
        s = _symbolic.ashr(_sc(a), _sc(shift), _SIZE)
        assert c == expected_asr & _MASK32, f"concrete asr wrong: {c:#010x}"
        _parity(c, s)

    def test_asr_vs_lsr_disagree_on_negative(self):
        """Core invariant: asr and lsr are NOT the same on a negative operand."""
        a, shift = _NEG1_U32, 4
        c_lsr = _concrete.lshr(_cc(a), _cc(shift), _SIZE)
        c_asr = _concrete.ashr(_cc(a), _cc(shift), _SIZE)
        assert c_lsr != c_asr, "asr and lsr should differ on a negative operand"
        assert c_asr == _NEG1_U32, "arithmetic right-shift of -1 stays -1"
        assert c_lsr == 0x0FFF_FFFF, "logical right-shift of -1 fills with zeros"


class TestDivuParity:
    @pytest.mark.parametrize("a,b,expected", [
        (10, 3, 3),
        (100, 7, 14),
        (0, 5, 0),
        (7, 7, 1),
        # Large unsigned dividend (would be negative if signed).
        (_NEG1_U32, 2, 0x7FFF_FFFF),  # 0xFFFFFFFF / 2 = 0x7FFFFFFF unsigned
        (_NEG10_U32, 3, 0x5555_5552),  # 0xFFFFFFF6 / 3 unsigned
    ])
    def test_divu_parity(self, a, b, expected):
        c = _concrete.divu(_cc(a), _cc(b), _SIZE)
        s = _symbolic.divu(_sc(a), _sc(b), _SIZE)
        assert c == expected & _MASK32, f"concrete wrong: {c:#010x} expected {expected:#010x}"
        _parity(c, s)


class TestDivsParity:
    """Signed division: both domains must truncate toward zero (C99)."""

    @pytest.mark.parametrize("a,b,expected_signed", [
        (10, 3, 3),
        (-10, 3, -3),
        (10, -3, -3),
        (-10, -3, 3),
        (7, 7, 1),
        (-7, 7, -1),
        (0, 5, 0),
        (-1, 1, -1),
    ])
    def test_divs_parity(self, a, b, expected_signed):
        # Feed as unsigned 32-bit to both domains.
        a_u = a & _MASK32
        b_u = b & _MASK32
        expected_u = expected_signed & _MASK32
        c = _concrete.divs(_cc(a_u), _cc(b_u), _SIZE)
        s = _symbolic.divs(_sc(a_u), _sc(b_u), _SIZE)
        assert c == expected_u, f"concrete divs wrong: {c:#010x}"
        _parity(c, s)

    def test_divs_concrete_symbolic_agree_neg10_div3(self):
        """Explicit spot-check: -10 / 3 == -3 in BOTH domains."""
        a_u = _NEG10_U32
        b_u = _cc(3)
        c = _concrete.divs(a_u, b_u, _SIZE)
        s = _symbolic.divs(_sc(a_u), _sc(b_u), _SIZE)
        assert c == _NEG3_U32, f"concrete: {c:#010x}"
        assert _sym_int(s) == _NEG3_U32, f"symbolic: {_sym_int(s):#010x}"
        _parity(c, s)


class TestModuParity:
    @pytest.mark.parametrize("a,b,expected", [
        (10, 3, 1),
        (100, 7, 2),
        (0, 5, 0),
        (7, 7, 0),
        (_NEG1_U32, 2, 1),             # 0xFFFFFFFF % 2 == 1 unsigned
    ])
    def test_modu_parity(self, a, b, expected):
        c = _concrete.modu(_cc(a), _cc(b), _SIZE)
        s = _symbolic.modu(_sc(a), _sc(b), _SIZE)
        assert c == expected & _MASK32, f"concrete wrong: {c:#010x}"
        _parity(c, s)


class TestModsParity:
    """Signed remainder (SRem): result takes the sign of the DIVIDEND (C99).

    This is the critical parity fix.  z3 BitVec ``%`` is SMod (sign of
    divisor); SymbolicDomain.mods now uses z3.SRem instead.
    """

    @pytest.mark.parametrize("a,b,expected_signed", [
        (10,   3,   1),   # positive dividend, positive divisor
        (-10,  3,  -1),   # negative dividend -> remainder is -1 (NOT 2)
        (10,  -3,   1),   # positive dividend, negative divisor -> remainder is +1
        (-10, -3,  -1),   # both negative -> remainder is -1
        (7,    7,   0),
        (-7,   7,   0),
        (0,    5,   0),
        (-1,   1,   0),
        (-1,   2,  -1),
    ])
    def test_mods_parity(self, a, b, expected_signed):
        a_u = a & _MASK32
        b_u = b & _MASK32
        expected_u = expected_signed & _MASK32
        c = _concrete.mods(_cc(a_u), _cc(b_u), _SIZE)
        s = _symbolic.mods(_sc(a_u), _sc(b_u), _SIZE)
        assert c == expected_u, (
            f"concrete mods({a}, {b}) == {c:#010x}, expected {expected_u:#010x}"
        )
        _parity(c, s)

    def test_mods_neg10_mod3_is_neg1(self):
        """Explicit C99 pin: -10 % 3 == -1 in both ConcreteDomain and SymbolicDomain."""
        c = _concrete.mods(_cc(_NEG10_U32), _cc(3), _SIZE)
        s = _symbolic.mods(_sc(_NEG10_U32), _sc(3), _SIZE)
        assert c == _NEG1_U32, f"ConcreteDomain: {c:#010x}"
        assert _sym_int(s) == _NEG1_U32, f"SymbolicDomain: {_sym_int(s):#010x}"

    def test_mods_not_smod(self):
        """Verify the fix: SMod (sign of divisor) would give 2; SRem gives -1."""
        # z3 SMod(-10, 3): (-10) = (-4)*3 + 2, sign of divisor (3>0) -> 2.
        # z3 SRem(-10, 3): (-10) = (-3)*3 + (-1), sign of dividend (<0) -> -1.
        a = z3.BitVecVal(_NEG10_U32, 32)
        b = z3.BitVecVal(3, 32)
        smod_result = z3.simplify(a % b).as_long()  # SMod
        srem_result = z3.simplify(z3.SRem(a, b)).as_long()  # SRem (our fix)
        assert smod_result == 2, f"Expected SMod result of 2, got {smod_result}"
        assert srem_result == _NEG1_U32, f"Expected SRem result of -1 (0xFFFFFFFF), got {srem_result:#010x}"
        # And SymbolicDomain must match SRem.
        s = _symbolic.mods(_sc(_NEG10_U32), _sc(3), _SIZE)
        assert _sym_int(s) == _NEG1_U32, (
            f"SymbolicDomain.mods returned {_sym_int(s):#010x}, expected {_NEG1_U32:#010x} (SRem)"
        )


class TestSextParity:
    """Sign extension: ConcreteDomain and SymbolicDomain must agree.

    Also covers the over-wide expr regression: sext of a value
    whose z3 expr is wider than from_size must produce exactly to_size*8
    bits, not something wider.
    """

    @pytest.mark.parametrize("val,from_size,to_size,expected", [
        (0xFF,         1, 4, 0xFFFF_FFFF),   # -1 at 8 bits -> -1 at 32 bits
        (0x7F,         1, 4, 0x0000_007F),   # +127 stays positive
        (0x80,         1, 4, 0xFFFF_FF80),   # -128 sign-extends
        (0x0000_FFFF,  2, 4, 0xFFFF_FFFF),  # -1 at 16 bits -> -1 at 32 bits
        (0x00007FFF,   2, 4, 0x0000_7FFF),  # +32767 stays positive
        (0,            1, 8, 0),             # 0 extends to 0
        (0xFF,         1, 8, 0xFFFF_FFFF_FFFF_FFFF),  # -1 at 8 bits -> -1 at 64 bits
    ])
    def test_sext_parity(self, val, from_size, to_size, expected):
        mask = (1 << (to_size * 8)) - 1
        c = _concrete.sext(_cc(val, from_size), from_size, to_size)
        s = _symbolic.sext(_sc(val, from_size), from_size, to_size)
        assert c == expected & mask, f"concrete sext wrong: {c:#x}"
        assert s.size == to_size, f"sext result size wrong: {s.size}"
        assert s.expr.size() == to_size * 8, (
            f"sext result expr width wrong: {s.expr.size()} bits"
        )
        assert _sym_int(s) & mask == expected & mask, (
            f"symbolic sext wrong: {_sym_int(s):#x}"
        )

    def test_sext_overwide_source_expr_produces_correct_result_width(self):
        """Regression: sext of a SymbolicValue whose expr is wider than from_size.

        This once produced an 88-bit result from sext(_,1,4) when the source
        expr was 64 bits wide (size/expr drift). The result must
        be exactly 32 bits and carry the correct sign-extended value.
        """
        # Manufacture an over-wide source: 64-bit expr, but declared as 1-byte.
        overwide_expr = z3.BitVecVal(0xDE_AD_BE_EF_CA_FE_BA_FF, 64)
        overwide_val = SymbolicValue(expr=overwide_expr, size=1)
        # sext from 1 byte to 4 bytes: low byte of overwide is 0xFF = -1 signed.
        result = _symbolic.sext(overwide_val, from_size=1, to_size=4)
        assert result.size == 4, f"Expected size=4, got {result.size}"
        assert result.expr.size() == 32, (
            f"Expected 32-bit expr, got {result.expr.size()} bits"
        )
        # 0xFF at 1 byte is -1 signed; sign-extended to 4 bytes = 0xFFFFFFFF.
        assert _sym_int(result) == _MASK32, (
            f"Expected 0xFFFFFFFF, got {_sym_int(result):#010x}"
        )

    def test_zext_overwide_source_expr_produces_correct_result_width(self):
        """Regression: zext of a SymbolicValue whose expr is wider than from_size."""
        overwide_expr = z3.BitVecVal(0xDE_AD_BE_EF_CA_FE_BA_FF, 64)
        overwide_val = SymbolicValue(expr=overwide_expr, size=1)
        # zext from 1 byte to 4 bytes: low byte is 0xFF, zero-extended = 0x000000FF.
        result = _symbolic.zext(overwide_val, from_size=1, to_size=4)
        assert result.size == 4, f"Expected size=4, got {result.size}"
        assert result.expr.size() == 32, (
            f"Expected 32-bit expr, got {result.expr.size()} bits"
        )
        assert _sym_int(result) == 0xFF, (
            f"Expected 0x000000FF, got {_sym_int(result):#010x}"
        )


class TestZextParity:
    @pytest.mark.parametrize("val,from_size,to_size,expected", [
        (0xFF,        1, 4, 0x0000_00FF),   # high bit set, but zero-extend: stays small
        (0x7F,        1, 4, 0x0000_007F),
        (0x80,        1, 4, 0x0000_0080),   # differs from sext(0x80, 1, 4)
        (0xFFFF,      2, 4, 0x0000_FFFF),
        (0,           1, 8, 0),
        (0xFF,        1, 8, 0x0000_00FF),   # zero-extends to small value, not -1
    ])
    def test_zext_parity(self, val, from_size, to_size, expected):
        mask = (1 << (to_size * 8)) - 1
        c = _concrete.zext(_cc(val, from_size), from_size, to_size)
        s = _symbolic.zext(_sc(val, from_size), from_size, to_size)
        assert c == expected & mask, f"concrete zext wrong: {c:#x}"
        assert s.size == to_size, f"zext result size wrong: {s.size}"
        assert s.expr.size() == to_size * 8, (
            f"zext result expr width wrong: {s.expr.size()} bits"
        )
        assert _sym_int(s) & mask == expected & mask

    def test_sext_vs_zext_differ_on_high_bit(self):
        """Core invariant: sext and zext disagree on 0xFF at 1 byte -> 4 bytes."""
        sext_r = _symbolic.sext(_sc(0xFF, 1), 1, 4)
        zext_r = _symbolic.zext(_sc(0xFF, 1), 1, 4)
        assert _sym_int(sext_r) == _MASK32, "sext(0xFF, 1, 4) should be 0xFFFFFFFF"
        assert _sym_int(zext_r) == 0xFF, "zext(0xFF, 1, 4) should be 0x000000FF"
        assert _sym_int(sext_r) != _sym_int(zext_r)
