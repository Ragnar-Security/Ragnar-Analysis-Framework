"""Unit tests for `core.domain.concrete.ConcreteDomain`.

These tests run without `binaryninja` installed.
"""

from __future__ import annotations

import pytest

from ragnar_analysis_framework.core.domain.concrete import (
    ConcreteDomain,
    _mask,
    _signed,
)


@pytest.fixture
def d() -> ConcreteDomain:
    return ConcreteDomain()


class TestHelpers:
    def test_mask_byte_widths(self):
        assert _mask(1) == 0xFF
        assert _mask(2) == 0xFFFF
        assert _mask(4) == 0xFFFF_FFFF
        assert _mask(8) == 0xFFFF_FFFF_FFFF_FFFF

    def test_mask_zero_and_negative_yield_zero(self):
        assert _mask(0) == 0
        assert _mask(-1) == 0

    def test_signed_positive(self):
        assert _signed(0x7F, 1) == 127
        assert _signed(0x0001, 2) == 1
        assert _signed(0x7FFF_FFFF, 4) == 2**31 - 1

    def test_signed_negative(self):
        assert _signed(0xFF, 1) == -1
        assert _signed(0x80, 1) == -128
        assert _signed(0xFFFF_FFFF, 4) == -1
        assert _signed(0x8000_0000, 4) == -(2**31)


class TestConstAndUndef:
    def test_const_masks_to_size(self, d):
        assert d.const(0x1_0000_0000, 4) == 0  # truncates to 32-bit
        assert d.const(0xFF, 1) == 0xFF
        assert d.const(0x100, 1) == 0  # wrap

    def test_const_ptr_same_masking(self, d):
        assert d.const_ptr(0xDEAD_BEEF, 4) == 0xDEAD_BEEF
        assert d.const_ptr(0x1_DEAD_BEEF, 4) == 0xDEAD_BEEF

    def test_undef_returns_zero(self, d):
        # Matches today's emulator's "uninitialized = 0" semantics.
        assert d.undef(1) == 0
        assert d.undef(8) == 0


class TestArithmeticWrapAround:
    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_add_wraps(self, d, size):
        mask = _mask(size)
        assert d.add(mask, 1, size) == 0
        assert d.add(mask, mask, size) == (mask - 1) & mask

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_sub_underflow_wraps(self, d, size):
        mask = _mask(size)
        assert d.sub(0, 1, size) == mask
        assert d.sub(1, 2, size) == mask

    def test_and_or_xor(self, d):
        assert d.and_(0xF0, 0x0F, 1) == 0x00
        assert d.and_(0xFF, 0xAA, 1) == 0xAA
        assert d.or_(0xF0, 0x0F, 1) == 0xFF
        assert d.xor(0xFF, 0xAA, 1) == 0x55

    def test_arithmetic_results_masked_to_size(self, d):
        # 0xFFFF + 0xFFFF in size=2 wraps; in size=4 doesn't.
        assert d.add(0xFFFF, 0xFFFF, 2) == 0xFFFE
        assert d.add(0xFFFF, 0xFFFF, 4) == 0x1_FFFE


class TestComparisons:
    def test_eq_ne(self, d):
        assert d.cmp_eq(5, 5, size=4) is True
        assert d.cmp_eq(5, 6, size=4) is False
        assert d.cmp_ne(5, 6, size=4) is True
        assert d.cmp_ne(5, 5, size=4) is False

    def test_unsigned_compares_straddling_sign_bit(self, d):
        # 0xFFFF_FFFF (unsigned: large) vs 1 (small)
        big = 0xFFFF_FFFF
        assert d.cmp_ult(1, big, size=4) is True
        assert d.cmp_ugt(big, 1, size=4) is True
        assert d.cmp_ule(big, big, size=4) is True
        assert d.cmp_uge(big, big, size=4) is True

    def test_signed_compares_treat_high_bit_as_negative(self, d):
        # 0xFFFF_FFFF as signed-32 is -1; as unsigned is huge.
        neg_one_u32 = 0xFFFF_FFFF
        # signed: -1 < 1
        assert d.cmp_slt(neg_one_u32, 1, size=4) is True
        assert d.cmp_sgt(1, neg_one_u32, size=4) is True
        # unsigned flips:
        assert d.cmp_ult(neg_one_u32, 1, size=4) is False
        assert d.cmp_ugt(neg_one_u32, 1, size=4) is True

    def test_signed_compare_edges(self, d):
        # 0x80 in 1-byte signed is -128, the most-negative.
        most_neg_u8 = 0x80
        # any positive 8-bit value > -128
        assert d.cmp_sgt(0x7F, most_neg_u8, size=1) is True
        assert d.cmp_sle(most_neg_u8, 0x7F, size=1) is True
        assert d.cmp_sge(0x7F, most_neg_u8, size=1) is True

    def test_signed_compare_is_width_sound(self, d):
        # 0x80 at 1-byte signed = -128, at 4-byte signed = +128.
        # Same int, different width → different signed meaning.
        assert d.cmp_sgt(0x80, 0x7F, size=1) is False  # -128 > 127 ? no
        assert d.cmp_sgt(0x80, 0x7F, size=4) is True  # +128 > 127 ? yes
        assert d.cmp_slt(0x80, 0x7F, size=1) is True
        assert d.cmp_slt(0x80, 0x7F, size=4) is False

    def test_unsigned_compare_masks_to_width(self, d):
        # 0x1_0000_0001 at size=4 is 1; at size=8 is 4_294_967_297.
        big_at_8 = 0x1_0000_0001
        # Same raw int, different sizes → different unsigned comparison.
        assert d.cmp_ugt(big_at_8, 2, size=4) is False  # masked to 1
        assert d.cmp_ugt(big_at_8, 2, size=8) is True


class TestShifts:
    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_shl_masks_to_size(self, d, size):
        # Shifting 1 left by (size*8 - 1) hits the sign bit and stays in range.
        bits = size * 8
        assert d.shl(1, bits - 1, size) == 1 << (bits - 1)
        # Shifting past the top wraps to zero at this width.
        assert d.shl(1, bits, size) == 0

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_lshr_is_zero_fill(self, d, size):
        # All-ones >> 1 at `size` = top bit cleared.
        all_ones = _mask(size)
        assert d.lshr(all_ones, 1, size) == all_ones >> 1
        # Sign bit at the top doesn't propagate (vs. ashr).
        sign_bit_only = 1 << (size * 8 - 1)
        assert d.lshr(sign_bit_only, 1, size) == sign_bit_only >> 1

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_ashr_sign_extends(self, d, size):
        # Top-bit-set value should arithmetic-shift to all-ones eventually.
        sign_bit_only = 1 << (size * 8 - 1)
        # After 1 ashr, the top two bits are set.
        result = d.ashr(sign_bit_only, 1, size)
        # Compute expected: signed value is -2**(bits-1); >> 1 in C floors
        # toward -inf for negatives, giving -2**(bits-2); masked → top
        # two bits set.
        bits = size * 8
        expected = ((-(1 << (bits - 1))) >> 1) & _mask(size)
        assert result == expected

    def test_ashr_positive_unchanged_sign(self, d):
        # Positive operand: arithmetic and logical shift agree.
        assert d.ashr(0x40, 1, 1) == 0x20
        assert d.lshr(0x40, 1, 1) == 0x20


class TestMulDivMod:
    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_mul_wraps(self, d, size):
        mask = _mask(size)
        assert d.mul(mask, 2, size) == (mask * 2) & mask
        assert d.mul(0, 12345, size) == 0

    def test_divu_truncates(self, d):
        assert d.divu(7, 2, 4) == 3
        assert d.divu(0xFFFF_FFFF, 2, 4) == 0x7FFF_FFFF

    def test_divs_truncates_toward_zero(self, d):
        # -7 / 2 in C99 = -3 (not -4 as Python's `//` would give).
        neg7_u32 = (-7) & _mask(4)
        assert _signed(d.divs(neg7_u32, 2, 4), 4) == -3
        # 7 / -2 = -3
        neg2_u32 = (-2) & _mask(4)
        assert _signed(d.divs(7, neg2_u32, 4), 4) == -3
        # -7 / -2 = 3
        assert _signed(d.divs(neg7_u32, neg2_u32, 4), 4) == 3

    def test_modu(self, d):
        assert d.modu(7, 3, 4) == 1
        assert d.modu(0xFFFF_FFFF, 16, 4) == 0xFFFF_FFFF % 16

    def test_mods_takes_sign_of_dividend(self, d):
        # -7 % 2 in C99 = -1 (sign of dividend).
        neg7 = (-7) & _mask(4)
        assert _signed(d.mods(neg7, 2, 4), 4) == -1
        # 7 % -2 in C99 = 1 (sign of dividend).
        neg2 = (-2) & _mask(4)
        assert _signed(d.mods(7, neg2, 4), 4) == 1
        # -7 % -2 = -1
        assert _signed(d.mods(neg7, neg2, 4), 4) == -1

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_zero_divisor_returns_undef(self, d, size):
        assert d.divu(1, 0, size) == d.undef(size)
        assert d.divs(1, 0, size) == d.undef(size)
        assert d.modu(1, 0, size) == d.undef(size)
        assert d.mods(1, 0, size) == d.undef(size)


class TestNegNot:
    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_neg(self, d, size):
        mask = _mask(size)
        assert d.neg(1, size) == mask  # -1 = all ones
        assert d.neg(0, size) == 0
        # Negating the most-negative is itself (overflow wraps).
        most_neg = 1 << (size * 8 - 1)
        assert d.neg(most_neg, size) == most_neg

    @pytest.mark.parametrize("size", [1, 2, 4, 8])
    def test_not_(self, d, size):
        mask = _mask(size)
        assert d.not_(0, size) == mask
        assert d.not_(mask, size) == 0
        assert d.not_(0xAA, 1) == 0x55


class TestExtensions:
    def test_sext_negative_across_boundary(self, d):
        # 0x80 in 1 byte is -128; sign-extend to 4 bytes is 0xFFFF_FF80.
        assert d.sext(0x80, from_size=1, to_size=4) == 0xFFFF_FF80
        # 0x8000_0000 in 4 bytes is INT32_MIN; extend to 8 bytes.
        assert d.sext(0x8000_0000, from_size=4, to_size=8) == 0xFFFF_FFFF_8000_0000

    def test_sext_positive_unchanged(self, d):
        # High bit clear → sext == zext.
        assert d.sext(0x7F, from_size=1, to_size=4) == 0x7F
        assert d.sext(0x1234, from_size=2, to_size=8) == 0x1234

    def test_zext_truncates_then_extends(self, d):
        # zext masks the source down to `from_size` first.
        assert d.zext(0xFF, from_size=1, to_size=4) == 0xFF
        assert d.zext(0x1_FFFF, from_size=2, to_size=4) == 0xFFFF  # high bit dropped

    def test_zext_same_width_is_mask(self, d):
        assert d.zext(0xFFFF, from_size=2, to_size=2) == 0xFFFF


class TestBytesRoundTrip:
    @pytest.mark.parametrize(
        "value,size",
        [
            (0xAA, 1),
            (0x1234, 2),
            (0xDEAD_BEEF, 4),
            (0x0123_4567_89AB_CDEF, 8),
        ],
    )
    def test_value_to_bytes_and_back(self, d, value, size):
        data = d.value_to_bytes(value, size)
        assert len(data) == size
        assert d.bytes_to_value(data, size) == value

    def test_little_endian(self, d):
        # Sanity: LE means least-significant byte first.
        assert d.value_to_bytes(0x1234, 2) == b"\x34\x12"


class TestIsTrueAndJoin:
    def test_is_true(self, d):
        assert d.is_true(0) is False
        assert d.is_true(1) is True
        assert d.is_true(42) is True
        assert d.is_true(-1) is True  # nonzero

    def test_join_equal_returns_value(self, d):
        assert d.join(7, 7) == 7

    def test_join_unequal_logs_and_returns_first(self, d, capsys):
        # Without BN, the warning routes to stderr.
        result = d.join(1, 2)
        assert result == 1
        captured = capsys.readouterr()
        assert "lossy merge" in captured.err


class TestTryConcretize:
    def test_returns_int_unchanged(self, d):
        # ConcreteDomain V is int; the address always resolves.
        assert d.try_concretize(0x1000) == 0x1000
        assert d.try_concretize(0) == 0

    def test_bool_coerced_through_int(self, d):
        # bool is an int subclass; coerced to a plain int.
        assert d.try_concretize(True) == 1
        assert d.try_concretize(False) == 0

    def test_never_returns_none(self, d):
        # Concrete addresses always concretize — never the None
        # (genuinely-symbolic) signal.
        assert d.try_concretize(0) is not None

    def test_negative_address_masked_to_unsigned_pointer_width(self, d):
        # A raw-negative address must come back as its unsigned 64-bit
        # form so it indexes `State.memory` at the same key an unsigned
        # int would. -1 -> 0xFFFF_FFFF_FFFF_FFFF, not a Python -1.
        assert d.try_concretize(-1) == 0xFFFF_FFFF_FFFF_FFFF
        assert d.try_concretize(-0x1000) == (-0x1000) & ((1 << 64) - 1)
