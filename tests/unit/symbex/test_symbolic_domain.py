"""Unit tests for `core.domain.symbolic.SymbolicDomain`.

The whole file is gated on z3 being installed: we use
`pytest.importorskip("z3")` at the top so a venv without the symbex
extra reports a clean skip rather than a hard collection error.

A separate test class (`TestImportErrorWithoutZ3`) deliberately
monkeypatches `_z3` to simulate a missing install — that test runs
even when z3 *is* present, since it doesn't actually need the solver.

Coverage:

* Constants & undef produce well-typed z3 BitVecs with the expected
  widths; `undef` advances its per-instance counter so two calls yield
  distinct symbolic variables.
* Arithmetic / bitwise / shifts simplify to the expected concrete
  values via `z3.simplify` (this is how we assert without a full
  solver call).
* `ashr` propagates sign on negative dividends, distinguishing it from
  `lshr` (zero-fill).
* Signed compares (`SLT`, ...) and unsigned compares (`ULT`, ...) give
  the *opposite* answers for `0xFFFF_FFFF` vs `0` at size 4 — the
  textbook signed-vs-unsigned discriminator.
* `is_true` always returns `None` (the symbex driver's fork signal).
* `join` is the placeholder "return a" with a warning; covered.
* `bytes_to_value` lifts concrete bytes; `value_to_bytes` raises on a
  truly-symbolic expression and works on a concrete one.
* `sext`/`zext` from 1->4 bytes: 0xFF sign-extends to 0xFFFF_FF80
  (well, 0xFFFF_FFFF) and zero-extends to 0x0000_00FF.
"""

from __future__ import annotations

import pytest

# Skip the whole file if z3 isn't installed in this venv. The
# `TestImportErrorWithoutZ3` class below tests the error path
# explicitly via monkeypatch; everything else needs the real z3.
z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
)


@pytest.fixture
def d() -> SymbolicDomain:
    return SymbolicDomain()


def _simplify_to_int(value: SymbolicValue) -> int:
    """Simplify a SymbolicValue's expression and pull out its concrete int.

    Asserts that the simplified form is a BitVecVal — if it isn't, the
    test was wrong to expect a concrete answer.
    """
    simplified = z3.simplify(value.expr)
    assert z3.is_bv_value(simplified), f"expected concrete, got {simplified!r}"
    return simplified.as_long()


class TestConstants:
    def test_const_produces_bitvecval_of_right_width(self, d):
        v = d.const(0x42, 4)
        assert isinstance(v, SymbolicValue)
        assert v.size == 4
        assert z3.is_bv_value(v.expr)
        assert v.expr.size() == 32  # bits
        assert v.expr.as_long() == 0x42

    def test_const_ptr_same_shape_as_const(self, d):
        v = d.const_ptr(0xDEAD_BEEF, 8)
        assert v.size == 8
        assert v.expr.size() == 64
        assert v.expr.as_long() == 0xDEAD_BEEF

    def test_undef_produces_fresh_symbolic_bitvec(self, d):
        v = d.undef(4)
        assert isinstance(v, SymbolicValue)
        assert v.size == 4
        assert v.expr.size() == 32
        # Not a value — a free BitVec variable.
        assert not z3.is_bv_value(v.expr)

    def test_undef_counter_advances_for_freshness(self, d):
        a = d.undef(4)
        b = d.undef(4)
        # Two undefs must be DIFFERENT z3 variables (different names).
        # `eq` returns True only for structurally identical exprs.
        assert not z3.eq(a.expr, b.expr)

    def test_undef_counter_per_instance(self):
        # Two domain instances each start at 0 — counter is per-instance
        # so forked symbex states don't bleed counters into each other.
        d1, d2 = SymbolicDomain(), SymbolicDomain()
        a = d1.undef(4)
        b = d2.undef(4)
        # Names are the same shape (`undef_0`) — by construction.
        # The point of the test is just that construction succeeds and
        # they're each the first undef of their respective domains.
        assert str(a.expr) == str(b.expr) == "undef_0"


class TestArithmetic:
    def test_add_concrete_simplifies(self, d):
        r = d.add(d.const(2, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 5
        assert r.size == 4

    def test_sub_concrete_simplifies(self, d):
        r = d.sub(d.const(10, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 7

    def test_mul_concrete_simplifies(self, d):
        r = d.mul(d.const(6, 4), d.const(7, 4), 4)
        assert _simplify_to_int(r) == 42

    def test_add_wraps_at_width(self, d):
        # 0xFFFFFFFE + 3 at width 4 wraps to 1.
        r = d.add(d.const(0xFFFF_FFFE, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 1

    def test_divu(self, d):
        r = d.divu(d.const(10, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 3

    def test_divs_negative(self, d):
        # -10 / 3 in two's-complement signed-truncated division -> -3
        # 0xFFFF_FFF6 is -10 at width 4.
        r = d.divs(d.const(0xFFFF_FFF6, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 0xFFFF_FFFD  # -3 as u32

    def test_modu(self, d):
        r = d.modu(d.const(10, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 1


class TestBitwise:
    def test_and(self, d):
        r = d.and_(d.const(0xFF, 1), d.const(0x0F, 1), 1)
        assert _simplify_to_int(r) == 0x0F

    def test_or(self, d):
        r = d.or_(d.const(0xF0, 1), d.const(0x0F, 1), 1)
        assert _simplify_to_int(r) == 0xFF

    def test_xor(self, d):
        r = d.xor(d.const(0xFF, 1), d.const(0x0F, 1), 1)
        assert _simplify_to_int(r) == 0xF0

    def test_not(self, d):
        r = d.not_(d.const(0, 1), 1)
        assert _simplify_to_int(r) == 0xFF

    def test_neg(self, d):
        r = d.neg(d.const(1, 4), 4)
        assert _simplify_to_int(r) == 0xFFFF_FFFF  # -1 as u32


class TestShifts:
    def test_shl(self, d):
        r = d.shl(d.const(1, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 8

    def test_lshr_zero_fill(self, d):
        # 0xFFFF_FFFF >> 4 (logical) == 0x0FFF_FFFF
        r = d.lshr(d.const(0xFFFF_FFFF, 4), d.const(4, 4), 4)
        assert _simplify_to_int(r) == 0x0FFF_FFFF

    def test_ashr_sign_extending(self, d):
        # -1 >>> 3 (arithmetic) == -1 (sign-extends, not 0x1FFF_FFFF)
        r = d.ashr(d.const(0xFFFF_FFFF, 4), d.const(3, 4), 4)
        assert _simplify_to_int(r) == 0xFFFF_FFFF

    def test_ashr_positive_just_zero_fills(self, d):
        # Positive operand: arithmetic and logical agree.
        r = d.ashr(d.const(0x80, 1), d.const(1, 1), 1)
        # 0x80 at size 1 has top bit set -> ashr sign-extends -> 0xC0
        assert _simplify_to_int(r) == 0xC0
        r2 = d.lshr(d.const(0x80, 1), d.const(1, 1), 1)
        assert _simplify_to_int(r2) == 0x40

    def test_ashr_vs_lshr_distinguishable_at_4byte(self, d):
        # Sanity: at width 4, ashr on 0xFFFF_FFFF stays -1; lshr clears top.
        ashr_r = d.ashr(d.const(0xFFFF_FFFF, 4), d.const(8, 4), 4)
        lshr_r = d.lshr(d.const(0xFFFF_FFFF, 4), d.const(8, 4), 4)
        assert _simplify_to_int(ashr_r) == 0xFFFF_FFFF
        assert _simplify_to_int(lshr_r) == 0x00FF_FFFF


class TestComparisons:
    def test_cmp_eq_simplifies_to_one_when_equal(self, d):
        r = d.cmp_eq(d.const(5, 4), d.const(5, 4), 4)
        assert r.size == 1
        assert _simplify_to_int(r) == 1

    def test_cmp_eq_simplifies_to_zero_when_not_equal(self, d):
        r = d.cmp_eq(d.const(5, 4), d.const(6, 4), 4)
        assert _simplify_to_int(r) == 0

    def test_cmp_ne(self, d):
        assert _simplify_to_int(d.cmp_ne(d.const(5, 4), d.const(5, 4), 4)) == 0
        assert _simplify_to_int(d.cmp_ne(d.const(5, 4), d.const(6, 4), 4)) == 1

    def test_signed_vs_unsigned_disagree_on_negative(self, d):
        # 0xFFFF_FFFF at size 4 is -1 signed; signed: -1 < 0 is True.
        a = d.const(0xFFFF_FFFF, 4)
        b = d.const(0, 4)
        assert _simplify_to_int(d.cmp_slt(a, b, 4)) == 1  # signed
        assert _simplify_to_int(d.cmp_ult(a, b, 4)) == 0  # unsigned (huge)

    def test_signed_compare_family(self, d):
        a = d.const(0xFFFF_FFFF, 4)  # -1
        b = d.const(0, 4)
        assert _simplify_to_int(d.cmp_slt(a, b, 4)) == 1
        assert _simplify_to_int(d.cmp_sle(a, b, 4)) == 1
        assert _simplify_to_int(d.cmp_sgt(a, b, 4)) == 0
        assert _simplify_to_int(d.cmp_sge(a, b, 4)) == 0
        # Equal case: a == a
        assert _simplify_to_int(d.cmp_sle(a, a, 4)) == 1
        assert _simplify_to_int(d.cmp_sge(a, a, 4)) == 1

    def test_unsigned_compare_family(self, d):
        a = d.const(0xFFFF_FFFF, 4)
        b = d.const(0, 4)
        assert _simplify_to_int(d.cmp_ult(a, b, 4)) == 0
        assert _simplify_to_int(d.cmp_ule(a, b, 4)) == 0
        assert _simplify_to_int(d.cmp_ugt(a, b, 4)) == 1
        assert _simplify_to_int(d.cmp_uge(a, b, 4)) == 1

    def test_compare_result_is_size_one(self, d):
        # Documented invariant: compare always returns size=1.
        for op_name in (
            "cmp_eq",
            "cmp_ne",
            "cmp_slt",
            "cmp_sle",
            "cmp_sgt",
            "cmp_sge",
            "cmp_ult",
            "cmp_ule",
            "cmp_ugt",
            "cmp_uge",
        ):
            op = getattr(d, op_name)
            r = op(d.const(1, 4), d.const(2, 4), 4)
            assert r.size == 1, f"{op_name} returned size={r.size}"


class TestIsTrue:
    def test_is_true_always_none_for_concrete_bitvec(self, d):
        # Even a definitively-true expression: domain doesn't decide.
        # The engine is responsible for forking on `None`.
        assert d.is_true(d.const(1, 1)) is None
        assert d.is_true(d.const(0, 1)) is None

    def test_is_true_none_for_symbolic(self, d):
        v = d.undef(4)
        assert d.is_true(v) is None


class TestJoin:
    def test_join_returns_a_with_warning(self, d, capsys):
        a = d.const(1, 4)
        b = d.const(2, 4)
        r = d.join(a, b)
        # We return `a` unchanged today; a later version may refine this.
        assert r is a
        captured = capsys.readouterr()
        assert "SymbolicDomain.join" in captured.err
        assert "lossy merge" in captured.err


class TestWidthConversions:
    def test_sext_one_to_four_negative(self, d):
        # 0xFF at size 1 is -1 signed; sext to size 4 -> 0xFFFF_FFFF.
        v = d.sext(d.const(0xFF, 1), from_size=1, to_size=4)
        assert v.size == 4
        assert _simplify_to_int(v) == 0xFFFF_FFFF

    def test_sext_positive_byte(self, d):
        v = d.sext(d.const(0x7F, 1), from_size=1, to_size=4)
        assert _simplify_to_int(v) == 0x0000_007F

    def test_zext_one_to_four(self, d):
        # 0xFF at size 1, zero-extended to 4 bytes -> 0x0000_00FF.
        v = d.zext(d.const(0xFF, 1), from_size=1, to_size=4)
        assert v.size == 4
        assert _simplify_to_int(v) == 0x0000_00FF


class TestMemoryRoundTrip:
    def test_bytes_to_value_lifts_to_concrete_bitvecval(self, d):
        v = d.bytes_to_value(b"\x42\x00\x00\x00", 4)
        assert v.size == 4
        assert _simplify_to_int(v) == 0x42

    def test_value_to_bytes_concrete_roundtrip(self, d):
        v = d.const(0xDEAD_BEEF, 4)
        data = d.value_to_bytes(v, 4)
        assert data == b"\xef\xbe\xad\xde"

    def test_value_to_bytes_raises_on_symbolic(self, d):
        v = d.undef(4)
        with pytest.raises(NotImplementedError, match="PagedSymbolicMemory"):
            d.value_to_bytes(v, 4)

    def test_value_to_bytes_on_expression_that_simplifies_to_concrete(self, d):
        # add of two consts simplifies to a concrete BitVecVal — should
        # round-trip cleanly via the simplify check in value_to_bytes.
        v = d.add(d.const(0x10, 4), d.const(0x20, 4), 4)
        data = d.value_to_bytes(v, 4)
        assert data == b"\x30\x00\x00\x00"


class TestWidthCoercion:
    def test_width_mismatch_zero_extends_narrower(self, d):
        a = d.const(1, 1)  # 8-bit
        b = d.const(1, 4)  # 32-bit
        r = d.add(a, b, 4)
        # The 8-bit was zero-extended to 32 bits, then added: 1 + 1 = 2.
        assert _simplify_to_int(r) == 2

    def test_narrow_operands_are_computed_at_the_result_width(self, d):
        # Arm `movt`: BN gives the constant 2 bytes and the shift 4 bytes.
        r = d.shl(d.const(0x1000, 2), d.const(16, 1), 4)
        assert (r.expr.size(), _simplify_to_int(r)) == (32, 0x1000_0000)

    @pytest.mark.parametrize(("op", "expected"), [("shl", 0), ("lshr", 0), ("ashr", 0xFF)])
    def test_wide_shift_count_is_not_truncated(self, d, op, expected):
        # 0x100 has a zero low byte, but it is still larger than the value.
        r = getattr(d, op)(d.const(0x80, 1), d.const(0x100, 4), 1)
        assert _simplify_to_int(r) == expected


class TestMixedWidthComparison:
    """Regression for the mixed-width symbolic-compare z3 sort crash.

    Real MLIL feeds compares operands whose z3 expression widths differ
    (e.g. a 64-bit register expr compared against a 32-bit `0`). Before
    the fix the cmp_* ops built their predicate from raw `.expr` and z3
    raised `Sorts (_ BitVec 32) and (_ BitVec 64) are incompatible`.

    The fix routes every cmp_* through `_fit`, which keys off the
    *actual* z3 expr width (not the carried `.size`, which can drift).
    Signed compares sign-extend the narrower operand; unsigned / eq / ne
    zero-extend.
    """

    def test_mixed_width_unsigned_compare_builds_valid_predicate(self, d):
        # 64-bit operand vs 32-bit operand. ZeroExt is correct for an
        # unsigned compare. 5 (u32) < 10 (u64) -> True. No z3 sort crash.
        a = d.const(10, 8)  # 64-bit
        b = d.const(5, 4)   # 32-bit
        # a > b unsigned -> 1; symmetric ult the other way -> 0.
        assert _simplify_to_int(d.cmp_ugt(a, b, 8)) == 1
        assert _simplify_to_int(d.cmp_ult(a, b, 8)) == 0
        # eq/ne also coerce (they default to zero-extend, fine for these).
        assert _simplify_to_int(d.cmp_ne(a, b, 8)) == 1
        assert _simplify_to_int(d.cmp_eq(a, b, 8)) == 0

    def test_mixed_width_result_has_its_declared_size(self, d):
        # A 4-byte `and_` of 8-byte operands gives a 4-byte expression, so a
        # later compare with a 4-byte constant has matching sorts.
        wide = d.and_(d.undef(8), d.const(0x8000_0000, 8), 4)
        assert (wide.size, wide.expr.size()) == (4, 32)
        zero = d.const(0, 4)           # 32-bit expr
        # Must not raise; builds a valid predicate.
        r = d.cmp_ne(wide, zero, 4)
        assert r.size == 1

    def test_mixed_width_signed_compare_negative_narrow_uses_signext(self, d):
        # The signedness pin. A 32-bit -1 (0xFFFF_FFFF) compared signed
        # against a 64-bit 0. SignExt -> still -1 at 64 bits -> -1 < 0
        # True. A ZeroExt bug would make it 0x0000_0000_FFFF_FFFF (large
        # positive) -> -1 < 0 would come back False.
        neg = d.const(0xFFFF_FFFF, 4)  # -1 as i32, 32-bit expr
        zero = d.const(0, 8)           # 64-bit expr
        assert _simplify_to_int(d.cmp_slt(neg, zero, 8)) == 1   # -1 < 0
        assert _simplify_to_int(d.cmp_sle(neg, zero, 8)) == 1
        assert _simplify_to_int(d.cmp_sgt(neg, zero, 8)) == 0
        assert _simplify_to_int(d.cmp_sge(neg, zero, 8)) == 0
        # And the symmetric orientation (narrow operand on the right).
        assert _simplify_to_int(d.cmp_sgt(zero, neg, 8)) == 1   # 0 > -1

    def test_mixed_width_signed_would_flip_under_zeroext(self, d):
        # Tightest pin on SignExt: if the narrower negative operand were
        # ZeroExt'd, the unsigned-large value would make `neg < 0` False.
        # SignExt keeps it negative so the result is True. This asserts
        # specifically the value a ZeroExt regression would corrupt.
        neg = d.const(0x8000_0000, 4)  # i32 min (most-negative), 32-bit
        zero = d.const(0, 8)           # 64-bit
        # i32 min is negative -> signed-less-than 0 is True.
        assert _simplify_to_int(d.cmp_slt(neg, zero, 8)) == 1

    def test_equal_width_compare_unchanged(self, d):
        # Equal-width path must not extend; existing semantics preserved.
        a = d.const(0xFFFF_FFFF, 4)  # -1
        b = d.const(0, 4)
        assert _simplify_to_int(d.cmp_slt(a, b, 4)) == 1   # signed
        assert _simplify_to_int(d.cmp_ult(a, b, 4)) == 0   # unsigned


# ----------------------------------------------------------------------
# Import-error path — runs even when z3 IS installed, by monkeypatching
# the lazy importer to simulate a missing install.
# ----------------------------------------------------------------------
class TestImportErrorWithoutZ3:
    def test_method_call_without_z3_raises_clear_message(self, monkeypatch):
        from ragnar_analysis_framework.symbex.domain import symbolic as sym_mod

        def fake_z3():
            raise ImportError(
                "SymbolicDomain requires z3-solver. Install with: "
                "`uv sync --extra symbex`"
            )

        monkeypatch.setattr(sym_mod, "_z3", fake_z3)
        d = sym_mod.SymbolicDomain()
        with pytest.raises(ImportError, match="uv sync --extra symbex"):
            d.const(0x42, 4)

    def test_construction_does_not_require_z3(self, monkeypatch):
        # The constructor must not call _z3() — only method invocations do.
        from ragnar_analysis_framework.symbex.domain import symbolic as sym_mod

        called = {"count": 0}

        def fake_z3():
            called["count"] += 1
            raise ImportError("nope")

        monkeypatch.setattr(sym_mod, "_z3", fake_z3)
        sym_mod.SymbolicDomain()  # must succeed
        assert called["count"] == 0


class TestTryConcretize:
    """Address concretization for the memory store/load path.

    A concrete-symbolic address (e.g. a seeded `rsp` minus a constant
    offset, which folds to a BitVecVal under `z3.simplify`) must return
    its int; a genuinely-symbolic address must return None so the
    store/load visitors can degrade gracefully instead of crashing.
    """

    def test_concrete_bitvecval_returns_int(self, d):
        # A bare concrete constant folds trivially.
        assert d.try_concretize(d.const(0x1000, 8)) == 0x1000

    def test_concrete_expression_folds_to_int(self, d):
        # Mimics a stack address: const(rsp) - const(offset) simplifies
        # to a concrete BitVecVal, so try_concretize resolves it.
        rsp = d.const(0x7FFF_FFFF_F000, 8)
        offset = d.const(0x18, 8)
        addr = d.sub(rsp, offset, 8)
        assert d.try_concretize(addr) == 0x7FFF_FFFF_EFE8

    def test_genuinely_symbolic_returns_none(self, d):
        # A free symbolic variable cannot be concretized.
        sym = d.undef(8)
        assert d.try_concretize(sym) is None

    def test_symbolic_plus_const_still_symbolic(self, d):
        # base + symbolic_index stays symbolic -> None.
        base = d.const(0x4000, 8)
        idx = d.undef(8)
        addr = d.add(base, idx, 8)
        assert d.try_concretize(addr) is None
