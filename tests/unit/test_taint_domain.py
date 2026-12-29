"""Unit tests for `core.domain.taint.TaintDomain`.

These tests run without `binaryninja` installed. They cover:

* Constants & undef carry no labels.
* Every arithmetic / bitwise op-family unions operand labels.
* Comparisons collapse to 0/1 but still carry the union of labels.
* `is_true` keys on `.value` only.
* `join` unions labels regardless of value agreement; logs on disagreement.
* Memory round-trip (`value_to_bytes` → `bytes_to_value`) strips labels.
* `sext` / `zext` propagate labels through width conversions.
"""

from __future__ import annotations

import pytest

from ragnar_analysis_framework.core.domain.concrete import _mask
from ragnar_analysis_framework.core.domain.taint import (
    TaintDomain,
    TaintedValue,
    tainted,
    untainted,
)


@pytest.fixture
def d() -> TaintDomain:
    return TaintDomain()


class TestConstructorsAndLifting:
    def test_const_has_no_labels(self, d):
        v = d.const(0x42, 4)
        assert v == TaintedValue(value=0x42, labels=frozenset())

    def test_const_ptr_has_no_labels(self, d):
        v = d.const_ptr(0xDEAD_BEEF, 4)
        assert v.value == 0xDEAD_BEEF
        assert v.labels == frozenset()

    def test_undef_returns_zero_no_labels(self, d):
        assert d.undef(4) == TaintedValue(value=0, labels=frozenset())

    def test_const_masks_to_size(self, d):
        # The wrapped ConcreteDomain handles masking; verify it lands.
        assert d.const(0x1_0000_0000, 4) == TaintedValue(value=0, labels=frozenset())

    def test_tainted_helper_sets_labels(self):
        v = tainted(0x42, "argv")
        assert v.value == 0x42
        assert v.labels == frozenset({"argv"})

    def test_tainted_helper_multilabel(self):
        v = tainted(0x42, "argv", "env")
        assert v.labels == frozenset({"argv", "env"})

    def test_untainted_helper(self):
        v = untainted(0x42)
        assert v == TaintedValue(value=0x42, labels=frozenset())


class TestBinaryOpsPropagateLabels:
    def test_add_unions_labels_and_masks_value(self, d):
        a = tainted(0xFFFF_FFFE, "argv")
        b = tainted(3, "env")
        r = d.add(a, b, 4)
        assert r.value == 1  # wraps at 32-bit
        assert r.labels == frozenset({"argv", "env"})

    def test_sub_unions_labels(self, d):
        r = d.sub(tainted(5, "src"), tainted(2, "user"), 4)
        assert r.value == 3
        assert r.labels == frozenset({"src", "user"})

    def test_bitwise_family_propagates(self, d):
        a, b = tainted(0xFF, "a"), tainted(0x0F, "b")
        assert d.and_(a, b, 1).labels == frozenset({"a", "b"})
        assert d.or_(a, b, 1).labels == frozenset({"a", "b"})
        assert d.xor(a, b, 1).labels == frozenset({"a", "b"})

    def test_shift_family_propagates(self, d):
        a, b = tainted(1, "a"), tainted(3, "b")
        # Shift amount is a TaintedValue too; its label flows in.
        assert d.shl(a, b, 4).labels == frozenset({"a", "b"})
        assert d.lshr(a, b, 4).labels == frozenset({"a", "b"})
        assert d.ashr(a, b, 4).labels == frozenset({"a", "b"})

    def test_mul_div_mod_family_propagates(self, d):
        a, b = tainted(7, "a"), tainted(2, "b")
        for op in (d.mul, d.divu, d.divs, d.modu, d.mods):
            r = op(a, b, 4)
            assert r.labels == frozenset({"a", "b"}), f"{op.__name__} dropped labels"

    def test_one_untainted_operand_keeps_other_label(self, d):
        a = tainted(1, "argv")
        b = untainted(2)
        r = d.add(a, b, 4)
        assert r.value == 3
        assert r.labels == frozenset({"argv"})


class TestUnaryOpsPropagateLabels:
    def test_neg(self, d):
        r = d.neg(tainted(1, "argv"), 4)
        assert r.value == _mask(4)
        assert r.labels == frozenset({"argv"})

    def test_not_(self, d):
        r = d.not_(tainted(0, "argv"), 1)
        assert r.value == 0xFF
        assert r.labels == frozenset({"argv"})


class TestExtensionsPropagateLabels:
    def test_sext_keeps_labels(self, d):
        r = d.sext(tainted(0x80, "src"), from_size=1, to_size=4)
        assert r.value == 0xFFFF_FF80
        assert r.labels == frozenset({"src"})

    def test_zext_keeps_labels(self, d):
        r = d.zext(tainted(0xFF, "src"), from_size=1, to_size=4)
        assert r.value == 0xFF
        assert r.labels == frozenset({"src"})


class TestComparisons:
    def test_cmp_eq_returns_zero_one_with_unioned_labels(self, d):
        a = tainted(5, "a")
        b = tainted(5, "b")
        r = d.cmp_eq(a, b, 4)
        assert isinstance(r, TaintedValue)
        assert r.value == 1
        assert r.labels == frozenset({"a", "b"})

    def test_cmp_eq_false_path(self, d):
        r = d.cmp_eq(tainted(5, "a"), tainted(6, "b"), 4)
        assert r.value == 0
        assert r.labels == frozenset({"a", "b"})

    def test_signed_compares_respect_width(self, d):
        # 0xFFFF_FFFF at size=4 is -1 signed.
        a = tainted(0xFFFF_FFFF, "a")
        b = tainted(1, "b")
        assert d.cmp_slt(a, b, 4).value == 1
        assert d.cmp_ult(a, b, 4).value == 0  # unsigned: a is huge
        # And labels both ways.
        assert d.cmp_slt(a, b, 4).labels == frozenset({"a", "b"})
        assert d.cmp_ult(a, b, 4).labels == frozenset({"a", "b"})

    def test_all_compare_ops_carry_labels(self, d):
        a, b = tainted(1, "a"), tainted(2, "b")
        ops = (
            d.cmp_eq, d.cmp_ne,
            d.cmp_slt, d.cmp_sle, d.cmp_sgt, d.cmp_sge,
            d.cmp_ult, d.cmp_ule, d.cmp_ugt, d.cmp_uge,
        )
        for op in ops:
            r = op(a, b, 4)
            assert r.labels == frozenset({"a", "b"}), f"{op.__name__} dropped labels"
            assert r.value in (0, 1)


class TestIsTrue:
    def test_is_true_uses_value_only(self, d):
        # Labels must not influence the branch decision.
        assert d.is_true(tainted(0, "argv")) is False
        assert d.is_true(tainted(1, "argv")) is True
        assert d.is_true(untainted(0)) is False
        assert d.is_true(untainted(42)) is True


class TestJoin:
    def test_join_same_value_unions_labels(self, d):
        a = tainted(5, "argv")
        b = tainted(5, "env")
        r = d.join(a, b)
        assert r.value == 5
        assert r.labels == frozenset({"argv", "env"})

    def test_join_different_values_picks_a_unions_labels(self, d, capsys):
        a = tainted(1, "argv")
        b = tainted(2, "env")
        r = d.join(a, b)
        # Concrete-value merge is lossy; we pick a.value.
        assert r.value == 1
        # Labels merge losslessly — the whole point of taint.
        assert r.labels == frozenset({"argv", "env"})
        # And we logged a debug.
        captured = capsys.readouterr()
        assert "lossy concrete merge" in captured.err

    def test_join_empty_label_sets(self, d):
        r = d.join(untainted(7), untainted(7))
        assert r == TaintedValue(value=7, labels=frozenset())


class TestMemoryRoundTrip:
    def test_bytes_to_value_strips_taint(self, d):
        # Bytes loaded from memory carry no labels by construction —
        # see module docstring "Memory caveat".
        r = d.bytes_to_value(b"\xff", size=1)
        assert r == TaintedValue(value=0xFF, labels=frozenset())

    def test_value_to_bytes_then_back_loses_labels(self, d):
        v = tainted(0xDEAD_BEEF, "argv")
        data = d.value_to_bytes(v, 4)
        round_trip = d.bytes_to_value(data, 4)
        assert round_trip.value == 0xDEAD_BEEF
        # Caveat: labels lost on round-trip through bytes.
        assert round_trip.labels == frozenset()

    def test_value_to_bytes_masks_oversized_value(self, d):
        # Defensive masking against hand-built oversized values.
        v = TaintedValue(value=0x1_DEAD_BEEF, labels=frozenset({"x"}))
        data = d.value_to_bytes(v, 4)
        assert data == b"\xef\xbe\xad\xde"  # 0xDEADBEEF little-endian


class TestTryConcretize:
    def test_returns_concrete_component(self, d):
        # The concrete int drives the access; labels are irrelevant to
        # where memory lands.
        assert d.try_concretize(tainted(0x1000, "argv")) == 0x1000
        assert d.try_concretize(untainted(0x2000)) == 0x2000

    def test_never_returns_none(self, d):
        # A taint value always carries a concrete component.
        assert d.try_concretize(tainted(0, "x")) is not None

    def test_negative_address_masked_to_unsigned_pointer_width(self, d):
        # Raw-negative concrete component comes back as its unsigned
        # 64-bit form (TaintedValue carries no width — pointer-width
        # assumption matches ConcreteDomain). Labels don't affect this.
        assert d.try_concretize(tainted(-1, "argv")) == 0xFFFF_FFFF_FFFF_FFFF
        assert d.try_concretize(untainted(-0x1000)) == (-0x1000) & ((1 << 64) - 1)
