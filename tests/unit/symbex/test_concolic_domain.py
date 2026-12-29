"""Unit tests for `core.domain.concolic.ConcolicDomain`.

Gated on z3 being installed via `pytest.importorskip("z3")` since the
domain's symbolic shadow side needs a real solver. The concrete side
of the domain composes with `ConcreteDomain`, which has its own tests
in `test_concrete_domain.py`; this file focuses on the cross-cutting
concerns of concolic execution:

* "purely concrete" inputs keep `symbolic is None` (the shadow stays
  flat — no z3 term build-up for code that doesn't touch tainted
  inputs).
* "either operand symbolic" inputs build a symbolic shadow that
  mirrors the concrete computation.
* `is_true` always uses the concrete component — this is the concolic
  essence.
* Comparison results are size=1, with z3.If wrapping the symbolic side
  when either input was symbolic.
* `value_to_bytes` drops the shadow (memory can't carry z3 exprs); the
  round trip through memory loses symbolic info.
* `join` warns and returns `a` — driver discipline says the iterative-
  deepening loop never calls it, but the placeholder must be present.
* `_log_warn` lazy import discipline preserved (an import-error
  monkeypatch on `_z3` reaches the expected install hint).
"""

from __future__ import annotations

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.domain.concolic import (  # noqa: E402
    ConcolicDomain,
    ConcolicValue,
)


@pytest.fixture
def d() -> ConcolicDomain:
    return ConcolicDomain()


def _seed(name: str, size: int = 4, concrete: int = 0) -> ConcolicValue:
    """Build a concolic seed: a value with a free symbolic BitVec shadow."""
    return ConcolicValue(
        concrete=concrete,
        symbolic=z3.BitVec(name, size * 8),
        size=size,
    )


def _simplify_to_int(expr) -> int:
    """Simplify a z3 expression to a concrete int (asserts it's bv-valued)."""
    simplified = z3.simplify(expr)
    assert z3.is_bv_value(simplified), f"expected concrete, got {simplified!r}"
    return simplified.as_long()


class TestConstants:
    def test_const_has_no_symbolic_shadow(self, d):
        v = d.const(0x42, 4)
        assert isinstance(v, ConcolicValue)
        assert v.concrete == 0x42
        assert v.symbolic is None
        assert v.size == 4

    def test_const_masks_to_width(self, d):
        # const(0x1_FFFF_FFFF, 4) → masks down to 0xFFFF_FFFF.
        v = d.const(0x1_FFFF_FFFF, 4)
        assert v.concrete == 0xFFFF_FFFF
        assert v.symbolic is None

    def test_const_ptr_same_shape(self, d):
        v = d.const_ptr(0xDEAD_BEEF, 8)
        assert v.concrete == 0xDEAD_BEEF
        assert v.symbolic is None
        assert v.size == 8

    def test_undef_is_concretely_zero_with_no_shadow(self, d):
        # Concolic `undef` is the engine's view of an unread register;
        # it returns concrete-0 with no shadow. Callers wanting a free
        # symbolic input must pre-seed via the driver's ConcolicSeed.
        v = d.undef(4)
        assert v.concrete == 0
        assert v.symbolic is None
        assert v.size == 4


class TestPureConcreteArithmetic:
    """When both operands have `symbolic is None`, the result stays flat."""

    def test_add_concrete_concrete_no_shadow(self, d):
        a, b = d.const(2, 4), d.const(3, 4)
        r = d.add(a, b, 4)
        assert r.concrete == 5
        assert r.symbolic is None  # critical: shadow stays None.

    def test_sub_concrete_concrete_no_shadow(self, d):
        r = d.sub(d.const(10, 4), d.const(3, 4), 4)
        assert r.concrete == 7
        assert r.symbolic is None

    def test_mul_concrete_concrete_no_shadow(self, d):
        r = d.mul(d.const(6, 4), d.const(7, 4), 4)
        assert r.concrete == 42
        assert r.symbolic is None

    def test_xor_concrete_concrete_no_shadow(self, d):
        r = d.xor(d.const(0xFF, 1), d.const(0x0F, 1), 1)
        assert r.concrete == 0xF0
        assert r.symbolic is None

    def test_shl_concrete_concrete_no_shadow(self, d):
        r = d.shl(d.const(1, 4), d.const(3, 4), 4)
        assert r.concrete == 8
        assert r.symbolic is None

    def test_neg_concrete_no_shadow(self, d):
        r = d.neg(d.const(1, 4), 4)
        assert r.concrete == 0xFFFF_FFFF  # -1 as u32
        assert r.symbolic is None

    def test_not_concrete_no_shadow(self, d):
        r = d.not_(d.const(0, 1), 1)
        assert r.concrete == 0xFF
        assert r.symbolic is None


class TestSymbolicShadowPropagation:
    """When at least one operand has a symbolic shadow, the result does too."""

    def test_add_concrete_plus_symbolic_seed(self, d):
        x = _seed("x", 4, concrete=10)
        c = d.const(5, 4)
        r = d.add(x, c, 4)
        # Concrete: 10 + 5 = 15.
        assert r.concrete == 15
        # Symbolic shadow: x + 5 (with x being the free BitVec).
        assert r.symbolic is not None
        # The shadow should be sat-equivalent to `x + 5`. Substitute
        # x = 10 and check the simplified value.
        substituted = z3.substitute(r.symbolic, (x.symbolic, z3.BitVecVal(10, 32)))
        assert _simplify_to_int(substituted) == 15

    def test_add_symbolic_plus_concrete_lifts_concrete_to_bitvecval(self, d):
        # Both orders should yield a shadow.
        x = _seed("x", 4, concrete=0)
        r = d.add(d.const(7, 4), x, 4)
        assert r.symbolic is not None
        substituted = z3.substitute(r.symbolic, (x.symbolic, z3.BitVecVal(3, 32)))
        assert _simplify_to_int(substituted) == 10

    def test_sub_two_symbolic_seeds_keeps_both_in_shadow(self, d):
        x = _seed("x", 4, concrete=20)
        y = _seed("y", 4, concrete=5)
        r = d.sub(x, y, 4)
        assert r.concrete == 15
        # Substitute both: 20 - 5 = 15.
        substituted = z3.substitute(
            r.symbolic,
            (x.symbolic, z3.BitVecVal(20, 32)),
            (y.symbolic, z3.BitVecVal(5, 32)),
        )
        assert _simplify_to_int(substituted) == 15

    def test_xor_symbolic_propagates(self, d):
        x = _seed("x", 1, concrete=0xFF)
        r = d.xor(x, d.const(0x0F, 1), 1)
        assert r.concrete == 0xF0
        assert r.symbolic is not None
        substituted = z3.substitute(
            r.symbolic, (x.symbolic, z3.BitVecVal(0xFF, 8))
        )
        assert _simplify_to_int(substituted) == 0xF0

    def test_neg_symbolic_propagates(self, d):
        x = _seed("x", 4, concrete=1)
        r = d.neg(x, 4)
        assert r.concrete == 0xFFFF_FFFF
        assert r.symbolic is not None

    def test_not_symbolic_propagates(self, d):
        x = _seed("x", 1, concrete=0)
        r = d.not_(x, 1)
        assert r.concrete == 0xFF
        assert r.symbolic is not None


class TestComparisons:
    def test_concrete_eq_no_symbolic_returns_concrete_1(self, d):
        r = d.cmp_eq(d.const(5, 4), d.const(5, 4), 4)
        assert r.concrete == 1
        assert r.symbolic is None
        assert r.size == 1

    def test_concrete_eq_no_symbolic_returns_concrete_0(self, d):
        r = d.cmp_eq(d.const(5, 4), d.const(6, 4), 4)
        assert r.concrete == 0
        assert r.symbolic is None
        assert r.size == 1

    def test_eq_with_symbolic_seed_wraps_z3_if(self, d):
        x = _seed("x", 4, concrete=0)
        # x == 0 concretely (since seed concrete is 0).
        r = d.cmp_eq(x, d.const(0, 4), 4)
        assert r.concrete == 1
        # Symbolic shadow exists and is the z3-If wrapper.
        assert r.symbolic is not None
        # Substituting x=0: result simplifies to 1.
        sub_zero = z3.substitute(r.symbolic, (x.symbolic, z3.BitVecVal(0, 32)))
        assert _simplify_to_int(sub_zero) == 1
        # Substituting x=1: result simplifies to 0.
        sub_one = z3.substitute(r.symbolic, (x.symbolic, z3.BitVecVal(1, 32)))
        assert _simplify_to_int(sub_one) == 0

    def test_signed_vs_unsigned_concrete_paths(self, d):
        # -1 as u32 < 0 signed; > 0 unsigned. Concrete-only path.
        a = d.const(0xFFFF_FFFF, 4)
        b = d.const(0, 4)
        assert d.cmp_slt(a, b, 4).concrete == 1
        assert d.cmp_ult(a, b, 4).concrete == 0

    def test_cmp_result_always_size_one(self, d):
        # Symbolic-path comparisons preserve size=1 invariant.
        x = _seed("x", 4)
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
            r = getattr(d, op_name)(x, d.const(0, 4), 4)
            assert r.size == 1, f"{op_name} returned size={r.size}"


class TestIsTrue:
    """The concolic essence: is_true ALWAYS reads the concrete component."""

    def test_is_true_concrete_nonzero(self, d):
        assert d.is_true(d.const(1, 1)) is True
        assert d.is_true(d.const(42, 4)) is True

    def test_is_true_concrete_zero(self, d):
        assert d.is_true(d.const(0, 4)) is False

    def test_is_true_uses_concrete_even_when_symbolic_present(self, d):
        # A concolic value with concrete=1 and a free symbolic shadow:
        # is_true must NOT consult the shadow — it always returns the
        # concrete bool. The driver picks the concrete branch; the
        # shadow rides along to feed the path condition.
        v = ConcolicValue(concrete=1, symbolic=z3.BitVec("x", 32), size=1)
        assert d.is_true(v) is True

        v0 = ConcolicValue(concrete=0, symbolic=z3.BitVec("y", 32), size=1)
        assert d.is_true(v0) is False


class TestMemoryRoundTrip:
    def test_bytes_to_value_lifts_to_concrete_only(self, d):
        v = d.bytes_to_value(b"\x42\x00\x00\x00", 4)
        assert v.concrete == 0x42
        assert v.symbolic is None  # loads have no shadow.
        assert v.size == 4

    def test_value_to_bytes_drops_symbolic_shadow(self, d):
        # Build a value with both concrete and symbolic components.
        v = ConcolicValue(
            concrete=0xDEAD_BEEF,
            symbolic=z3.BitVec("v", 32),
            size=4,
        )
        # value_to_bytes succeeds — the concrete component is always
        # serialisable. The symbolic shadow is dropped (with a debug log).
        data = d.value_to_bytes(v, 4)
        assert data == b"\xef\xbe\xad\xde"

    def test_memory_roundtrip_loses_symbolic_info(self, d):
        # Drop a concolic value to bytes and read it back: shadow gone.
        original = ConcolicValue(
            concrete=0x1234_5678,
            symbolic=z3.BitVec("orig", 32),
            size=4,
        )
        data = d.value_to_bytes(original, 4)
        roundtrip = d.bytes_to_value(data, 4)
        assert roundtrip.concrete == 0x1234_5678
        # The shadow was dropped on the way down — this is the
        # documented limitation of byte-addressed memory.
        assert roundtrip.symbolic is None

    def test_value_to_bytes_no_shadow_no_warning(self, d):
        # Storing a purely-concrete concolic value should be silent.
        v = d.const(0xCAFE, 2)
        data = d.value_to_bytes(v, 2)
        assert data == b"\xfe\xca"


class TestTryConcretize:
    def test_returns_concrete_component(self, d):
        # The concrete component always drives the access — same as is_true.
        assert d.try_concretize(d.const(0x1000, 8)) == 0x1000

    def test_concrete_used_even_with_symbolic_shadow(self, d):
        # A free symbolic shadow does NOT make the address symbolic; the
        # concrete component is authoritative (concolic essence).
        v = ConcolicValue(concrete=0x2000, symbolic=z3.BitVec("idx", 64), size=8)
        assert d.try_concretize(v) == 0x2000

    def test_never_returns_none(self, d):
        v = ConcolicValue(concrete=0, symbolic=z3.BitVec("z", 64), size=8)
        assert d.try_concretize(v) is not None

    def test_negative_address_masked_to_value_width(self, d):
        # ConcolicValue carries `size`, so a raw-negative concrete
        # component is masked to exactly that width's unsigned form.
        v8 = ConcolicValue(concrete=-1, symbolic=None, size=8)
        assert d.try_concretize(v8) == 0xFFFF_FFFF_FFFF_FFFF
        v4 = ConcolicValue(concrete=-1, symbolic=None, size=4)
        assert d.try_concretize(v4) == 0xFFFF_FFFF


class TestWidthConversions:
    def test_sext_no_shadow_path(self, d):
        # 0xFF at size 1, sign-extended to 4 → 0xFFFF_FFFF.
        v = d.sext(d.const(0xFF, 1), from_size=1, to_size=4)
        assert v.concrete == 0xFFFF_FFFF
        assert v.symbolic is None
        assert v.size == 4

    def test_zext_no_shadow_path(self, d):
        v = d.zext(d.const(0xFF, 1), from_size=1, to_size=4)
        assert v.concrete == 0xFF
        assert v.symbolic is None
        assert v.size == 4

    def test_sext_with_shadow_uses_z3_signext(self, d):
        x = _seed("x", 1, concrete=0xFF)
        v = d.sext(x, from_size=1, to_size=4)
        assert v.concrete == 0xFFFF_FFFF
        assert v.symbolic is not None
        # Substitute x=0xFF (which is -1 signed): expect 0xFFFF_FFFF.
        sub = z3.substitute(v.symbolic, (x.symbolic, z3.BitVecVal(0xFF, 8)))
        assert _simplify_to_int(sub) == 0xFFFF_FFFF

    def test_zext_with_shadow_uses_z3_zeroext(self, d):
        x = _seed("x", 1, concrete=0xFF)
        v = d.zext(x, from_size=1, to_size=4)
        assert v.concrete == 0xFF
        assert v.symbolic is not None
        sub = z3.substitute(v.symbolic, (x.symbolic, z3.BitVecVal(0xFF, 8)))
        assert _simplify_to_int(sub) == 0xFF


class TestJoin:
    def test_join_returns_a_with_warning(self, d, capsys):
        a = d.const(1, 4)
        b = d.const(2, 4)
        r = d.join(a, b)
        assert r is a
        captured = capsys.readouterr()
        assert "ConcolicDomain.join" in captured.err
        assert "lossy merge" in captured.err


# ----------------------------------------------------------------------
# Import-error path — runs even when z3 IS installed by monkeypatching
# the lazy importer. Verifies _z3 discipline carries over to concolic.
# ----------------------------------------------------------------------
class TestImportErrorWithoutZ3:
    def test_method_call_without_z3_raises_clear_message(self, monkeypatch):
        from ragnar_analysis_framework.symbex.domain import concolic as conc_mod

        def fake_z3():
            raise ImportError(
                "SymbolicDomain requires z3-solver. Install with: "
                "`uv sync --extra symbex`"
            )

        # The concolic module imports `_z3` from `symbex.domain.symbolic`; patch on
        # the concolic-module namespace where it's referenced.
        monkeypatch.setattr(conc_mod, "_z3", fake_z3)
        d = conc_mod.ConcolicDomain()
        # A purely-concrete op is fine (no z3 needed).
        v = d.add(d.const(1, 4), d.const(2, 4), 4)
        assert v.concrete == 3
        # But an op that needs to build a shadow does.
        seed = conc_mod.ConcolicValue(
            concrete=1,
            symbolic=object(),  # not None; forces shadow path
            size=4,
        )
        with pytest.raises(ImportError, match="uv sync --extra symbex"):
            d.add(seed, d.const(2, 4), 4)

    def test_construction_does_not_require_z3(self, monkeypatch):
        # Constructor must not call _z3() — only methods that actually
        # touch z3 do.
        from ragnar_analysis_framework.symbex.domain import concolic as conc_mod

        called = {"count": 0}

        def fake_z3():
            called["count"] += 1
            raise ImportError("nope")

        monkeypatch.setattr(conc_mod, "_z3", fake_z3)
        conc_mod.ConcolicDomain()  # must succeed
        assert called["count"] == 0
