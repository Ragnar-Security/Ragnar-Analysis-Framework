"""Concrete value domain — Python ints with fixed-width wrap-around.

This is the domain that subsumes today's emulator: every value is a
Python `int` masked to `size * 8` bits, signed comparisons reinterpret
operands via two's complement, and `is_true` is always decidable.

Memory cells are stored as ints too (the engine tracks byte-widths
out-of-band), so a `bytes` view isn't needed at this layer; a future
multi-byte coalescing memory model can be added without changing the
domain.

All logging goes through `binaryninja.log_*`
when BN is available, falling back to stderr in CI / unit tests.
"""

from __future__ import annotations

from typing import Optional

from ragnar_analysis_framework.core.domain.base import Domain


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the lazy-import pattern from `analyses.ml.features` so this
    module stays importable in CI without `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _mask(size_bytes: int) -> int:
    """Return the all-ones mask for a value of `size_bytes` bytes.

    `_mask(4) == 0xFFFF_FFFF`. `size_bytes == 0` returns 0 (degenerate
    but harmless — masking any value by 0 yields 0).
    """
    if size_bytes <= 0:
        return 0
    return (1 << (size_bytes * 8)) - 1


def _signed(v: int, size_bytes: int) -> int:
    """Reinterpret `v` (already masked) as a signed two's-complement int."""
    if size_bytes <= 0:
        return 0
    bits = size_bytes * 8
    sign_bit = 1 << (bits - 1)
    masked = v & _mask(size_bytes)
    if masked & sign_bit:
        return masked - (1 << bits)
    return masked


class ConcreteDomain(Domain[int]):
    """`Domain[int]` — Python ints, masked per-op to model fixed widths.

    Every arithmetic op masks its result by the destination width, so
    overflows wrap C-style. Comparisons return Python `bool` (which is
    a subclass of `int`, so it still satisfies `Domain[int]`).

    `join(a, b)` for concrete states is *not* a real lattice join — two
    diverging concrete values have no meaningful merge. We return `a`
    when both values are equal (no-op merge); on mismatch we log a
    warning and return `a` to keep the engine moving. Callers that need
    a non-lossy merge should use a domain that actually has one (taint,
    symbolic).
    """

    # ------------------------------------------------------------------
    # Constants & lifting
    # ------------------------------------------------------------------
    def const(self, value: int, size: int) -> int:
        return value & _mask(size)

    def const_ptr(self, value: int, size: int) -> int:
        return value & _mask(size)

    def undef(self, size: int) -> int:
        # Today's emulator treats uninitialized state as 0; preserve that.
        return 0

    # ------------------------------------------------------------------
    # Arithmetic / bitwise — all masked by destination width.
    # ------------------------------------------------------------------
    def add(self, a: int, b: int, size: int) -> int:
        return (a + b) & _mask(size)

    def sub(self, a: int, b: int, size: int) -> int:
        return (a - b) & _mask(size)

    def and_(self, a: int, b: int, size: int) -> int:
        return (a & b) & _mask(size)

    def or_(self, a: int, b: int, size: int) -> int:
        return (a | b) & _mask(size)

    def xor(self, a: int, b: int, size: int) -> int:
        return (a ^ b) & _mask(size)

    # Shifts. Shift amount is taken as an unsigned int; negative shift
    # amounts (which shouldn't happen in well-formed IL) raise via
    # Python's normal `<<` / `>>` behaviour rather than being silently
    # coerced.
    def shl(self, a: int, b: int, size: int) -> int:
        # Without this check, a wrapped-around count such as 0xFFFFFFF0 would
        # build an integer of that many bits.
        return 0 if b >= size * 8 else (a << b) & _mask(size)

    def lshr(self, a: int, b: int, size: int) -> int:
        # Mask first so the right shift is zero-fill at this width.
        return (a & _mask(size)) >> b

    def ashr(self, a: int, b: int, size: int) -> int:
        # Reinterpret as signed at `size` so Python's arithmetic shift
        # behaves as a sign-extending shift at the declared width.
        return (_signed(a, size) >> b) & _mask(size)

    # Multiplicative.
    def mul(self, a: int, b: int, size: int) -> int:
        return (a * b) & _mask(size)

    def divu(self, a: int, b: int, size: int) -> int:
        if (b & _mask(size)) == 0:
            return self.undef(size)
        return ((a & _mask(size)) // (b & _mask(size))) & _mask(size)

    def divs(self, a: int, b: int, size: int) -> int:
        if (b & _mask(size)) == 0:
            return self.undef(size)
        sa, sb = _signed(a, size), _signed(b, size)
        # C99 truncated division (toward zero). Python's `//` floors,
        # which differs in sign for mixed-sign operands — emulate via
        # int(sa/sb) on the absolute values then re-sign.
        q = abs(sa) // abs(sb)
        if (sa < 0) ^ (sb < 0):
            q = -q
        return q & _mask(size)

    def modu(self, a: int, b: int, size: int) -> int:
        if (b & _mask(size)) == 0:
            return self.undef(size)
        return ((a & _mask(size)) % (b & _mask(size))) & _mask(size)

    def mods(self, a: int, b: int, size: int) -> int:
        if (b & _mask(size)) == 0:
            return self.undef(size)
        sa, sb = _signed(a, size), _signed(b, size)
        # C99 `%`: result takes the sign of the dividend (sa). Derive
        # from truncated division to stay consistent with `divs`.
        q = abs(sa) // abs(sb)
        if (sa < 0) ^ (sb < 0):
            q = -q
        r = sa - q * sb
        return r & _mask(size)

    # Unary.
    def neg(self, a: int, size: int) -> int:
        return (-a) & _mask(size)

    def not_(self, a: int, size: int) -> int:
        return (~a) & _mask(size)

    # Width conversions.
    def sext(self, a: int, from_size: int, to_size: int) -> int:
        # Reinterpret as signed at `from_size`, then mask to `to_size`.
        return _signed(a, from_size) & _mask(to_size)

    def zext(self, a: int, from_size: int, to_size: int) -> int:
        # Truncate to `from_size` first (zero-fill semantics), then mask
        # to `to_size` as a defensive guard matching `sext`'s explicit mask.
        return (a & _mask(from_size)) & _mask(to_size)

    # ------------------------------------------------------------------
    # Memory byte conversions — concrete uses little-endian, matching
    # the usual semantics on x86/aarch64/arm. A
    # later domain could read endianness from `state.bv.arch.endianness`
    # if it ever needs to differ; concrete stays LE for now.
    # ------------------------------------------------------------------
    def bytes_to_value(self, data: bytes, size: int) -> int:
        return int.from_bytes(data, "little")

    def value_to_bytes(self, value: int, size: int) -> bytes:
        return (value & _mask(size)).to_bytes(size, "little")

    # ------------------------------------------------------------------
    # Comparisons. Concrete returns Python bool (int subclass).
    # Signed compares reinterpret operands via _signed at the explicit
    # `size`; unsigned compares mask operands to `size` first so the
    # comparison is well-defined at the declared width.
    # ------------------------------------------------------------------
    def cmp_eq(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) == (b & m)

    def cmp_ne(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) != (b & m)

    def cmp_slt(self, a: int, b: int, size: int) -> bool:
        return _signed(a, size) < _signed(b, size)

    def cmp_sle(self, a: int, b: int, size: int) -> bool:
        return _signed(a, size) <= _signed(b, size)

    def cmp_sgt(self, a: int, b: int, size: int) -> bool:
        return _signed(a, size) > _signed(b, size)

    def cmp_sge(self, a: int, b: int, size: int) -> bool:
        return _signed(a, size) >= _signed(b, size)

    def cmp_ult(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) < (b & m)

    def cmp_ule(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) <= (b & m)

    def cmp_ugt(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) > (b & m)

    def cmp_uge(self, a: int, b: int, size: int) -> bool:
        m = _mask(size)
        return (a & m) >= (b & m)

    # ------------------------------------------------------------------
    # Address concretization — concrete `V` is already an int.
    # ------------------------------------------------------------------
    def try_concretize(self, value: int) -> Optional[int]:
        # `V` is `int` for this domain, so the address is always known.
        # Mask to the unsigned pointer-width representation before
        # returning: a raw-negative address (e.g. -1) would index
        # `State.memory` at a different key than its unsigned form
        # (0xFFFF...FF), so two writes "to the same address" via signed
        # vs unsigned ints would land in different cells. ConcreteDomain
        # carries no per-value width, so we assume a 64-bit pointer
        # (the documented pointer-width assumption for this framework).
        return int(value) & ((1 << 64) - 1)

    # ------------------------------------------------------------------
    # Control-flow predicate — always decidable for concrete values.
    # ------------------------------------------------------------------
    def is_true(self, v: int) -> Optional[bool]:
        return bool(v)

    # ------------------------------------------------------------------
    # Join — see class docstring; lossy for concrete by design.
    # ------------------------------------------------------------------
    def join(self, a: int, b: int) -> int:
        if a == b:
            return a
        _log_warn(
            f"ConcreteDomain.join: lossy merge of distinct concrete values "
            f"a={a!r} b={b!r}; returning a"
        )
        return a


__all__ = ["ConcreteDomain"]
