"""Bit manipulation built from the operations that every value domain has.

Compilers use single instructions for these, and Binary Ninja lifts them to one
opcode or intrinsic.  Building them from shifts and masks makes them work for
concrete, tainted and symbolic values without another domain method.

Sizes are in bytes, as everywhere else in the framework.
"""

from __future__ import annotations

from typing import Any, Callable


def _repeat(byte: int, size: int) -> int:
    """A ``size``-byte constant with every byte equal to ``byte``."""
    return int.from_bytes(bytes([byte]) * size, "little")


def count_ones(domain: Any, value: Any, size: int) -> Any:
    """Number of bits that are set."""
    def shift(amount: Any, bits: int) -> Any:
        return domain.lshr(amount, domain.const(bits, size), size)

    def keep(amount: Any, byte: int) -> Any:
        return domain.and_(amount, domain.const(_repeat(byte, size), size), size)

    # Add neighbouring groups of 1, 2 and 4 bits.  Then add all the bytes.
    pairs = domain.sub(value, keep(shift(value, 1), 0x55), size)
    nibbles = domain.add(keep(pairs, 0x33), keep(shift(pairs, 2), 0x33), size)
    octets = keep(domain.add(nibbles, shift(nibbles, 4), size), 0x0F)
    total = domain.mul(octets, domain.const(_repeat(0x01, size), size), size)
    return shift(total, size * 8 - 8)


def count_leading_zeros(domain: Any, value: Any, size: int) -> Any:
    """Zero bits above the highest set bit.  The result for zero is the width."""
    bits = 1
    while bits < size * 8:
        value = domain.or_(value, domain.lshr(value, domain.const(bits, size), size), size)
        bits *= 2
    return count_ones(domain, domain.not_(value, size), size)


def count_trailing_zeros(domain: Any, value: Any, size: int) -> Any:
    """Zero bits below the lowest set bit.  The result for zero is the width."""
    below = domain.and_(
        domain.not_(value, size), domain.sub(value, domain.const(1, size), size), size
    )
    return count_ones(domain, below, size)


def rotate(domain: Any, value: Any, count: Any, size: int, towards: str, back: str) -> Any:
    """Rotate with the shift ``towards`` one end and the shift ``back`` from the other."""
    mask = domain.const(size * 8 - 1, size)
    count = domain.and_(count, mask, size)
    rest = domain.and_(domain.neg(count, size), mask, size)
    return domain.or_(
        getattr(domain, towards)(value, count, size),
        getattr(domain, back)(value, rest, size),
        size,
    )


def _swap_groups(domain: Any, value: Any, size: int, bits: int) -> Any:
    """Exchange neighbouring groups of ``bits`` bits."""
    mask = sum(((1 << bits) - 1) << low for low in range(0, size * 8, bits * 2))
    keep, amount = domain.const(mask, size), domain.const(bits, size)
    low = domain.shl(domain.and_(value, keep, size), amount, size)
    high = domain.and_(domain.lshr(value, amount, size), keep, size)
    return domain.or_(low, high, size)


def byte_swap(domain: Any, value: Any, size: int) -> Any:
    """Reverse the byte order."""
    bits = 8
    while bits < size * 8:
        value = _swap_groups(domain, value, size, bits)
        bits *= 2
    return value


def reverse_bits(domain: Any, value: Any, size: int) -> Any:
    """Reverse the bit order."""
    for bits in (1, 2, 4):
        value = _swap_groups(domain, value, size, bits)
    return byte_swap(domain, value, size)


def _swap_halfword_bytes(domain: Any, value: Any, size: int) -> Any:
    return _swap_groups(domain, value, size, 8)


def _highest_set_bit(domain: Any, value: Any, size: int) -> Any:
    # The instruction leaves its result undefined for zero.
    zeros = count_leading_zeros(domain, value, size)
    return domain.sub(domain.const(size * 8 - 1, size), zeros, size)


# BN's names for intrinsics with one input and one result that matters.
INTRINSICS: dict[str, Callable[[Any, Any, int], Any]] = {
    "__builtin_clz": count_leading_zeros,
    "__wsbh": _swap_halfword_bytes,
    "_bit_scan_forward": count_trailing_zeros,
    "_bit_scan_reverse": _highest_set_bit,
}

__all__ = [
    "INTRINSICS",
    "byte_swap",
    "count_leading_zeros",
    "count_ones",
    "count_trailing_zeros",
    "reverse_bits",
    "rotate",
]
