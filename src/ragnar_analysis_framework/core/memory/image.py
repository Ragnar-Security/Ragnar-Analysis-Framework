"""Image backer — fall back to the ``BinaryView`` for initialized static data.

No memory backend (``FlatByteMemory`` / ``PagedSymbolicMemory``) is pre-loaded
with the binary's ``.rodata`` / ``.data`` / GOT bytes, so a read of an
unmapped-but-initialized address (a format-string pointer, a static constant)
misses every in-memory cell and resolves to ``undef``.  That breaks symbex of
any real binary that dereferences static data — e.g. ``scanf("%d", &x)`` can't
read the format string, ``puts(.rodata_msg)`` can't read the message.

This module provides a single lazy helper, ``read_image_bytes(bv, addr, n)``,
that returns the binary's own bytes for ``addr`` **only when** the address lies
in a mapped, has-content segment of ``bv``.  Callers consult it on a cell miss,
so a written cell always shadows the image (stored bytes win — the caller checks
its in-memory cells first and only falls back here on a miss).

Design notes
------------
* **Read-only / initialized data only.**  We require the containing segment to
  be readable AND to have file backing (``data_length > 0`` / contains the
  address within its data extent).  An unmapped address, or a ``.bss``-style
  zero-fill region with no file content, returns ``None`` (the caller keeps its
  ``undef`` semantics).  This is deliberately conservative: we never fabricate
  bytes the image doesn't actually contain.
* **Writes shadow the image.**  This helper never sees writes; callers check
  their own (mutable) cells first, so any store to a static address overrides
  the image on subsequent reads.
* **Symbolic cells still win.**  Same reasoning — the symbolic cell is found in
  the memory model before this fallback is consulted.

BN-less importability
---------------------
No ``binaryninja`` import.  Every BN interaction is via ``getattr`` duck-typing
on the passed ``bv`` (which is ``None`` / a fake in BN-less unit tests), so the
module imports cleanly and ``read_image_bytes(None, ...)`` is a safe no-op.
"""

from __future__ import annotations

from typing import Any, Optional


def read_image_bytes(bv: Any, addr: int, size: int) -> Optional[bytes]:
    """Return ``size`` bytes of initialized image data at ``addr``, or ``None``.

    Returns ``None`` when ``bv`` is absent, the address is not inside a mapped
    has-content segment, or BN reads fewer than ``size`` bytes (a partially
    mapped / zero-fill region).  Never raises — any BN error degrades to
    ``None`` so the caller keeps its ``undef`` fallback.

    The check that ``addr`` lies in a readable, file-backed segment uses BN's
    ``bv.get_segment_at(addr)`` when available; if the bv exposes no segment
    API (e.g. a unit-test fake) we fall back to ``bv.read`` directly and trust
    its short-read behaviour to signal an unmapped address.
    """
    if bv is None or size <= 0:
        return None
    try:
        if not _addr_in_initialized_segment(bv, addr, size):
            return None
        read = getattr(bv, "read", None)
        if read is None:
            return None
        data = read(addr, size)
    except Exception:  # pragma: no cover - defensive; any BN hiccup → undef
        return None
    if not isinstance(data, (bytes, bytearray)) or len(data) < size:
        return None
    return bytes(data[:size])


def _addr_in_initialized_segment(bv: Any, addr: int, size: int) -> bool:
    """True iff ``[addr, addr+size)`` is inside a readable, file-backed segment.

    Uses ``bv.get_segment_at(addr)`` when present.  A segment qualifies when it
    is readable and its file-backed data extent covers the address (BN exposes
    ``data_length`` / ``data_offset`` and the segment's ``start``/``end``).
    When the bv has no ``get_segment_at`` (a unit-test fake), returns ``True``
    so the caller falls through to ``bv.read``, which short-reads on an
    unmapped address anyway.
    """
    get_segment_at = getattr(bv, "get_segment_at", None)
    if get_segment_at is None:
        return True
    seg = get_segment_at(addr)
    if seg is None:
        return False
    # Must be readable to be a sane data source.
    if not getattr(seg, "readable", True):
        return False
    # The end of the requested range must also fall within the segment so a
    # multi-byte read doesn't straddle a segment boundary into nothing.
    seg_end = getattr(seg, "end", None)
    if seg_end is not None and addr + size > int(seg_end):
        return False
    # Require file-backed content: a zero-fill (.bss) tail has data_length 0
    # for the bytes past data_offset+data_length.  BN's get_segment_at returns
    # the segment regardless; we gate on the file-backed extent so we don't
    # fabricate zero bytes the image's read() would synthesize.
    data_length = getattr(seg, "data_length", None)
    seg_start = getattr(seg, "start", None)
    if data_length is not None and seg_start is not None:
        file_backed_end = int(seg_start) + int(data_length)
        if addr + size > file_backed_end:
            return False
    return True


__all__ = ["read_image_bytes"]
