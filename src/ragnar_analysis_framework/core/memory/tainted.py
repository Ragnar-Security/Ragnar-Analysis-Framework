"""TaintedMemory — byte-granular taint-carrying concrete memory backend.

This is the memory backend that makes the canonical buffer-borne taint bug
*detectable*.  ``FlatByteMemory`` (the default concrete backend) round-trips a
stored value through ``domain.value_to_bytes`` / ``domain.bytes_to_value``,
which keeps only the concrete bytes and rebuilds a ``TaintedValue`` with an
EMPTY label set on reload — so a tainted value spilled to a stack slot and
reloaded silently goes clean.  ``TaintedMemory`` fixes that by carrying a
**per-byte shadow label set** alongside the concrete bytes:

*   ``store_value`` writes the concrete bytes (reusing the flat byte logic) AND
    tags every byte address in ``[addr, addr+size)`` with the stored value's
    ``.labels`` (a plain ``int`` carries no labels — that byte range is cleared
    of labels).
*   ``load_value`` reads the concrete bytes as before AND returns a
    ``TaintedValue`` whose label set is the UNION of the shadow labels over the
    byte range.  No labels in range → ``frozenset()`` (clean), value unchanged.

So ``[rbp-8] = tainted_edi; eax = [rbp-8]`` now keeps the taint, and a partial
load that straddles any tainted byte picks up that byte's labels.

What this does NOT cover
------------------------
This is **direct store/load** taint only — the common case (stack spills,
``*p = tainted; x = *p``).  Taint propagation THROUGH the concrete libc string
summaries (``strcpy`` / ``strcat`` / ``sprintf`` / ``memcpy`` copying taint from
src→dst) is handled *separately*, in ``core/procedures.py``: the copy
summaries move bytes through ``State.load`` / ``State.store``, which keeps the
labels.  Writes through the dict shim (plain ``int`` cells) do not — see the
dict-compat shim note below.

dict-compat shim (concrete-byte-only)
-------------------------------------
The dict surface (``__getitem__`` / ``__setitem__`` / ``get`` / ``pop`` /
``items`` / ``__contains__`` / iteration / ``__len__``) is preserved verbatim
from ``FlatByteMemory`` so ``core/procedures.py`` and every existing
concrete-byte caller keeps working unchanged.  Writes through the shim touch
ONLY the concrete byte store; they do not set or clear shadow labels.  This is
deliberate: the shim carries plain bytes only, so taint has to travel through
the domain value path.

Cloning
-------
``copy()`` deep-copies BOTH the concrete byte dict AND the shadow label dict so
a forked state cannot alias the parent's taint labels.  Concrete bytes are
plain ``int`` (immutable) and shadow values are ``frozenset`` (immutable), so a
shallow copy of each dict is a true deep copy — but the two dicts themselves
must be fresh.  The clone preserves backend type (a ``TaintedMemory`` clones to
a ``TaintedMemory``, never downgraded to ``FlatByteMemory``).

BN-less importability
---------------------
No ``binaryninja`` import at any level.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

from ragnar_analysis_framework.core.domain.taint import TaintedValue


class TaintedMemory:
    """Concrete byte memory that also carries a per-byte taint label shadow.

    Satisfies the ``MemoryModel`` protocol.  Built for ``TaintDomain``: it
    preserves taint labels across direct ``store_value`` / ``load_value`` round
    trips so buffer-borne taint flows become visible.

    Internally it holds two parallel dicts keyed by byte address:

    * ``_data: dict[int, int]`` — the concrete byte store (identical to
      ``FlatByteMemory``; this is what the dict-compat shim and the procedure
      layer see).
    * ``_labels: dict[int, frozenset[str]]`` — the shadow label store.  A byte
      address is present here only when it carries a non-empty label set;
      clearing labels (storing a clean value) removes the key, so an absent key
      means "this byte is clean".
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        initial: Optional[dict[int, int]] = None,
        labels: Optional[dict[int, frozenset[str]]] = None,
    ) -> None:
        """Create a TaintedMemory, optionally from existing byte/label dicts.

        Both ``initial`` and ``labels`` are copied shallowly — the caller's
        dicts are not aliased.  ``labels`` keys with empty sets are dropped on
        ingest so the "absent key == clean" invariant holds from the start.
        """
        self._data: dict[int, int] = dict(initial) if initial is not None else {}
        self._labels: dict[int, frozenset[str]] = (
            {a: ls for a, ls in labels.items() if ls} if labels is not None else {}
        )

    # ------------------------------------------------------------------
    # PRIMARY — domain-value load/store (carries taint labels)
    # ------------------------------------------------------------------
    def load_value(
        self, addr: int, size: int, domain: Any, endianness: str = "little"
    ) -> Any:
        """Load a ``TaintedValue`` of ``size`` bytes starting at ``addr``.

        Returns ``None`` if any byte in the range is unmapped so the caller
        (``State.load``) can map that to ``domain.undef(size)``.

        The concrete component is rebuilt exactly as ``FlatByteMemory`` does
        (``domain.bytes_to_value``); the label set is the UNION of the shadow
        labels over ``[addr, addr+size)``.  If ``domain.bytes_to_value`` returns
        a ``TaintedValue`` (the ``TaintDomain`` case) we re-wrap it with the
        unioned labels; for any other concrete domain we return the value as-is.

        Endianness: only the concrete byte order is endianness-sensitive
        — for ``"big"`` we reverse the read bytes before the LE-canonical
        ``bytes_to_value`` (same as ``FlatByteMemory``).  The shadow-label union
        is order-independent (it ORs over the same address range either way),
        so the label set is unchanged by endianness.
        """
        data = self.load_bytes(addr, size)
        if data is None:
            return None
        if endianness == "big":
            data = data[::-1]
        value = domain.bytes_to_value(data, size)
        merged = self._labels_over(addr, size)
        if not merged:
            # No taint in range — return the domain value unchanged (clean).
            return value
        if isinstance(value, TaintedValue):
            return TaintedValue(value=value.value, labels=merged)
        # Non-taint domain value (shouldn't happen when wired under TaintDomain,
        # but stay defensive): hand back the concrete value untouched.
        return value

    def store_value(
        self,
        addr: int,
        value: Any,
        size: int,
        domain: Any,
        endianness: str = "little",
    ) -> None:
        """Store a value of ``size`` bytes starting at ``addr``, tagging labels.

        Writes the concrete bytes via ``domain.value_to_bytes`` + ``store_bytes``
        (identical to ``FlatByteMemory``), then tags every byte address in
        ``[addr, addr+size)`` with ``value.labels`` when ``value`` is a
        ``TaintedValue``.  A plain ``int`` (or any non-taint value) carries no
        labels, so the range is CLEARED of labels — a clean store overwrites any
        stale taint that previously occupied those bytes.

        Endianness: for ``"big"`` we reverse the LE byte list before
        writing (same as ``FlatByteMemory``).  The label tag covers the whole
        ``[addr, addr+size)`` range uniformly, so it is endianness-independent.
        """
        data = domain.value_to_bytes(value, size)
        if endianness == "big":
            data = data[::-1]
        self.store_bytes(addr, data)
        labels = value.labels if isinstance(value, TaintedValue) else frozenset()
        self._tag_range(addr, size, labels)

    # ------------------------------------------------------------------
    # Shadow-label helpers
    # ------------------------------------------------------------------
    def _labels_over(self, addr: int, size: int) -> frozenset[str]:
        """Union the shadow labels over ``[addr, addr+size)`` (empty if clean)."""
        merged: frozenset[str] = frozenset()
        labels = self._labels
        for i in range(size):
            cell = labels.get(addr + i)
            if cell:
                merged |= cell
        return merged

    def _tag_range(self, addr: int, size: int, labels: frozenset[str]) -> None:
        """Set (or clear) the shadow label set for every byte in the range.

        Empty ``labels`` removes the key so the "absent == clean" invariant
        holds; a non-empty set is stored on every byte address.
        """
        shadow = self._labels
        if labels:
            for i in range(size):
                shadow[addr + i] = labels
        else:
            for i in range(size):
                shadow.pop(addr + i, None)

    # ------------------------------------------------------------------
    # SECONDARY — concrete-byte fast path (identical to FlatByteMemory)
    # ------------------------------------------------------------------
    def load_bytes(self, addr: int, size: int) -> Optional[bytes]:
        """Return ``size`` consecutive concrete bytes, or ``None`` if any unmapped."""
        data = self._data
        try:
            return bytes(data[addr + i] for i in range(size))
        except KeyError:
            return None

    def store_bytes(self, addr: int, data: bytes) -> None:
        """Write concrete bytes starting at ``addr`` (does NOT touch labels).

        This is the concrete-byte primitive; callers that want taint tagged
        must go through ``store_value``.  Used internally by ``store_value`` and
        by the lazy image page-in path in ``State.load`` (image bytes are
        always clean, which is correct).
        """
        store = self._data
        for i, b in enumerate(data):
            store[addr + i] = b

    # ------------------------------------------------------------------
    # dict-compatibility shim (concrete-byte-only — labels untouched).
    # Writes here do NOT set/clear shadow labels: the shim carries plain
    # bytes only; taint travels through State.load / State.store.
    # ------------------------------------------------------------------
    def __getitem__(self, addr: int) -> int:
        return self._data[addr]

    def __setitem__(self, addr: int, byte: int) -> None:
        self._data[addr] = byte

    def __contains__(self, addr: object) -> bool:
        return addr in self._data

    def get(self, addr: int, default: Any = None) -> Any:
        return self._data.get(addr, default)

    def pop(self, addr: int, *args: Any) -> Any:
        # Concrete-byte pop only; the shadow label (if any) is left in place,
        # mirroring the shim's concrete-only contract.  A popped concrete byte
        # with no backing data is effectively unmapped, and an absent concrete
        # byte already loads as undef regardless of a stale label.
        return self._data.pop(addr, *args)

    def items(self) -> Any:
        return self._data.items()

    def __iter__(self) -> Iterator[int]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        """Equal to another ``TaintedMemory`` (bytes AND labels) or a plain dict.

        Against a plain ``dict`` only the concrete bytes are compared — the
        dict surface is concrete-byte-only, so ``state.memory == {}`` works as
        callers/tests expect regardless of any shadow labels.
        """
        if isinstance(other, TaintedMemory):
            return self._data == other._data and self._labels == other._labels
        if isinstance(other, dict):
            return self._data == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"TaintedMemory({self._data!r}, labels={self._labels!r})"

    # dict() interop — lets ``dict(state.memory)`` work if needed.
    def keys(self) -> Any:
        return self._data.keys()

    def values(self) -> Any:
        return self._data.values()

    # ------------------------------------------------------------------
    # Cloning — deep-copies both the byte store AND the shadow labels.
    # ------------------------------------------------------------------
    def copy(self) -> "TaintedMemory":
        """Return an independent ``TaintedMemory`` snapshot.

        Both inner dicts are freshly copied so a fork cannot alias the parent's
        concrete bytes OR its taint labels.  Cell values are immutable (``int``
        bytes, ``frozenset`` labels), so a shallow copy of each dict is a true
        deep copy.  Backend type is preserved.
        """
        return TaintedMemory(self._data, self._labels)


__all__ = ["TaintedMemory"]
