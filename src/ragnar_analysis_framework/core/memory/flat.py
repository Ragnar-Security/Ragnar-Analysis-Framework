"""FlatByteMemory — byte-for-byte identical to the original ``dict[int, int]``.

This is the concrete memory backend for ``ConcreteDomain``, ``TaintDomain``,
and (as a fallback) ``ConcolicDomain``.  It wraps a plain ``dict[int, int]``
and exposes:

*  The primary ``MemoryModel`` protocol primitives: ``load_value`` /
   ``store_value``.  These carry the domain serialisation inside the
   model, so ``State.load`` / ``State.store`` never call
   ``domain.bytes_to_value`` / ``domain.value_to_bytes`` directly.  For
   concrete domains this is byte-for-byte identical to the old behaviour;
   for symbolic domains it raises (correctly, because ``FlatByteMemory`` is
   concrete-only — a symbolic store should use ``PagedSymbolicMemory``).
*  The secondary byte-level primitives (``load_bytes`` / ``store_bytes``).
*  A full dict-compatibility shim (``__getitem__``, ``__setitem__``,
   ``__contains__``, ``get``, ``pop``, ``items``, ``__iter__``, ``__len__``,
   ``__eq__``) so ``core/procedures.py`` and every other caller can continue to
   index the object exactly as if it were a ``dict`` — **zero changes required
   there**.

Cloning
-------
``copy()`` returns a new ``FlatByteMemory`` wrapping a shallow copy of the
inner dict.  Because dict values are plain ``int`` (immutable), a shallow
copy is a true deep copy — two cloned states cannot alias each other's memory
cells.  Critically, the clone preserves backend type: a ``FlatByteMemory``
clones to a ``FlatByteMemory``, not to a raw dict.

BN-less importability
---------------------
No ``binaryninja`` import at any level.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional


class FlatByteMemory:
    """Concrete byte-addressed memory backed by a ``dict[int, int]``.

    Byte-for-byte identical to the original ``State.memory: dict[int, int]``
    semantics.  The unmapped→undef rule is enforced by ``load_value``:
    returning ``None`` when any byte in the range is missing lets
    ``State.load`` map that to ``domain.undef(size)``.

    This class intentionally mimics the ``dict`` API so existing code that
    does ``state.memory[addr]``, ``state.memory.get(addr)``, or
    ``addr not in state.memory`` continues to work verbatim.  See the module
    docstring in ``base.py`` for the concrete-byte-only caveats of the dict
    shim.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, initial: Optional[dict[int, int]] = None) -> None:
        """Create a FlatByteMemory, optionally from an existing byte dict.

        ``initial`` is copied shallowly — the caller's dict is not aliased.
        """
        self._data: dict[int, int] = dict(initial) if initial is not None else {}

    # ------------------------------------------------------------------
    # PRIMARY — domain-value load/store
    # State.load and State.store delegate here; domain serialisation lives
    # inside the model rather than inside State.
    # ------------------------------------------------------------------
    def load_value(
        self, addr: int, size: int, domain: Any, endianness: str = "little"
    ) -> Any:
        """Load a domain value of ``size`` bytes starting at ``addr``.

        Returns ``None`` if any byte in the range is unmapped so the caller
        (``State.load``) can map that to ``domain.undef(size)``.

        For concrete domains (``ConcreteDomain``, ``TaintDomain``) this is
        identical to the old ``State.load`` body: collect the bytes, call
        ``domain.bytes_to_value`` (which is LE-canonical).

        Endianness: ``domain.bytes_to_value`` always interprets its input
        as little-endian (LSB first).  For ``endianness == "big"`` the byte at
        ``addr`` is the MSB, so we reverse the read bytes before handing them
        to the LE-canonical serializer.  The ``"little"`` path is untouched.
        """
        data = self.load_bytes(addr, size)
        if data is None:
            return None
        if endianness == "big":
            data = data[::-1]
        return domain.bytes_to_value(data, size)

    def store_value(
        self,
        addr: int,
        value: Any,
        size: int,
        domain: Any,
        endianness: str = "little",
    ) -> None:
        """Store a domain value of ``size`` bytes starting at ``addr``.

        Calls ``domain.value_to_bytes(value, size)`` (LE-canonical: byte 0 =
        LSB) then writes the resulting bytes.  For symbolic domains
        ``value_to_bytes`` raises ``NotImplementedError`` — correct behaviour,
        because symbolic values must not be forced through a byte-based
        backend.

        Endianness: for ``endianness == "big"`` the MSB goes at the lowest
        address, so we reverse the LE byte list before writing — ``b_i`` lands
        at ``addr + (size-1-i)``.  The ``"little"`` path is untouched.
        """
        data = domain.value_to_bytes(value, size)
        if endianness == "big":
            data = data[::-1]
        self.store_bytes(addr, data)

    # ------------------------------------------------------------------
    # SECONDARY — concrete-byte fast path
    # ------------------------------------------------------------------
    def load_bytes(self, addr: int, size: int) -> Optional[bytes]:
        """Return ``size`` consecutive bytes starting at ``addr``.

        Returns ``None`` if any byte in the range is unmapped, preserving
        the "any unmapped byte → whole load is undef" rule.
        """
        data = self._data
        try:
            return bytes(data[addr + i] for i in range(size))
        except KeyError:
            return None

    def store_bytes(self, addr: int, data: bytes) -> None:
        """Write all bytes in ``data`` starting at ``addr``."""
        store = self._data
        for i, b in enumerate(data):
            store[addr + i] = b

    # ------------------------------------------------------------------
    # dict-compatibility shim (concrete-byte-only — see base.py docstring)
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
        return self._data.pop(addr, *args)

    def items(self) -> Any:
        return self._data.items()

    def __iter__(self) -> Iterator[int]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        """Equal to another ``FlatByteMemory`` or a plain ``dict``.

        Tests compare ``state.memory == {}`` — this handles that naturally.
        """
        if isinstance(other, FlatByteMemory):
            return self._data == other._data
        if isinstance(other, dict):
            return self._data == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"FlatByteMemory({self._data!r})"

    # ------------------------------------------------------------------
    # Cloning — preserves backend type
    # ------------------------------------------------------------------
    def copy(self) -> FlatByteMemory:
        """Return an independent ``FlatByteMemory`` snapshot.

        Memory cell values are plain ``int`` (immutable), so a shallow
        copy of the inner dict is a true deep copy — mutations to the
        clone do not affect the original, and the clone is a
        ``FlatByteMemory``, never a raw dict.
        """
        return FlatByteMemory(self._data)

    # ------------------------------------------------------------------
    # dict() interop — lets ``dict(state.memory)`` work if needed
    # ------------------------------------------------------------------
    def keys(self) -> Any:
        return self._data.keys()

    def values(self) -> Any:
        return self._data.values()


__all__ = ["FlatByteMemory"]
