"""MemoryModel protocol — the abstract seam for pluggable memory backends.

``MemoryModel`` is the protocol every memory implementation must satisfy.
``FlatByteMemory`` is the concrete implementation (a byte-dict,
byte-identical to the original ``State.memory: dict[int, int]``).
``PagedSymbolicMemory`` implements the same protocol for
use with ``SymbolicDomain`` / ``ConcolicDomain``.

PRIMARY primitives (domain-value level)
----------------------------------------
``load_value`` / ``store_value`` are the **primary** interface used by
``State.load`` / ``State.store``.  They carry the domain-serialization
responsibility **inside** the memory model so that a symbolic backend
(``PagedSymbolicMemory``) can hold z3 ``BitVecRef`` cells and route
multi-byte loads/stores through z3 concat/extract rather than Python
``bytes``.  The flow is::

    State.load  →  mem.load_value(addr, size, domain)  →  V
    State.store →  mem.store_value(addr, value, size, domain)

SECONDARY / concrete-only primitives
--------------------------------------
``load_bytes`` / ``store_bytes`` are **concrete-byte fast paths** — they
work only when every cell is a plain ``int`` byte (0–255).  They are
retained because:

* ``FlatByteMemory`` needs them internally (``load_value`` delegates to
  ``load_bytes``; the dict-compat shim delegates to the raw ``_data`` dict
  which maps addresses to plain ``int`` bytes).
* A symbolic backend may provide ``load_bytes`` as a concrete-cell fast path
  for procedure helpers that already guard on ``isinstance(v, int)``.

dict-compatibility shim  (CONCRETE-BYTE-ONLY)
----------------------------------------------
The dict surface (``__getitem__``, ``__setitem__``, ``get``, ``pop``,
``items``, ``__contains__``, ``__iter__``, ``__len__``) exists so that
``core/procedures.py`` (``_read_cstring``, ``memcpy``, ``strlen``) can index
memory exactly as if it were a ``dict[int, int]`` — **zero changes required
there**.

This shim is **concrete-byte-only**:

*  ``__getitem__`` / ``get`` return a plain ``int`` byte.  Against
   ``PagedSymbolicMemory`` they must return ``None`` (or raise) for
   symbolic cells — the procedure helpers already guard with
   ``isinstance(v, int)``, so symbolic cells are safely skipped.
*  Reads/writes through the dict shim do **not** invoke
   ``load_value`` / ``store_value``; they go straight to the raw byte
   store.  Symbolic backends that route through these shims will see only
   concrete bytes; symbolic cells are invisible to the procedure layer,
   which is intentional (procedures model concrete-world libc behaviour).
*  ``state.memory.pop(addr, None)`` (used by ``memcpy`` to clear a
   destination byte when the source byte is unknown) only clears concrete
   cells; symbolic cells in a ``PagedSymbolicMemory`` are left in place
   by a no-op ``pop``.

BN-less importability
---------------------
No ``binaryninja`` import here, at module level or otherwise.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Protocol, TypeVar, runtime_checkable

V = TypeVar("V")


@runtime_checkable
class MemoryModel(Protocol):
    """Pluggable byte-addressed memory store, parameterised by the value type.

    Implementations must be cloneable (``copy()`` returns an independent
    snapshot) so the symbex engine can fork states without aliasing memory.

    All methods below are required by the protocol.  See the module
    docstring for which are primary (domain-value level) vs secondary
    (concrete-byte fast path) vs shim (concrete-byte dict compat).
    """

    # ------------------------------------------------------------------
    # PRIMARY — domain-value load/store (used by State.load / State.store)
    # ------------------------------------------------------------------
    def load_value(
        self, addr: int, size: int, domain: Any, endianness: str = "little"
    ) -> Any:
        """Load a domain value of ``size`` bytes starting at ``addr``.

        Returns ``None`` if any byte in the range is unmapped — the caller
        (``State.load``) maps ``None`` to ``domain.undef(size)``.

        For ``FlatByteMemory`` this calls ``load_bytes`` then
        ``domain.bytes_to_value``.  For ``PagedSymbolicMemory`` it
        builds a z3 expression via concat/extract and returns a
        ``SymbolicValue`` — no ``bytes`` object is constructed.

        The ``domain`` parameter is the owning ``State``'s ``Domain[V]``
        instance.  Passing it here (rather than storing it on the memory
        object) keeps memory backends domain-agnostic and easy to test.

        ``endianness`` (``"little"`` / ``"big"``) selects the
        byte<->address mapping.  It is **defaulted to ``"little"``** so
        callers that omit it get little-endian and the domain serializers
        (``bytes_to_value`` / ``value_to_bytes``) stay LE-canonical — the
        byte order is reversed *inside the memory model* for ``"big"``, not in
        the domain.  ``State.load`` resolves it once via
        ``arch.endianness_of(state)`` and threads it here.
        """
        ...

    def store_value(
        self,
        addr: int,
        value: Any,
        size: int,
        domain: Any,
        endianness: str = "little",
    ) -> None:
        """Store a domain value of ``size`` bytes starting at ``addr``.

        For ``FlatByteMemory`` this calls ``domain.value_to_bytes`` then
        ``store_bytes`` — so storing a symbolic value into FlatByteMemory
        raises ``NotImplementedError`` via ``SymbolicDomain.value_to_bytes``
        (correct: concrete backends don't hold symbolic cells).  For
        ``PagedSymbolicMemory`` it stores z3 slices directly into
        pages without going through ``bytes``.

        The ``domain`` parameter is the owning ``State``'s ``Domain[V]``
        instance.

        ``endianness`` (``"little"`` / ``"big"``) selects the
        byte<->address mapping; see ``load_value``.  Defaults to ``"little"``.
        """
        ...

    # ------------------------------------------------------------------
    # SECONDARY — concrete-byte fast path (used internally and by symbolic
    # backends for the concrete-cell fast path in procedure helpers)
    # ------------------------------------------------------------------
    def load_bytes(self, addr: int, size: int) -> Optional[bytes]:
        """Return ``size`` consecutive concrete bytes starting at ``addr``.

        Returns ``None`` if any byte in the range is unmapped OR is a
        symbolic cell (in a ``PagedSymbolicMemory``).  Callers must treat
        ``None`` as "unavailable as concrete bytes".
        """
        ...

    def store_bytes(self, addr: int, data: bytes) -> None:
        """Write concrete bytes starting at ``addr``, one byte per cell."""
        ...

    # ------------------------------------------------------------------
    # dict-compatibility shim — CONCRETE-BYTE-ONLY
    # Required so ``core/procedures.py`` and all existing callers that
    # index ``state.memory`` as a dict are unchanged.
    # See module docstring for the exact caveats.
    # ------------------------------------------------------------------
    def __getitem__(self, addr: int) -> int:
        """Return the concrete byte at ``addr``; raise ``KeyError`` if unmapped
        or symbolic."""
        ...

    def __setitem__(self, addr: int, byte: int) -> None:
        """Store a single concrete byte at ``addr``."""
        ...

    def __contains__(self, addr: object) -> bool:
        """Return ``True`` if ``addr`` holds a concrete (mapped) byte."""
        ...

    def get(self, addr: int, default: Any = None) -> Any:
        """Return the concrete byte at ``addr``, or ``default`` if unmapped."""
        ...

    def pop(self, addr: int, *args: Any) -> Any:
        """Remove and return the concrete byte at ``addr``.

        Matches ``dict.pop(key[, default])`` semantics.  On a symbolic
        backend, ``pop`` of a symbolic cell is a no-op (returns
        ``default``).
        """
        ...

    def items(self) -> Any:
        """Return a view/iterator of ``(addr, byte)`` pairs (concrete cells
        only)."""
        ...

    def __iter__(self) -> Iterator[int]:
        """Iterate over mapped (concrete) addresses."""
        ...

    def __len__(self) -> int:
        """Return the number of mapped (concrete) bytes."""
        ...

    def __eq__(self, other: object) -> bool:
        """Support equality with another ``MemoryModel`` or a plain ``dict``."""
        ...

    # ------------------------------------------------------------------
    # Cloning
    # ------------------------------------------------------------------
    def copy(self) -> "MemoryModel":
        """Return an independent snapshot of this memory.

        Mutating the copy must NOT affect the original.  The copy must
        preserve the **backend type** — a ``PagedSymbolicMemory`` must not
        be downgraded to a ``FlatByteMemory`` on clone.

        Used by the symbex engine's ``_clone_state``:
        ``cloned.mem = state.mem.copy()``
        """
        ...


__all__ = ["MemoryModel"]
