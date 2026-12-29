"""PagedSymbolicMemory — a value-carrying memory backend for symbolic execution.

This is the core of the angr-style symbolic memory.  Where ``FlatByteMemory`` (``flat.py``)
holds only concrete ``int`` bytes and *must* refuse a symbolic store (its
``store_value`` routes through ``SymbolicDomain.value_to_bytes``, which raises on
a genuinely-symbolic value), ``PagedSymbolicMemory`` holds **concrete-or-symbolic
bytes** and stores z3 expressions directly — so a symbolic value spilled to a
concrete stack slot keeps its symbolic link across the round-trip.

It implements the **same** ``MemoryModel`` protocol as ``FlatByteMemory`` so it
drops straight into ``State.mem``; concrete emulation / taint keep using
``FlatByteMemory`` unchanged.

Cell model (byte-granular)
--------------------------
A cell is **one byte**, and is either:

* a concrete ``int`` in ``0..255`` (the common case — pre-loaded data
  segments, concrete stores), or
* a 1-byte symbolic z3 ``BitVecRef`` (an 8-bit slice of a larger symbolic
  value, produced by ``z3.Extract`` on store).

Byte granularity (rather than value-granular cells) is the faithful
choice: partial and overlapping accesses — load 2 bytes of a
4-byte symbolic store, or overwrite the middle 2 bytes — work the same way they
do for concrete memory.  Multi-byte loads ``z3.Concat`` the per-byte slices
(byte order follows the arch endianness threaded in from ``State.load`` —
little-endian by default, big-endian reverses the byte<->address mapping);
multi-byte symbolic stores ``z3.Extract`` each byte.  The cost
is more z3 nodes than a value-granular scheme; the benefit is byte-exact
fidelity matching ``FlatByteMemory``'s semantics on the concrete path.

Paging
------
Cells live in fixed-size pages (``PAGE_SIZE`` bytes) keyed by page number, so a
sparse 64-bit address space costs only the pages actually touched.  A page is a
plain ``dict[int, cell]`` keyed by in-page offset; an unmapped offset is absent
(a load of an unmapped byte makes the whole multi-byte load ``None`` →
``State.load`` maps that to ``domain.undef``, exactly like ``FlatByteMemory``).

Symbolic-address load/store (the strategy layer)
------------------------------------------------
The primary protocol methods ``load_value(addr: int, ...)`` /
``store_value(addr: int, ...)`` take an **already-concrete** int address — this
is the ``try_concretize`` fast path the IL visitors use today, and it is the
overwhelmingly common case (a seeded concrete ``rsp`` minus a constant offset
folds to a constant).  For a **genuinely-symbolic** address, the dedicated
entry points ``load_value_at_expr`` / ``store_value_at_expr`` take the raw z3
address expression and a ``ConcretizationStrategy``, resolve it against the
injected path constraints (``set_constraints``), and then delegate to the
concrete-int path.  See ``concretization.py`` for the strategy semantics; the
defaults are ``eval`` for reads and ``any`` for stores.

Constraint injection
--------------------
Strategies are solver-aware.  The
symbex driver injects the current path constraints via ``set_constraints([...])``
before stepping; ``load_value_at_expr`` / ``store_value_at_expr`` resolve against
them.  The concrete-int fast path never reads the constraints, so a concrete-only
run pays no solver cost and needs no injection.

dict-compat shim (concrete-byte-only)
-------------------------------------
Like ``FlatByteMemory``, the dict surface (``__getitem__`` / ``get`` / ``pop`` /
``items`` / ...) is exposed so ``core/procedures.py`` (``_read_cstring`` /
``memcpy`` / ``strlen``) indexes memory unchanged.  Per the ``base.py`` contract
this shim is **concrete-byte-only**: it returns concrete bytes and treats a
symbolic cell as absent (``get`` → default, ``__getitem__`` → ``KeyError``,
``__contains__`` → ``False``).  The procedure helpers already guard with
``isinstance(v, int)``, so symbolic cells are safely skipped — procedures model
concrete-world libc behaviour and never see the z3 slices.

BN-less importability
---------------------
No ``binaryninja`` import.  z3 is lazily imported via
``symbex.domain.symbolic._z3`` (the package-wide pattern), so this module imports
cleanly without the ``symbex`` extra; only methods that build/inspect z3
expressions trigger the import.
"""

from __future__ import annotations

from typing import Any, Iterator, List, Optional

from ragnar_analysis_framework.symbex.domain.symbolic import _z3
from ragnar_analysis_framework.symbex.memory.concretization import (
    AnyStrategy,
    ConcretizationStrategy,
    ConstraintContext,
    EvalStrategy,
)


def _log_debug(msg: str) -> None:
    """Route debug logs through BN's logger if available, else drop.

    Mirrors the lazy-import shim used across ``core/`` so this module stays
    importable without ``binaryninja``.
    """
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        return


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr."""
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


class PagedSymbolicMemory:
    """Byte-granular, page-backed memory holding concrete OR symbolic bytes.

    Implements the ``MemoryModel`` protocol (see ``base.py``).  Used under
    ``SymbolicDomain`` / ``ConcolicDomain``; ``FlatByteMemory`` remains the
    concrete default.

    A cell is either a concrete ``int`` byte (``0..255``) or a 1-byte z3
    ``BitVecRef``.  Multi-byte access concats/extracts via z3.
    """

    #: Bytes per page.  4 KiB matches a typical host page and keeps the page
    #: table small for the stack-slot-heavy access patterns symbex produces.
    PAGE_SIZE: int = 0x1000

    def __init__(self, *, sound_mode: bool = False) -> None:
        # page number -> { in-page offset -> cell }.  A cell is an int byte
        # or a 1-byte z3 BitVecRef.  Pages are created lazily on first write.
        self._pages: dict[int, dict[int, Any]] = {}
        # Soundness mode for symbolic-address reads.  Default False keeps the
        # cheap-but-unsound eval read default (read whatever one model picks).
        # True pins reads with AnyStrategy (addr_expr == chosen) so a later
        # read of the SAME symbolic address resolves to the same cell — the
        # same soundness property stores already have.  Writes are any in both
        # modes.
        self.sound_mode: bool = sound_mode
        self._read_strategy: ConcretizationStrategy = (
            AnyStrategy() if sound_mode else EvalStrategy()
        )
        self._write_strategy: ConcretizationStrategy = AnyStrategy()
        # Injected path constraints for symbolic-address resolution.  Empty
        # until the driver calls ``set_constraints``.  The fast (concrete-int)
        # path never reads this.
        self._ctx = ConstraintContext(constraints=[])

    # ------------------------------------------------------------------
    # Cell access (byte-granular, page-backed)
    # ------------------------------------------------------------------
    def _get_cell(self, addr: int) -> Optional[Any]:
        """Return the cell at ``addr`` (int byte or 1-byte BitVec), or ``None``.

        ``None`` means the byte is unmapped.
        """
        page = self._pages.get(addr // self.PAGE_SIZE)
        if page is None:
            return None
        return page.get(addr % self.PAGE_SIZE)

    def _set_cell(self, addr: int, cell: Any) -> None:
        """Write ``cell`` (int byte or 1-byte BitVec) at ``addr``."""
        page_no = addr // self.PAGE_SIZE
        page = self._pages.get(page_no)
        if page is None:
            page = {}
            self._pages[page_no] = page
        page[addr % self.PAGE_SIZE] = cell

    def _del_cell(self, addr: int) -> bool:
        """Delete the cell at ``addr``; return ``True`` if one was removed."""
        page = self._pages.get(addr // self.PAGE_SIZE)
        if page is None:
            return False
        return page.pop(addr % self.PAGE_SIZE, _MISSING) is not _MISSING

    # ------------------------------------------------------------------
    # PRIMARY — domain-value load/store (concrete-int address fast path)
    # ------------------------------------------------------------------
    def load_value(
        self, addr: int, size: int, domain: Any, endianness: str = "little"
    ) -> Any:
        """Load a ``size``-byte domain value starting at the concrete ``addr``.

        Returns ``None`` if any byte in ``[addr, addr+size)`` is unmapped — the
        caller (``State.load``) maps ``None`` → ``domain.undef(size)``, exactly
        like ``FlatByteMemory``.

        Fast path: if every cell in range is a concrete ``int`` byte, build the
        bytes and call ``domain.bytes_to_value`` (byte-identical to the concrete
        backend, so a concrete read under a symbolic domain still produces a
        concrete ``BitVecVal``).  Otherwise build a symbolic value by
        ``z3.Concat``-ing the per-byte slices and wrap it in the domain's value
        type via ``_wrap_expr``.

        Endianness: ``cells[i]`` is the byte at ``addr + i``.
        ``z3.Concat`` builds its result most-significant-operand-first.

        * **little-endian** (default): ``cells[0]`` is the LSB, so the MSB
          (``cells[-1]``) must come first → ``Concat(reversed(byte_exprs))``.
          The concrete fast path hands ``bytes(cells)`` straight to the
          LE-canonical ``bytes_to_value``.
        * **big-endian**: ``cells[0]`` is the MSB and already sits first, so
          ``Concat(byte_exprs)`` (no reversal).  The concrete fast path reverses
          ``data`` before the LE-canonical ``bytes_to_value`` (same as
          ``FlatByteMemory``).
        """
        cells: List[Any] = []
        all_concrete = True
        for i in range(size):
            cell = self._get_cell(addr + i)
            if cell is None:
                return None  # unmapped byte → whole load is undef
            cells.append(cell)
            if not isinstance(cell, int):
                all_concrete = False

        big_endian = endianness == "big"

        if all_concrete:
            # Concrete fast path — identical to FlatByteMemory.
            data = bytes(cells)
            if big_endian:
                data = data[::-1]  # cells[0] is the MSB on BE
            return domain.bytes_to_value(data, size)

        # Symbolic path: Concat the per-byte z3 slices.  z3's Concat is
        # most-significant-operand-first.  LE: cells[0] is the LSB → reverse so
        # the MSB leads.  BE: cells[0] is the MSB → it already leads, no reverse.
        z3 = _z3()
        byte_exprs: List[Any] = []
        for cell in cells:
            if isinstance(cell, int):
                byte_exprs.append(z3.BitVecVal(cell, 8))
            else:
                byte_exprs.append(cell)
        if size == 1:
            expr = byte_exprs[0]
        elif big_endian:
            expr = z3.Concat(byte_exprs)
        else:
            expr = z3.Concat(list(reversed(byte_exprs)))
        return _wrap_expr(domain, expr, size)

    def store_value(
        self,
        addr: int,
        value: Any,
        size: int,
        domain: Any,
        endianness: str = "little",
    ) -> None:
        """Store a ``size``-byte domain value starting at the concrete ``addr``.

        If the value concretizes via ``domain.try_concretize`` (concrete value,
        e.g. a ``BitVecVal`` or a plain int), store concrete int bytes — keeping
        the page concrete-byte-readable for the procedure helpers.  Otherwise the
        value is genuinely symbolic: ``z3.Extract`` each byte as a 1-byte slice
        and store the slices directly.  This is the operation ``FlatByteMemory``
        cannot do (it raises via ``value_to_bytes``); here it round-trips.

        Endianness: the per-byte slice ``Extract(8*i+7, 8*i, expr)`` is
        always the ``i``-th LSB of the value (bit-position is fixed).  What
        endianness changes is *where that byte lands*:

        * **little-endian** (default): the ``i``-th LSB goes at ``addr + i``.
        * **big-endian**: the MSB goes at the lowest address, so the ``i``-th
          LSB goes at ``addr + (size-1-i)``.

        The concrete fast path mirrors this by reversing the LE byte list before
        the ``addr + i`` writes when big-endian — identical to ``FlatByteMemory``.
        """
        big_endian = endianness == "big"
        concrete = _try_concretize(domain, value)
        if concrete is not None:
            # Concrete value (even under a symbolic domain): store int bytes so
            # the cells stay readable through the dict-compat shim.  to_bytes
            # "little" yields data[i] = i-th LSB; for BE reverse so the MSB
            # lands at the lowest address (same as FlatByteMemory).
            data = (concrete & ((1 << (size * 8)) - 1)).to_bytes(size, "little")
            if big_endian:
                data = data[::-1]
            for i, b in enumerate(data):
                self._set_cell(addr + i, b)
            return

        # Genuinely-symbolic value: extract each byte as a 1-byte z3 slice.
        z3 = _z3()
        expr = _value_expr(value)
        if expr is None:
            # Domain has no symbolic expression to extract (shouldn't happen for
            # SymbolicValue/ConcolicValue, but degrade safely rather than crash).
            _log_warn(
                "PagedSymbolicMemory.store_value: value has no concrete int and "
                "no symbolic expr; skipping store"
            )
            return
        # Ensure the expr is exactly size*8 bits wide before slicing.
        expr = _fit_width(expr, size)
        for i in range(size):
            # Byte i is bits [8*i+7 : 8*i] — the i-th LSB of the value.
            byte_slice = z3.Extract(8 * i + 7, 8 * i, expr)
            # LE: i-th LSB at addr+i.  BE: MSB at the lowest address, so the
            # i-th LSB lands at addr + (size-1-i).
            dst = addr + (size - 1 - i) if big_endian else addr + i
            self._set_cell(dst, byte_slice)

    # ------------------------------------------------------------------
    # SYMBOLIC-ADDRESS load/store (strategy layer)
    #
    # These are NOT part of the base MemoryModel protocol — the protocol's
    # load_value/store_value take a concrete int addr (the try_concretize
    # fast path).  When the address is genuinely symbolic, the symbex driver
    # / IL visitor calls these with the raw z3 address expr + a strategy.
    # ------------------------------------------------------------------
    def set_constraints(self, constraints: List[Any]) -> None:
        """Inject the current path constraints for symbolic-address resolution.

        ``constraints`` is a list of z3 ``BoolRef`` conjuncts (the path
        condition flattened).  The symbex driver calls this before stepping a
        path.
        """
        self._ctx = ConstraintContext(constraints=list(constraints))

    @property
    def read_strategy(self) -> ConcretizationStrategy:
        """The default strategy for symbolic-address reads (``eval``)."""
        return self._read_strategy

    @read_strategy.setter
    def read_strategy(self, strat: ConcretizationStrategy) -> None:
        self._read_strategy = strat

    @property
    def write_strategy(self) -> ConcretizationStrategy:
        """The default strategy for symbolic-address writes (``any``)."""
        return self._write_strategy

    @write_strategy.setter
    def write_strategy(self, strat: ConcretizationStrategy) -> None:
        self._write_strategy = strat

    def load_value_at_expr(
        self,
        addr_expr: Any,
        size: int,
        domain: Any,
        *,
        strategy: Optional[ConcretizationStrategy] = None,
        endianness: str = "little",
    ) -> tuple[Any, List[Any]]:
        """Load from a genuinely-symbolic address via a concretization strategy.

        Resolves ``addr_expr`` (a raw z3 ``BitVecRef``) against the injected
        path constraints using ``strategy`` (default: ``eval`` for reads), then
        delegates to the concrete-int ``load_value``.

        ``endianness`` (``"little"``/``"big"``) is forwarded to ``load_value``
        so a multi-byte symbolic-address read lays out bytes the same way the
        concrete-address path (``State.load``) does — without it, a BE target
        would silently read this path little-endian and disagree with every
        concrete-address access.

        Returns ``(value, extra_constraints)``: the loaded domain value (or
        ``None`` when the address is unsatisfiable / the resolved cell is
        unmapped, so the caller maps to ``undef``), plus any constraints the
        strategy wants folded into the path condition (empty for ``eval``).
        """
        strat = strategy or self._read_strategy
        resolution = strat.resolve(addr_expr, size, self._ctx)
        if not resolution.addresses:
            _log_debug(
                "PagedSymbolicMemory.load_value_at_expr: address unsatisfiable "
                f"under path constraints (strategy={strat.name}); undef"
            )
            return None, []
        # Reads use one resolved address (eval/any/min/max return one; all
        # returns several — for a read we take the first and let a future
        # multiplexing caller iterate the rest via the strategy directly).
        chosen = resolution.addresses[0]
        return (
            self.load_value(chosen, size, domain, endianness),
            list(resolution.constraints),
        )

    def store_value_at_expr(
        self,
        addr_expr: Any,
        value: Any,
        size: int,
        domain: Any,
        *,
        strategy: Optional[ConcretizationStrategy] = None,
        endianness: str = "little",
    ) -> List[Any]:
        """Store to a genuinely-symbolic address via a concretization strategy.

        Resolves ``addr_expr`` with ``strategy`` (default: ``any`` for stores —
        which pins the address with ``addr_expr == chosen``), stores ``value``
        at the resolved concrete address, and returns the pin constraint(s) for
        the caller to fold into the path condition so every later access of this
        symbolic address lands on the same cell.

        ``endianness`` is forwarded to ``store_value`` so a multi-byte
        symbolic-address store lays out bytes consistently with the
        concrete-address path on a BE target.

        Returns the list of constraints to add (empty if the address was
        unsatisfiable, in which case nothing was stored).
        """
        strat = strategy or self._write_strategy
        resolution = strat.resolve(addr_expr, size, self._ctx)
        if not resolution.addresses:
            _log_debug(
                "PagedSymbolicMemory.store_value_at_expr: address unsatisfiable "
                f"under path constraints (strategy={strat.name}); no-op store"
            )
            return []
        chosen = resolution.addresses[0]
        self.store_value(chosen, value, size, domain, endianness)
        return list(resolution.constraints)

    # ------------------------------------------------------------------
    # SECONDARY — concrete-byte fast path
    # ------------------------------------------------------------------
    def load_bytes(self, addr: int, size: int) -> Optional[bytes]:
        """Return ``size`` consecutive concrete bytes, or ``None``.

        ``None`` if any byte in range is unmapped OR symbolic — callers must
        treat ``None`` as "unavailable as concrete bytes".  This is what lets
        procedure helpers fall back gracefully when a buffer is symbolic.
        """
        out = bytearray()
        for i in range(size):
            cell = self._get_cell(addr + i)
            if not isinstance(cell, int):
                return None  # unmapped or symbolic
            out.append(cell)
        return bytes(out)

    def store_bytes(self, addr: int, data: bytes) -> None:
        """Write concrete bytes, one int byte per cell."""
        for i, b in enumerate(data):
            self._set_cell(addr + i, b)

    # ------------------------------------------------------------------
    # dict-compatibility shim (CONCRETE-BYTE-ONLY — see base.py docstring)
    # Symbolic cells are invisible here: __getitem__ raises KeyError,
    # get returns the default, __contains__ is False, pop is a no-op.
    # ------------------------------------------------------------------
    def __getitem__(self, addr: int) -> int:
        cell = self._get_cell(addr)
        if not isinstance(cell, int):
            raise KeyError(addr)
        return cell

    def __setitem__(self, addr: int, byte: int) -> None:
        self._set_cell(addr, byte)

    def __contains__(self, addr: object) -> bool:
        if not isinstance(addr, int):
            return False
        return isinstance(self._get_cell(addr), int)

    def get(self, addr: int, default: Any = None) -> Any:
        cell = self._get_cell(addr)
        if isinstance(cell, int):
            return cell
        return default

    def pop(self, addr: int, *args: Any) -> Any:
        """Remove and return the concrete byte at ``addr`` (dict.pop semantics).

        A symbolic cell is treated as absent: ``pop`` of a symbolic cell is a
        no-op that returns the default (or raises ``KeyError`` if no default was
        given), matching the base.py contract.  This is what ``memcpy`` relies
        on when clearing a destination byte whose source is unknown.
        """
        cell = self._get_cell(addr)
        if isinstance(cell, int):
            self._del_cell(addr)
            return cell
        if args:
            return args[0]
        raise KeyError(addr)

    def items(self) -> Any:
        """Yield ``(addr, byte)`` for concrete cells only."""
        for page_no, page in self._pages.items():
            base = page_no * self.PAGE_SIZE
            for off, cell in page.items():
                if isinstance(cell, int):
                    yield (base + off, cell)

    def __iter__(self) -> Iterator[int]:
        """Iterate over addresses of concrete (mapped) bytes."""
        for page_no, page in self._pages.items():
            base = page_no * self.PAGE_SIZE
            for off, cell in page.items():
                if isinstance(cell, int):
                    yield base + off

    def __len__(self) -> int:
        """Number of concrete (mapped) bytes."""
        total = 0
        for page in self._pages.values():
            for cell in page.values():
                if isinstance(cell, int):
                    total += 1
        return total

    def keys(self) -> Any:
        return list(self.__iter__())

    def values(self) -> Any:
        return [c for c in self._iter_concrete_cells()]

    def _iter_concrete_cells(self) -> Iterator[int]:
        for page in self._pages.values():
            for cell in page.values():
                if isinstance(cell, int):
                    yield cell

    def __eq__(self, other: object) -> bool:
        """Equality over the full cell map (concrete AND symbolic cells).

        Two ``PagedSymbolicMemory`` instances are equal iff every page/offset
        holds an equal cell.  z3 expressions compare by structural identity
        under ``==`` only via ``.eq``; we use ``is`` / ``int`` equality and fall
        back to z3's ``.eq`` for BitVec cells so a copied page compares equal to
        its source.  Comparing against a plain dict checks the concrete-byte
        projection (so ``mem == {}`` is true for an empty / all-symbolic-free
        memory), matching ``FlatByteMemory`` test expectations.
        """
        if isinstance(other, PagedSymbolicMemory):
            return self._cell_map() == other._cell_map()
        if isinstance(other, dict):
            return dict(self.items()) == other
        return NotImplemented

    def _cell_map(self) -> dict[int, Any]:
        """Flatten pages to a single ``{addr: cell}`` dict for comparison.

        Symbolic cells are keyed by their z3 ``.sexpr()`` so structurally-equal
        expressions (e.g. a cell and its copy) compare equal — z3's ``==``
        builds a new expression rather than returning a Python bool.
        """
        flat: dict[int, Any] = {}
        for page_no, page in self._pages.items():
            base = page_no * self.PAGE_SIZE
            for off, cell in page.items():
                if isinstance(cell, int):
                    flat[base + off] = cell
                else:
                    flat[base + off] = ("sym", cell.sexpr())
        return flat

    def __repr__(self) -> str:
        n_concrete = len(self)
        n_pages = len(self._pages)
        return (
            f"PagedSymbolicMemory(pages={n_pages}, concrete_bytes={n_concrete})"
        )

    # ------------------------------------------------------------------
    # Cell-level copy (avoids double-Extract on symbolic-stdin read path)
    # ------------------------------------------------------------------
    def copy_cell(self, dst: int, src: int) -> None:
        """Copy the cell at ``src`` to ``dst`` without re-extracting.

        This is the O(1) fast-path used by ``SimReadPosix._fill_from_posix_or_mem``
        to move an already-sliced 1-byte symbolic cell (e.g. ``Extract(7,0,bvs)``)
        to a new address without wrapping it in another ``Extract``.  A naive
        round-trip through ``load_value`` / ``store_value`` would produce
        ``Extract(7,0, Extract(7,0, bvs))`` — semantically equivalent but doubles
        the AST node count per byte, creating needless z3 bloat for long symbolic
        stdin sequences.

        If ``src`` is unmapped the destination cell is left unchanged (not
        cleared).  If ``src`` holds a concrete int byte the copy is also
        concrete — no z3 allocation at all.
        """
        cell = self._get_cell(src)
        if cell is not None:
            self._set_cell(dst, cell)

    # ------------------------------------------------------------------
    # Cloning — preserves backend type AND page independence
    # ------------------------------------------------------------------
    def copy(self) -> "PagedSymbolicMemory":
        """Return an independent ``PagedSymbolicMemory`` snapshot.

        Pages are deep-copied (a fresh outer dict and a fresh inner dict per
        page) so mutating the clone's cells — adding, overwriting, deleting —
        cannot affect the original, and vice versa.  Cell *values* are immutable
        (``int`` bytes and frozen z3 ``BitVecRef`` slices), so per-page
        ``dict(...)`` is a true deep copy of the cell contents.

        The clone preserves the active strategies; it does NOT carry over the
        injected constraints (each path injects its own via ``set_constraints``
        before stepping, so copying them would risk a stale path condition
        leaking into a fork).
        """
        clone = PagedSymbolicMemory(sound_mode=self.sound_mode)
        clone._pages = {
            page_no: dict(page) for page_no, page in self._pages.items()
        }
        clone._read_strategy = self._read_strategy
        clone._write_strategy = self._write_strategy
        # Intentionally NOT copying self._ctx — see docstring.
        return clone


# Sentinel for "cell absent" in _del_cell (None is a valid... no, cells are
# never None, but a distinct sentinel keeps the intent unambiguous).
_MISSING = object()


# ----------------------------------------------------------------------
# Domain-agnostic helpers — pull a concrete int / z3 expr out of a value
# without knowing whether it's a SymbolicValue, ConcolicValue, or int.
# ----------------------------------------------------------------------
def _try_concretize(domain: Any, value: Any) -> Optional[int]:
    """Return ``value`` as a concrete int if possible, else ``None``.

    Delegates to ``domain.try_concretize`` when the domain provides it (every
    symbolic-capable domain does).  Falls back to treating a plain Python int
    as already-concrete so this works under ``ConcreteDomain`` too (where a
    ``PagedSymbolicMemory`` would be unusual but must not crash).
    """
    try_conc = getattr(domain, "try_concretize", None)
    if try_conc is not None:
        try:
            return try_conc(value)
        except Exception:  # pragma: no cover - defensive
            pass
    if isinstance(value, int):
        return value
    return None


def _value_expr(value: Any) -> Optional[Any]:
    """Extract the z3 ``BitVecRef`` from a domain value, or ``None``.

    Handles ``SymbolicValue`` (``.expr``) and ``ConcolicValue`` (``.symbolic``).
    Returns ``None`` if neither attribute is present or holds an expression.
    """
    expr = getattr(value, "expr", None)
    if expr is not None:
        return expr
    expr = getattr(value, "symbolic", None)
    if expr is not None:
        return expr
    return None


def _fit_width(expr: Any, size: int) -> Any:
    """Return ``expr`` resized to exactly ``size*8`` bits.

    Symbolic values can carry a z3 expr whose actual width has drifted from the
    declared byte-size (see ``resize_expr``).
    Before slicing per-byte we normalise: zero-extend if narrower, ``Extract``
    the low bits if wider, so ``Extract(8*i+7, 8*i, expr)`` is always in range.
    """
    z3 = _z3()
    want = size * 8
    have = expr.size()
    if have == want:
        return expr
    if have < want:
        return z3.ZeroExt(want - have, expr)
    return z3.Extract(want - 1, 0, expr)


def _wrap_expr(domain: Any, expr: Any, size: int) -> Any:
    """Wrap a raw z3 ``expr`` in the domain's value type.

    For ``SymbolicDomain`` the value is ``SymbolicValue(expr, size)``.

    For ``ConcolicDomain``: ``PagedSymbolicMemory`` is **currently only
    routed under SymbolicDomain / the symbex driver** (``symbex/driver.py``).
    Concolic execution (``symbex/concolic.py``) still uses ``FlatByteMemory``
    and does NOT use ``PagedSymbolicMemory``.
    The ``ConcolicDomain`` branch below is **forward-prep**
    only: it handles the case where a future caller wires ``PagedSymbolicMemory``
    under ``ConcolicDomain``.  The returned ``ConcolicValue(concrete=0,
    symbolic=expr, size=size)`` has no concrete ground truth (no single
    concrete component is available from a symbolic-memory load), so
    ``is_true`` on such a value reads 0 — a known limitation while concolic
    execution does not use this memory model.

    Falls back to ``SymbolicValue`` for any unrecognised domain type (the
    symbolic case is the one this memory model currently serves).
    """
    # Import locally to keep module-level import graph minimal and BN-less.
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

    domain_name = type(domain).__name__
    if domain_name == "ConcolicDomain":
        # Forward-prep: build a ConcolicValue with no concrete ground truth
        # (use 0).  Concolic is NOT routed through PagedSymbolicMemory;
        # this branch exists only for a future caller that wires it up.
        from ragnar_analysis_framework.symbex.domain.concolic import ConcolicValue

        return ConcolicValue(concrete=0, symbolic=expr, size=size)
    return SymbolicValue(expr=expr, size=size)


__all__ = ["PagedSymbolicMemory"]
