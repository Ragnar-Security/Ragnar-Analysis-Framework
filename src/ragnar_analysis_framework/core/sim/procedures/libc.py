"""Expanded libc SimProcedures — modelled as SimProcedure subclasses.

This module provides the libc procedures that are NOT already in the
``ProcedureSummary``-style ``default_registry()`` (puts/printf/malloc/free/
memcpy/strlen/exit stay there as-is — they pass existing tests and must not
regress).  New procedures here subclass ``SimProcedure`` and can be layered
on top of the default registry via ``add_expanded_libc(registry)``.

Each procedure's *symbolic policy* (what it does when an argument or memory
cell is not a concrete int) is documented in its docstring.

Procedures implemented here
---------------------------
    strcmp(s1, s2)
    strncmp(s1, s2, n)
    strcpy(dst, src)
    strncpy(dst, src, n)
    memset(ptr, c, n)
    atoi(s)
    read(fd, buf, count)
    write(fd, buf, count)

Symbolic-policy summary table
------------------------------
+----------+-----------------------+-------------------------------------+
| proc     | concrete path         | symbolic / non-concrete fallback    |
+----------+-----------------------+-------------------------------------+
| strcmp   | byte-by-byte compare, | concrete ptrs + symbolic bytes →    |
|          | returns -1/0/+1       | CONSTRAINT-LINKED z3 If-tree over   |
|          |                       | the per-byte values (≤ MAX_LEN);    |
|          |                       | symbolic PTR → UNCONSTRAINED BVS    |
|          |                       | (see CONSTRAINT-LINKED note below)  |
+----------+-----------------------+-------------------------------------+
| strncmp  | same up to n bytes    | same as strcmp, bounded min(n,      |
|          |                       | MAX_LEN)                            |
+----------+-----------------------+-------------------------------------+
| strcpy   | copies bytes, returns | no-op + undef return when dst or    |
|          | dst ptr               | src non-concrete                    |
+----------+-----------------------+-------------------------------------+
| strncpy  | copies ≤n bytes,      | no-op + undef when ptrs/n           |
|          | leaves dst unmapped   | non-concrete; symbolic src byte →   |
|          | where src symbolic,   | destination cell left UNMAPPED      |
|          | returns dst           | (not NUL-padded — value unknown)    |
+----------+-----------------------+-------------------------------------+
| memset   | fills n bytes of *ptr | no-op fill + undef return when any  |
|          | with (c & 0xFF),      | arg non-concrete; c must be int     |
|          | returns ptr           |                                     |
+----------+-----------------------+-------------------------------------+
| atoi     | parses ASCII decimal  | returns BVS("atoi_ret_N", 32) if   |
|          | int from C string,    | ptr non-concrete or string not      |
|          | returns 32-bit int    | mapped; else 0.  Guard: '0'–'9'    |
|          |                       | only (not Unicode digits).          |
+----------+-----------------------+-------------------------------------+
| read     | fills buf with        | on FlatByteMemory (concrete-only    |
|          | symbolic bytes via    | backend): writes concrete 0x00.     |
|          | state.store() /       | on PagedSymbolicMemory: writes      |
|          | domain.const(); on    | fresh BVS per byte via state.store. |
|          | concrete domain:      | If buf/count non-concrete: no-op,   |
|          | writes concrete 0     | returns 0.                          |
+----------+-----------------------+-------------------------------------+
| write    | no-op (ignores fd/    | same no-op; counts bytes written    |
|          | output model); returns | = count if concrete, else 0         |
|          | count of bytes        |                                     |
+----------+-----------------------+-------------------------------------+

CONSTRAINT-LINKED strcmp/strncmp over symbolic buffers
----------------------------------------------------------------------
When BOTH pointers are concrete int addresses but the buffer *content* is
symbolic (the common ``read()`` → ``strcmp()`` case under symbolic execution),
``strcmp``/``strncmp`` now build a **constraint-linked** bounded z3 ``If``-tree
over the per-byte values (``_strcmp_expr``, capped at ``MAX_LEN`` bytes).  The
returned ``SymbolicValue`` HAS an algebraic relationship to the actual buffer
bytes, so z3 can solve for the concrete input that makes the comparison return
0 — the dataflow is preserved, not severed.  Symbolic bytes are read through
``core.procedures._read_sym_byte`` (the dict-compat shim returns ``None`` for a
symbolic cell, so the raw ``PagedSymbolicMemory._get_cell`` is used instead).

Unconstrained fallback (documented over-approximation): when a *pointer* is
genuinely symbolic (not a concrete address), or a byte in range is genuinely
unmapped, or the comparison exceeds ``MAX_LEN``, the procedures fall back to a
FRESH UNCONSTRAINED ``BVS("strcmp_ret_N", 32)``.  That BVS has no link to the
buffer bytes — z3 reports both ``result == 0`` and ``result != 0`` satisfiable.
This is SOUND (over-approximation, no missed paths) but incomplete.

Symbolic interactions with memory backends
------------------------------------------
Memory-writing procedures (``memcpy`` in procedures.py, ``memset``,
``strcpy``, ``strncpy``, ``read`` here) MUST write only through the typed
value path — ``state.store(addr, domain_value, size)`` or the dict-compat
shim ``state.memory[addr] = concrete_int``.  They must NEVER write a raw
z3 expression through ``state.memory[addr] = z3_expr`` — the dict-compat
shim of ``FlatByteMemory`` accepts any object without complaint, so a z3
expr injected there will crash the next ``state.load()`` with a TypeError
when it tries to interpret the expression as a byte.

``read`` detects the memory backend: on ``PagedSymbolicMemory`` it writes
each byte as a 1-byte domain value (``state.store(addr, sym_val, 1)``);
on any other backend it writes a concrete ``0x00`` byte.  This is the
correct seam: ``FlatByteMemory`` (concrete runs) gets zero-filled input;
``PagedSymbolicMemory`` (symbolic runs) gets genuinely-symbolic bytes that
are loadable and can branch.

``atoi`` reads via ``state.memory.get(addr)`` — concrete bytes are returned;
symbolic cells return ``None`` from the ``PagedSymbolicMemory`` dict-compat
shim, so ``atoi`` treats symbolic buffer content as "unmapped" and falls back
to its symbolic policy.  ``strcmp``/``strncmp`` take the concrete fast path the
same way, but on a symbolic cell (with concrete pointers) they reach the raw
cell via ``_read_sym_byte`` to build the constraint-linked model described
above, instead of falling back.

BN-less importability
---------------------
z3 is imported lazily (``_try_z3``) — the module imports without z3; only the
symbolic-return fallbacks and ``read``'s symbolic-fill path need it, and they
are guarded so the module imports cleanly in concrete-only environments.
"""

from __future__ import annotations

from typing import Any, Optional

from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    _ptr_size,
    _read_cstring,
    _read_sym_byte,
)
from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure


#: Default bound for the constraint-linked string models.  Beyond this many
#: bytes the ``If``-tree is capped (treated as equal / exhausted) and, for the
#: pointer-non-concrete case, the unconstrained-BVS fallback applies.  64 bytes
#: comfortably covers typical CTF flag comparisons while keeping the z3 node
#: count bounded.
MAX_LEN: int = 64


# ----------------------------------------------------------------------
# z3 lazy import helper (module-local, mirrors the pattern in symbolic.py)
# ----------------------------------------------------------------------
def _try_z3() -> Optional[Any]:
    """Return the z3 module, or None if not installed."""
    try:
        import z3
        return z3
    except ImportError:
        return None


# ----------------------------------------------------------------------
# Helpers shared across procedures
# ----------------------------------------------------------------------

def _concrete_int(v: Any) -> Optional[int]:
    """Return ``v`` as a plain Python int, or ``None`` if it's symbolic/undef."""
    if isinstance(v, int):
        return v
    return None


def _concrete_ptr(state: Any, v: Any) -> Optional[int]:
    """Return ``v`` as a concrete pointer int, or ``None``.

    On a real-binary symbolic run, pointer arguments arrive as a
    ``SymbolicValue`` wrapping a concrete ``BitVecVal`` (the address folded to
    a constant), NOT a Python ``int`` — so the bare ``_concrete_int`` check
    fails on them.  This helper first tries ``_concrete_int`` (plain int /
    concrete fast path), then falls back to ``state.domain.try_concretize``,
    which resolves a ``SymbolicValue(BitVecVal)`` to its ``int`` address.
    Returns ``None`` only for a genuinely-symbolic pointer.
    """
    direct = _concrete_int(v)
    if direct is not None:
        return direct
    try_conc = getattr(state.domain, "try_concretize", None)
    if try_conc is None:
        return None
    try:
        c = try_conc(v)
    except Exception:  # pragma: no cover - defensive
        return None
    if c is None:
        return None
    try:
        return int(c)
    except Exception:  # pragma: no cover - defensive
        return None


def _symbolic_int_result(name: str, bits: int = 32) -> Any:
    """Return a fresh z3 BVS with ``name`` and ``bits`` width, or None if no z3."""
    z3 = _try_z3()
    if z3 is None:
        return None
    return z3.BitVec(name, bits)


# ----------------------------------------------------------------------
# Constraint-linked string models
#
# When both pointers are concrete int addresses but the buffer content is
# symbolic, build a bounded z3 expression that links the result to the actual
# per-byte values — instead of a fresh unconstrained BVS that severs the
# read() -> strcmp() dataflow.  Analogous to angr's claripy string ops.
# ----------------------------------------------------------------------

def _strcmp_expr(state: Any, p1: int, p2: int, n: Optional[int]) -> Optional[Any]:
    """Build a constraint-linked z3 expr for ``strcmp(p1, p2)`` / ``strncmp``.

    Reads up to ``min(n, MAX_LEN)`` (or ``MAX_LEN`` when ``n`` is ``None``)
    bytes from each buffer via :func:`_read_sym_byte` — concrete bytes become
    ``BitVecVal``, symbolic cells contribute their z3 slice, so the returned
    expression has a real algebraic relationship to the input.

    Encodes C ``strcmp`` semantics as a nested ``If``-tree built from the back
    forward.  At byte position ``i``::

        If(ULT(b1_i, b2_i), -1,
           If(UGT(b1_i, b2_i), +1,
              If(b1_i == 0,    0,        # both equal AND NUL → strings equal
                 rest_{i+1})))           # equal-and-not-NUL → keep scanning

    Bytes compare *unsigned* (``unsigned char`` per the C standard).  The base
    case (past the bound, or past ``n`` for ``strncmp``) is ``0`` — the bounded
    over-approximation: two buffers that agree on every byte up to the bound are
    treated as equal.  Returns a 32-bit ``BitVecRef``.

    Returns ``None`` if z3 is unavailable, or if the *first* byte of either
    buffer is genuinely unmapped (no content to model — the caller falls back
    to its concrete / unconstrained policy).

    Unmapped-byte handling (correctness, NOT a terminator)
    ------------------------------------------------------
    An unmapped byte is NOT a string terminator — treating it as ``0`` (equal)
    would manufacture a spurious ``==0`` win at an UNKNOWN tail, making an
    unknown tail indistinguishable from a proven-equal one.  Instead:

    * **One side unmapped, the other side still mapped**: mint a FRESH 8-bit z3
      BVS for the unmapped side (it models genuinely-unknown memory — e.g. bytes
      beyond a ``read()``'s ``count``), persist it into that cell so the model
      stays *linked* (a later access reads the same variable), and CONTINUE the
      comparison against the still-known byte.  ``==0`` then requires that fresh
      byte to equal the known comparand, exactly as real ``strcmp`` would.
    * **Both sides unmapped**: the tail is genuinely unknown — stop and, if we
      have NO prior pair, return ``None`` so the caller takes its documented
      unconstrained-BVS fallback.  With prior pairs, the bytes-so-far still bound
      the model (the both-unmapped tail contributes nothing knowable).

    The only genuine terminators that justify the ``0`` (equal) base case are a
    NUL reached on a MAPPED byte (handled by the ``If(b1==0, 0, …)`` node inside
    the tree), the ``n``-bound for strncmp, and the ``MAX_LEN`` cap.
    """
    z3 = _try_z3()
    if z3 is None:
        return None

    limit = MAX_LEN if n is None else min(n, MAX_LEN)
    if limit <= 0:
        # strncmp(_, _, 0) compares nothing → equal.
        return z3.BitVecVal(0, 32)

    # Persist a freshly-minted byte into an unmapped cell when the backend can
    # hold a symbolic cell, so the model stays linked to memory (the test can
    # then pin the same variable).  Concrete-only backends never produce a
    # symbolic cell, so this is a no-op seam there.
    set_cell = getattr(getattr(state, "mem", None), "_set_cell", None)
    fresh_idx = 0

    def _mint_fresh() -> Any:
        nonlocal fresh_idx
        fresh_idx += 1
        return z3.BitVec(f"strcmp_unmapped_{id(state):x}_{fresh_idx}", 8)

    # Read byte pairs up to the bound.  When exactly one side is unmapped, mint a
    # fresh BVS for it and keep going; when BOTH sides are unmapped the tail is
    # truly unknown, so stop here.  Bail to the caller's fallback only if we
    # never read (or synthesised) a single pair.
    pairs: list[tuple[Any, Any]] = []
    for i in range(limit):
        b1 = _read_sym_byte(state, p1 + i)
        b2 = _read_sym_byte(state, p2 + i)
        if b1 is None and b2 is None:
            break  # both sides unknown → genuinely-unknown tail; bound here
        if b1 is None:
            b1 = _mint_fresh()
            if set_cell is not None:
                set_cell(p1 + i, b1)
        elif b2 is None:
            b2 = _mint_fresh()
            if set_cell is not None:
                set_cell(p2 + i, b2)
        pairs.append((b1, b2))
    if not pairs:
        return None

    neg_one = z3.BitVecVal(-1, 32)
    pos_one = z3.BitVecVal(1, 32)
    zero = z3.BitVecVal(0, 32)
    zero8 = z3.BitVecVal(0, 8)

    # Base case past the bound: equal (the documented bounded approximation,
    # justified only by a genuine terminator — the n-bound or the MAX_LEN cap).
    expr = zero
    for b1, b2 in reversed(pairs):
        expr = z3.If(
            z3.ULT(b1, b2),
            neg_one,
            z3.If(
                z3.UGT(b1, b2),
                pos_one,
                # b1 == b2 here.  For strncmp the NUL short-circuit still
                # applies (C stops at the terminator within n), so keep it.
                z3.If(b1 == zero8, zero, expr),
            ),
        )
    return expr


# ----------------------------------------------------------------------
# strcmp(s1, s2) → int32
# ----------------------------------------------------------------------
class SimStrcmp(SimProcedure):
    """Model for ``strcmp(s1, s2)``.

    Concrete path: byte-by-byte comparison up to the first NUL or mismatch.
    Returns -1 / 0 / +1 as a 32-bit value to match the C ABI.

    Constraint-linked symbolic path: when both pointers are
    concrete int addresses but the buffer content is symbolic, builds a bounded
    z3 ``If``-tree over the per-byte values (``_strcmp_expr``, ≤ ``MAX_LEN``
    bytes) and returns it as ``SymbolicValue(expr, size=4)``.  This result is
    CONSTRAINED — ``result == 0`` is satisfiable exactly when every byte up to a
    NUL is equal, so z3 can solve for the input making strcmp return 0.  The
    ``read()`` → ``strcmp()`` dataflow is preserved.

    Unconstrained fallback: if either pointer is genuinely non-concrete, or a
    byte is genuinely unmapped, returns a fresh ``BVS("strcmp_ret_<n>", 32)``
    when z3 is available, else ``domain.undef(4)``.  No crash; no silent zero.
    This fallback BVS has NO algebraic link to the buffer bytes (sound
    over-approximation — both ``result == 0`` and ``result != 0`` satisfiable).
    """

    name = "strcmp"
    arity = 2

    _counter: int = 0

    def run(self, s1: Any, s2: Any) -> Any:
        p1 = _concrete_ptr(self.state, s1)
        p2 = _concrete_ptr(self.state, s2)
        if p1 is not None and p2 is not None:
            result = self._compare(p1, p2, None)
            if result is not None:
                return self.ret(self.state.domain.const(result, 4))
            # Concrete fast path hit a symbolic cell.  Both pointers are
            # concrete addresses, so build a constraint-linked z3 model over
            # the per-byte (symbolic) values rather than severing the dataflow
            # with an unconstrained BVS.
            expr = _strcmp_expr(self.state, p1, p2, None)
            if expr is not None:
                from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
                _log_debug(
                    "procedures.strcmp: symbolic buffer content with concrete "
                    "ptrs; returning constraint-linked z3 model"
                )
                return self.ret(SymbolicValue(expr=expr, size=4))
        # Symbolic-pointer / unmapped fallback (unconstrained — documented).
        SimStrcmp._counter += 1
        sym = _symbolic_int_result(f"strcmp_ret_{SimStrcmp._counter}")
        if sym is not None:
            _log_debug(
                f"procedures.strcmp: non-concrete or unmapped arg(s); "
                f"returning symbolic BVS(strcmp_ret_{SimStrcmp._counter},32)"
            )
            return self.ret(sym)
        _log_debug("procedures.strcmp: non-concrete arg(s) and no z3; returning undef")
        return self.ret(self.state.domain.undef(4))

    def _compare(self, p1: int, p2: int, n: Optional[int]) -> Optional[int]:
        """Do the actual byte-by-byte comparison; return -1/0/+1 or None."""
        limit = n if n is not None else 256
        for i in range(limit):
            b1 = self.state.memory.get(p1 + i)
            b2 = self.state.memory.get(p2 + i)
            if b1 is None or b2 is None:
                return None  # unmapped → fallback
            if not isinstance(b1, int) or not isinstance(b2, int):
                return None  # symbolic cell → fallback
            if b1 < b2:
                return -1
            if b1 > b2:
                return 1
            if b1 == 0:  # both NUL — equal
                return 0
        # Exhausted limit without NUL → treat as equal for bounded model.
        return 0


# ----------------------------------------------------------------------
# strncmp(s1, s2, n) → int32
# ----------------------------------------------------------------------
class SimStrncmp(SimStrcmp):
    """Model for ``strncmp(s1, s2, n)``.

    Concrete path: byte-by-byte comparison up to ``n`` bytes or NUL.

    Constraint-linked symbolic path: same as ``SimStrcmp`` but bounded by
    ``min(n, MAX_LEN)`` — when both pointers and ``n`` are concrete but the
    buffer content is symbolic, returns a constraint-linked z3 model.

    Unconstrained fallback: when a pointer or ``n`` is genuinely non-concrete
    (or a byte is unmapped), returns an unconstrained
    ``BVS("strncmp_ret_<n>", 32)``.  See ``SimStrcmp`` on over-approximation.
    """

    name = "strncmp"
    arity = 3

    _counter: int = 0

    def run(self, s1: Any, s2: Any, n: Any) -> Any:
        p1 = _concrete_ptr(self.state, s1)
        p2 = _concrete_ptr(self.state, s2)
        n_val = _concrete_ptr(self.state, n)
        if p1 is not None and p2 is not None and n_val is not None:
            result = self._compare(p1, p2, n_val)
            if result is not None:
                return self.ret(self.state.domain.const(result, 4))
            # Symbolic buffer content with concrete ptrs + n → constraint-linked
            # model bounded by min(n, MAX_LEN).
            expr = _strcmp_expr(self.state, p1, p2, n_val)
            if expr is not None:
                from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
                _log_debug(
                    "procedures.strncmp: symbolic buffer content with concrete "
                    "ptrs; returning constraint-linked z3 model"
                )
                return self.ret(SymbolicValue(expr=expr, size=4))
        SimStrncmp._counter += 1
        sym = _symbolic_int_result(f"strncmp_ret_{SimStrncmp._counter}")
        if sym is not None:
            _log_debug(
                f"procedures.strncmp: non-concrete or unmapped arg(s); "
                f"returning symbolic BVS(strncmp_ret_{SimStrncmp._counter},32)"
            )
            return self.ret(sym)
        _log_debug("procedures.strncmp: fallback; returning undef")
        return self.ret(self.state.domain.undef(4))


# ----------------------------------------------------------------------
# strcpy(dst, src) → dst ptr
# ----------------------------------------------------------------------
class SimStrcpy(SimProcedure):
    """Model for ``strcpy(dst, src)``.

    Concrete path: copies bytes from src to dst up to and including the
    first NUL byte; returns dst.

    Symbolic policy: if either ptr is non-concrete, logs and returns
    ``domain.undef(ptr_size)`` — no write is performed.  Symbolic byte
    cells at src are treated as unmapped (per the dict-compat shim), so
    the copy stops on the first symbolic cell (effectively treating a
    partially-symbolic string as truncated).
    """

    name = "strcpy"
    arity = 2

    def run(self, dst: Any, src: Any) -> Any:
        dst_i = _concrete_ptr(self.state, dst)
        src_i = _concrete_ptr(self.state, src)
        if dst_i is None or src_i is None:
            _log_debug("procedures.strcpy: non-concrete ptr(s); no-op, returning undef")
            return self.ret(self.state.domain.undef(_ptr_size(self.state)))
        copied = 0
        for i in range(256):
            byte = self.state.memory.get(src_i + i)
            if byte is None or not isinstance(byte, int):
                # Source byte unmapped or symbolic — stop.
                _log_debug(
                    f"procedures.strcpy: src byte at {src_i + i:#x} unmapped/symbolic; "
                    "stopping copy"
                )
                break
            self.state.memory[dst_i + i] = byte
            copied += 1
            if byte == 0:
                break
        _log_debug(f"procedures.strcpy: {src_i:#x} → {dst_i:#x} ({copied} bytes)")
        return self.ret(self.state.domain.const_ptr(dst_i, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# strncpy(dst, src, n) → dst ptr
# ----------------------------------------------------------------------
class SimStrncpy(SimProcedure):
    """Model for ``strncpy(dst, src, n)``.

    Concrete path: copies up to n bytes from src to dst; NUL-pads dst to
    exactly n bytes if src is shorter than n.  Returns dst.

    Symbolic policy: non-concrete ptr or n → no-op, undef return.

    Symbolic/unmapped src byte handling: when a src byte is unmapped or
    symbolic (i.e. its value is unknown), the corresponding dst cell is
    LEFT UNMAPPED via ``state.memory.pop(dst+i, None)`` — NOT written as
    0x00.  Writing a concrete NUL where the value is unknown would
    fabricate information and silently corrupt symbolic dataflow.  Once
    unmapped, all remaining dst positions within ``n`` are also popped
    (the entire suffix of dst has unknown content).
    """

    name = "strncpy"
    arity = 3

    def run(self, dst: Any, src: Any, n: Any) -> Any:
        dst_i = _concrete_ptr(self.state, dst)
        src_i = _concrete_ptr(self.state, src)
        n_i = _concrete_ptr(self.state, n)
        if dst_i is None or src_i is None or n_i is None:
            _log_debug("procedures.strncpy: non-concrete arg(s); no-op, returning undef")
            return self.ret(self.state.domain.undef(_ptr_size(self.state)))
        past_nul = False
        src_unknown = False
        for i in range(n_i):
            if past_nul:
                # Concrete NUL-pad: src was exhausted with a real NUL.
                self.state.memory[dst_i + i] = 0
                continue
            if src_unknown:
                # Src byte was symbolic/unmapped — dst content is unknown;
                # leave it unmapped rather than fabricating a NUL.
                self.state.memory.pop(dst_i + i, None)
                continue
            byte = self.state.memory.get(src_i + i)
            if byte is None or not isinstance(byte, int):
                # Unmapped or symbolic src byte: dst at this position is unknown.
                _log_debug(
                    f"procedures.strncpy: src byte at {src_i + i:#x} "
                    "unmapped/symbolic; leaving dst cell unmapped"
                )
                self.state.memory.pop(dst_i + i, None)
                src_unknown = True
                continue
            self.state.memory[dst_i + i] = byte
            if byte == 0:
                past_nul = True
        _log_debug(
            f"procedures.strncpy: {src_i:#x} → {dst_i:#x} ({n_i} bytes)"
        )
        return self.ret(self.state.domain.const_ptr(dst_i, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# memset(ptr, c, n) → ptr
# ----------------------------------------------------------------------
class SimMemset(SimProcedure):
    """Model for ``memset(ptr, c, n)``.

    Concrete path: fills n bytes of memory at ptr with (c & 0xFF); returns ptr.

    Symbolic policy: if ptr or n is non-concrete the fill is skipped and
    undef is returned.  If c is non-concrete the fill uses 0x00 as a
    conservative substitute (NUL memset is the most common concrete case)
    and a warning is logged.
    """

    name = "memset"
    arity = 3

    def run(self, ptr: Any, c: Any, n: Any) -> Any:
        ptr_i = _concrete_ptr(self.state, ptr)
        n_i = _concrete_ptr(self.state, n)
        if ptr_i is None or n_i is None or n_i < 0:
            _log_debug(
                "procedures.memset: non-concrete ptr/n; no-op, returning undef"
            )
            return self.ret(self.state.domain.undef(_ptr_size(self.state)))
        c_i = _concrete_ptr(self.state, c)
        if c_i is None:
            _log_warn(
                "procedures.memset: c argument not concrete; defaulting fill byte to 0"
            )
            c_i = 0
        fill_byte = c_i & 0xFF
        for i in range(n_i):
            self.state.memory[ptr_i + i] = fill_byte
        _log_debug(
            f"procedures.memset: {ptr_i:#x}[{n_i}] = {fill_byte:#04x}"
        )
        return self.ret(self.state.domain.const_ptr(ptr_i, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# atoi(s) → int32
# ----------------------------------------------------------------------
class SimAtoi(SimProcedure):
    """Model for ``atoi(s)``.

    Concrete path: reads the C string at s, strips leading whitespace,
    optionally parses a leading +/- sign, then reads decimal digits.
    Returns the parsed value as a 32-bit int (truncated to 32 bits).
    Returns 0 on empty string or if no digits found — matching C99 atoi.

    Symbolic policy: if s is non-concrete, or the string at s cannot be
    read from state memory, returns a fresh BVS("atoi_ret_<n>", 32) when
    z3 is available, else domain.undef(4).
    """

    name = "atoi"
    arity = 1

    _counter: int = 0

    def run(self, s: Any) -> Any:
        s_i = _concrete_ptr(self.state, s)
        if s_i is not None:
            text = _read_cstring(self.state, s_i)
            if text is not None:
                val = self._parse_atoi(text)
                _log_debug(f"procedures.atoi: {s_i:#x} → {text!r} → {val}")
                return self.ret(self.state.domain.const(val & 0xFFFF_FFFF, 4))
        SimAtoi._counter += 1
        sym = _symbolic_int_result(f"atoi_ret_{SimAtoi._counter}")
        if sym is not None:
            _log_debug(
                f"procedures.atoi: non-concrete or unmapped; returning symbolic "
                f"BVS(atoi_ret_{SimAtoi._counter},32)"
            )
            return self.ret(sym)
        _log_debug("procedures.atoi: fallback; returning undef")
        return self.ret(self.state.domain.undef(4))

    @staticmethod
    def _parse_atoi(text: str) -> int:
        """Parse leading integer from ``text`` (C atoi semantics).

        Digit guard: uses ``'0' <= ch <= '9'`` (ASCII 0x30–0x39) rather than
        ``ch.isdigit()``.  Python's ``str.isdigit()`` returns True for Unicode
        numeric characters such as superscript 2 (U+00B2) and full-width digits,
        which would then cause ``int(ch)`` to raise ``ValueError`` for codepoints
        > 0x7F.  C's ``atoi`` is specified on ASCII only; we match that.
        """
        i = 0
        n = len(text)
        # Skip leading whitespace.
        while i < n and text[i] in (" ", "\t", "\n", "\r", "\f", "\v"):
            i += 1
        if i >= n:
            return 0
        sign = 1
        if text[i] in ("+", "-"):
            if text[i] == "-":
                sign = -1
            i += 1
        val = 0
        found_digit = False
        while i < n and "0" <= text[i] <= "9":  # ASCII digits only, not Unicode
            val = val * 10 + (ord(text[i]) - ord("0"))
            i += 1
            found_digit = True
        if not found_digit:
            return 0
        return sign * val


# ----------------------------------------------------------------------
# read(fd, buf, count) → ssize_t
# ----------------------------------------------------------------------
class SimRead(SimProcedure):
    """Model for ``read(fd, buf, count)``.

    Fills ``buf``…``buf+count-1`` with fresh per-byte values modelling input
    data, then returns ``count`` (as if all bytes were read successfully).

    Memory-backend-aware fill strategy
    ------------------------------------
    Procedures must NEVER write a raw z3 expression through the dict-compat
    shim (``state.memory[addr] = z3_expr``) — ``FlatByteMemory`` accepts any
    object silently and the next ``state.load()`` would crash with a TypeError
    trying to interpret the z3 expr as a Python int.

    ``read`` detects the backend and chooses accordingly:

    * **PagedSymbolicMemory** (symbolic/concolic runs): builds a 1-byte
      ``domain.const(0, 1)`` as a placeholder then writes it via the typed
      ``state.store(addr, value, 1)`` path, which ``PagedSymbolicMemory.
      store_value`` handles without a bytes round-trip.  When z3 is available
      the placeholder byte is replaced by a fresh ``BVS("read_byte_…", 8)``
      wrapped as the domain's value type — so the stored cell is genuinely
      symbolic and branchable.

      Implementation note: ``state.store`` calls ``domain.store_value``, which
      for ``SymbolicDomain`` calls ``domain.value_to_bytes`` on a concrete
      ``BitVecVal`` (the 0 placeholder) — that is fine.  When z3 is available
      we instead pass a ``SymbolicValue(expr=BVS, size=1)`` directly; the paged
      backend's ``store_value`` detects a non-concretizable value and stores the
      raw z3 slice, making the cell genuinely symbolic.

    * **Any other backend** (``FlatByteMemory``, concrete/taint runs): writes
      a concrete ``0x00`` byte via ``state.memory[addr] = 0``.  Concrete
      fallback is correct and predictable; the engine does not crash.

    Symbolic policy: if buf or count is non-concrete, the write is skipped and
    0 is returned (no data read).

    Note: ``fd`` is ignored — all fds produce the same symbolic content.  A
    real fd model (``SimReadPosix``, backed by PosixPlugin) routes by fd.
    """

    name = "read"
    arity = 3

    _counter: int = 0

    def run(self, fd: Any, buf: Any, count: Any) -> Any:
        buf_i = _concrete_ptr(self.state, buf)
        count_i = _concrete_ptr(self.state, count)
        if buf_i is None or count_i is None or count_i < 0:
            _log_debug(
                "procedures.read: non-concrete buf/count; no-op, returning 0"
            )
            return self.ret(self.state.domain.const(0, _ptr_size(self.state)))

        SimRead._counter += 1

        # Detect whether the memory backend can hold symbolic values.  Only
        # PagedSymbolicMemory can — FlatByteMemory (and anything else) is
        # concrete-byte-only.  Import locally to avoid a hard module dependency.
        use_symbolic = False
        z3_mod = None
        try:
            from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
            if isinstance(self.state.mem, PagedSymbolicMemory):
                z3_mod = _try_z3()
                use_symbolic = z3_mod is not None
        except ImportError:
            pass  # PagedSymbolicMemory not importable; stay concrete

        if use_symbolic:
            # Symbolic path: write each byte as a fresh 1-byte symbolic value
            # through state.store so it lands in PagedSymbolicMemory correctly.
            from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
            for i in range(count_i):
                bvs = z3_mod.BitVec(
                    f"read_byte_{fd}_{SimRead._counter}_{i}", 8
                )
                # Wrap as a 1-byte SymbolicValue so store_value can extract
                # the z3 slice directly without a bytes round-trip.
                sym_byte = SymbolicValue(expr=bvs, size=1)
                self.state.store(buf_i + i, sym_byte, 1)
        else:
            # Concrete path: zero-fill via the concrete dict-compat shim.
            for i in range(count_i):
                self.state.memory[buf_i + i] = 0

        _log_debug(
            f"procedures.read: fd={fd} buf={buf_i:#x} count={count_i} "
            f"({'symbolic' if use_symbolic else 'concrete-zero'} fill)"
        )
        return self.ret(self.state.domain.const(count_i, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# write(fd, buf, count) → ssize_t
# ----------------------------------------------------------------------
class SimWrite(SimProcedure):
    """Model for ``write(fd, buf, count)``.

    Always a no-op for memory (we don't model fd output).  Returns ``count``
    if concrete (all bytes "written"), else 0.

    Symbolic policy: if count is non-concrete, returns 0 rather than a
    symbolic length — a conservative approximation; a symbolic-return write
    model is not implemented.
    """

    name = "write"
    arity = 3

    def run(self, fd: Any, buf: Any, count: Any) -> Any:
        count_i = _concrete_ptr(self.state, count)
        if count_i is not None and count_i >= 0:
            _log_debug(
                f"procedures.write: fd={fd} buf={buf} count={count_i} (no-op)"
            )
            return self.ret(self.state.domain.const(count_i, _ptr_size(self.state)))
        _log_debug("procedures.write: non-concrete count; returning 0")
        return self.ret(self.state.domain.const(0, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# scanf(fmt, ...) / __isoc99_scanf(fmt, ...) → conversion count
# ----------------------------------------------------------------------
def _parse_scanf_widths(fmt: str) -> list[int]:
    """Return the byte width of each ``%``-conversion in ``fmt`` (skipping ``%%``).

    Pragmatic coverage of the common scanf conversions that CTF-style
    targets use — not a full printf-grammar parser:

    * length-modifier ``l`` → 8 bytes (``%ld`` / ``%lu`` / ``%lx``)
    * length-modifier ``h`` → 2 bytes (``%hd`` / ``%hu``)
    * ``%c`` → 1 byte
    * ``%d`` / ``%u`` / ``%i`` / ``%x`` (no modifier) → 4 bytes
    * any other unrecognised conversion → 4 bytes (default int width)

    Field-width digits between ``%`` and the conversion (e.g. ``%5d``) and the
    ``*`` assignment-suppression flag are skipped so they don't consume an
    output pointer slot incorrectly... except ``*``, which DOES suppress
    assignment — we treat a suppressed conversion as contributing NO width so
    no output pointer is consumed for it.
    """
    widths: list[int] = []
    i = 0
    n = len(fmt)
    while i < n:
        if fmt[i] != "%":
            i += 1
            continue
        i += 1  # consume '%'
        if i < n and fmt[i] == "%":
            i += 1  # literal '%%' — not a conversion
            continue
        suppress = False
        if i < n and fmt[i] == "*":
            suppress = True
            i += 1
        # Skip optional field-width digits.
        while i < n and "0" <= fmt[i] <= "9":
            i += 1
        # Length modifier.
        length = 4  # default int width (d/u/i/x)
        if i < n and fmt[i] == "l":
            length = 8  # 'l' → 8 bytes; assumes LP64 (correct for x86-64 targets; wrong on LP32)
            i += 1
            # 'll' is still long-long-ish; keep 8.
            if i < n and fmt[i] == "l":
                i += 1
        elif i < n and fmt[i] == "h":
            length = 2
            i += 1
            if i < n and fmt[i] == "h":
                length = 1  # 'hh' → char-width
                i += 1
        # Conversion specifier.
        if i < n:
            conv = fmt[i]
            i += 1
            if conv == "c":
                length = 1
            # d/u/i/x/o keep the modifier-derived width; default already 4.
        if not suppress:
            widths.append(length)
    return widths


class SimScanf(SimProcedure):
    """Model for ``scanf(fmt, ...)`` / ``__isoc99_scanf(fmt, ...)`` (variadic).

    Parses the format string, counts the ``%``-conversions (skipping ``%%`` and
    assignment-suppressed ``%*`` specs), and for each conversion writes a fresh
    symbolic value of the conversion's width to the concretised output pointer
    via the typed ``state.store`` value path.  Returns the number of
    conversions written (matching scanf's "items successfully assigned" return).

    Pointer handling: format and output pointers arrive as a
    ``SymbolicValue(BitVecVal)`` on a real-binary symbolic run, NOT a plain
    ``int`` — resolved via ``_concrete_ptr`` (``domain.try_concretize``).  The
    format string is read with ``_read_cstring`` (which now falls back to the
    binary image for static ``.rodata`` format strings).

    Symbolic policy / backend awareness: symbolic output bytes can only be
    stored on ``PagedSymbolicMemory``.  On any other backend (``FlatByteMemory``
    — concrete runs) the symbolic write is skipped, mirroring ``SimRead``'s
    backend split; the conversion count returned still reflects the number of
    output pointers, so a concrete caller's control flow stays consistent.

    If the format pointer is non-concrete or the format string can't be read,
    returns 0 (no items assigned) — a conservative, sound under-approximation.
    """

    name = "__isoc99_scanf"
    arity = -1  # variadic

    _counter: int = 0

    def run(self, *args: Any) -> Any:
        fmt_ptr = _concrete_ptr(self.state, self.arg(0))
        if fmt_ptr is None:
            _log_debug("procedures.scanf: format pointer not concrete; returning 0")
            return self.ret(self.state.domain.const(0, _ptr_size(self.state)))
        fmt = _read_cstring(self.state, fmt_ptr)
        if not fmt:
            _log_debug(
                f"procedures.scanf: format string at {fmt_ptr:#x} unreadable; "
                "returning 0"
            )
            return self.ret(self.state.domain.const(0, _ptr_size(self.state)))

        widths = _parse_scanf_widths(fmt)

        # Symbolic writes need PagedSymbolicMemory; detect the backend once.
        z3 = _try_z3()
        paged = False
        try:
            from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
            paged = isinstance(self.state.mem, PagedSymbolicMemory) and z3 is not None
        except ImportError:  # pragma: no cover - paged always importable here
            paged = False

        n_written = 0
        for idx, width in enumerate(widths):
            out_ptr = _concrete_ptr(self.state, self.arg(1 + idx))
            if out_ptr is None:
                # Non-concrete output pointer — can't place a value; skip it but
                # still count it as "matched" so the return reflects the format.
                _log_debug(
                    f"procedures.scanf: output pointer #{idx} not concrete; "
                    "skipping write"
                )
                continue
            if paged:
                from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
                SimScanf._counter += 1
                bvs = z3.BitVec(f"scanf_{SimScanf._counter}_{out_ptr:#x}", width * 8)
                self.state.store(
                    out_ptr, SymbolicValue(expr=bvs, size=width), width
                )
                _log_debug(
                    f"procedures.scanf: wrote {bvs} → *{out_ptr:#x} ({width}B)"
                )
            else:
                # Concrete backend: write a concrete 0 placeholder (mirrors
                # SimRead's concrete fallback) so the slot is at least defined.
                for b in range(width):
                    self.state.memory[out_ptr + b] = 0
            n_written += 1

        _log_debug(
            f"procedures.scanf: fmt={fmt!r} conversions={len(widths)} "
            f"written={n_written} ({'symbolic' if paged else 'concrete-zero'})"
        )
        return self.ret(self.state.domain.const(n_written, _ptr_size(self.state)))


# ----------------------------------------------------------------------
# Registry helper
# ----------------------------------------------------------------------

#: Ordered list of all expanded libc SimProcedure instances.
_EXPANDED_LIBC: list[SimProcedure] = [
    SimStrcmp(),
    SimStrncmp(),
    SimStrcpy(),
    SimStrncpy(),
    SimMemset(),
    SimAtoi(),
    SimRead(),
    SimWrite(),
    SimScanf(),
]

#: scanf is exposed under both the glibc C99 symbol (``__isoc99_scanf``, the
#: class default) and the bare ``scanf`` so either name a binary imports is
#: intercepted.  ``ProcedureRegistry.lookup`` already strips a single leading
#: underscore (so ``_scanf`` resolves), but ``__isoc99_scanf`` and ``scanf``
#: are distinct symbols that must both be registered explicitly.
_SCANF_ALIASES: tuple[str, ...] = ("__isoc99_scanf", "scanf")


def add_expanded_libc(registry: Any) -> None:
    """Register the expanded libc SimProcedures into ``registry``.

    Does NOT add the 7 built-in summaries (puts/printf/malloc/free/memcpy/
    strlen/exit) — those already live in ``default_registry()``.  Call
    this AFTER ``default_registry()`` to get the full set::

        reg = default_registry()
        add_expanded_libc(reg)

    ``scanf`` is registered under both ``__isoc99_scanf`` and ``scanf``.

    Idempotent: calling it multiple times replaces entries rather than
    duplicating them (``ProcedureRegistry.register`` is replace-on-conflict).
    """
    for proc in _EXPANDED_LIBC:
        if isinstance(proc, SimScanf):
            for alias in _SCANF_ALIASES:
                proc.register_into(registry, name=alias)
        else:
            proc.register_into(registry)


__all__ = [
    "SimStrcmp",
    "SimStrncmp",
    "SimStrcpy",
    "SimStrncpy",
    "SimMemset",
    "SimAtoi",
    "SimRead",
    "SimWrite",
    "SimScanf",
    "add_expanded_libc",
]
