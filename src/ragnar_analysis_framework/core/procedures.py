"""Procedure-summary registry — intercept library calls in the IL adapter.

When the LLIL / MLIL adapter sees a `CALL` to a function whose name is
in this registry, it applies the registered `ProcedureSummary` *instead*
of pushing a call frame and recursing into the callee. This lets the
engine model the externally-visible effect of library functions
(`puts`, `malloc`, `memcpy`, ...) without trying to actually emulate
their bodies — which would either drag the engine into libc and never
return, or fail outright when the body lives in an unmapped segment.

A `ProcedureSummary` is a *summary*, not a faithful re-implementation:
its `apply` function gets the engine `State[V]` and (optionally) the
BN `Function` for the callee, and is responsible for two things:

1.  Mutating observable state to reflect the side-effect the call
    should have had (e.g. `memcpy` writes destination bytes; `malloc`
    bumps a fake-heap pointer).
2.  Returning the simulated return value (or `None` to leave the
    return register untouched).

The wiring (return-value register, calling-convention argument
fetching) lives in this module too, keyed off `state.bv.arch.name`.
Architectures the framework doesn't recognise fall back to returning
`undef` — the call is still intercepted (i.e. the engine does NOT enter
the body), but no specific return value or side-effect is modeled.

Import-time policy: like the rest of `core/`, this module must remain
importable without `binaryninja`. BN types stay behind `TYPE_CHECKING`;
logging uses the lazy `_log_warn` / `_log_debug` shims from the
visitor-base module so it doesn't grow a parallel set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from ragnar_analysis_framework.core.arch import (
    _FALLBACK_ARG_REGS,
    _FALLBACK_PTR_SIZE,
    _FALLBACK_RET_REG,
    heap_base,
)
from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_debug,
    _log_warn,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Calling-convention helpers
# ----------------------------------------------------------------------
# Per-architecture argument / return / pointer-size fallback tables.
#
# SINGLE SOURCE OF TRUTH: these dicts are now DERIVED from ``core/arch.py``'s
# ``_FALLBACK_*`` tables (the non-windows ``("", arch)`` entries) rather than
# hand-maintained here.  ``CallingConvention`` (in symbex/simos.py) reads them
# for ``SimOS.state_setup_entry``/``setup_call``, so a separate copy that
# missed an arch would leave it with empty arg_regs.  By building from
# ``arch.py`` they cover ALL arches automatically and stay in lockstep with the
# resolver's rung-3 fallback (the same source ``resolve_call_abi`` reads), so
# they cannot drift apart.
#
# They keep their names / types because ``test_simos.py`` and
# ``CallingConvention.__init__`` import them.  The ABI resolver
# (``resolve_call_abi`` in core/arch.py) remains the runtime single source of
# truth for ``_arg``/``_ptr_size``/``_write_return_value``; these dicts are the
# static-fallback view of the same data for the ``CallingConvention`` path.
_ARG_REGS: dict[str, tuple[str, ...]] = {
    arch: regs for (plat, arch), regs in _FALLBACK_ARG_REGS.items() if plat == ""
}

# Per-architecture return-value register (low half of the return slot).
_RET_REGS: dict[str, str] = {
    arch: reg for (plat, arch), reg in _FALLBACK_RET_REG.items() if plat == ""
}

# Pointer width in bytes per arch, used when summaries need to return
# a value sized like a pointer (malloc, memcpy's dst-passthrough, ...).
# ``_FALLBACK_PTR_SIZE`` is already keyed by bare arch name (no platform tuple).
_PTR_SIZE: dict[str, int] = dict(_FALLBACK_PTR_SIZE)


def _arch_name(state: "State[Any]") -> Optional[str]:
    arch = getattr(state.bv, "arch", None)
    if arch is None:
        return None
    name = getattr(arch, "name", None)
    return name if isinstance(name, str) else None


def _ptr_size(state: "State[Any]") -> int:
    """Return pointer width in bytes for the current arch via the ABI resolver."""
    from ragnar_analysis_framework.core.arch import resolve_call_abi
    # Retrieve the active callee (set by apply_summary_if_any) for rung-1 CC.
    func = _get_active_callee(state)
    try:
        abi = resolve_call_abi(state, func)
        return abi.ptr_size
    except Exception as exc:
        # resolve_call_abi is itself fully defensive and should never raise;
        # if it does, surface it rather than silently degrading.
        _log_warn(
            f"procedures._ptr_size: ABI resolution raised ({exc!r}); "
            f"falling back to the legacy pointer-size table"
        )
        name = _arch_name(state)
        return _PTR_SIZE.get(name or "", 8)


def _get_active_callee(state: "State[Any]") -> Any:
    """Return the callee Function stored by apply_summary_if_any, or None.

    ``apply_summary_if_any`` stores the callee BN ``Function`` under
    ``state.globals["_active_callee"]`` before calling ``summary.apply``
    so that ``_arg`` / ``_ptr_size`` / ``_write_return_value`` can thread
    it into ``resolve_call_abi`` for the rung-1 per-function CC.
    """
    try:
        return state.globals.get("_active_callee")
    except Exception:
        return None


def _get_syscall_args(state: "State[Any]") -> Any:
    """Return the syscall-argument override list, or ``None``.

    ``dispatch_syscall`` stores the syscall's already-collected argument
    *domain values* (read from the syscall-ABI registers) under
    ``state.globals["_syscall_args"]`` before invoking a SimProcedure. When
    set, ``_arg`` returns these directly instead of reading the function-call
    ABI registers/stack — so a raw syscall whose args live in different
    registers (i386 ``ebx/ecx/edx``; MIPS ``$a0–$a3``) reaches the procedure
    correctly, AND a symbolic arg is preserved as-is (no concretization, no
    process-memory staging). ``None`` means "not a syscall dispatch — use the
    normal ABI path".
    """
    try:
        return state.globals.get("_syscall_args")
    except Exception:
        return None


def _arg(state: "State[Any]", idx: int) -> Any:
    """Read the ``idx``-th positional argument for the current ABI.

    If a syscall-argument override is active (``state.globals["_syscall_args"]``,
    set by ``dispatch_syscall``), the ``idx``-th already-collected syscall arg
    value is returned directly — preserving symbolic values and bypassing the
    function-call register/stack ABI entirely. Otherwise:

    Routes through ``resolve_call_abi`` (which honours the per-function CC
    stored in ``state.globals["_active_callee"]`` when set by
    ``apply_summary_if_any``).

    Register path (``idx < len(abi.arg_regs)``): read from the named
    argument register.  Behaviour is unchanged for x86_64/aarch64 register
    args.

    Stack path (``idx >= len(abi.arg_regs)``): resolve the stack-pointer
    register from ``abi.sp_reg``, read ``SP`` from the state, compute the
    stack-argument address via ``abi.stack_arg_addr(stack_idx, sp)``, and
    load ``ptr_size`` bytes from that address.  ``stack_idx`` is
    ``idx - len(abi.arg_regs)`` (the 0-based index into stack-passed args).

    Falls back to ``undef`` when:
    * ``abi.sp_reg`` is ``None`` (unknown architecture), or
    * the SP value cannot be concretized (e.g. a purely symbolic SP under
      ``SymbolicDomain``).

    Returns ``state.domain.undef(ptr_size)`` when the arch is unrecognised
    or SP is non-concrete.
    """
    from ragnar_analysis_framework.core.arch import resolve_call_abi
    # Syscall-dispatch override: args were already collected from the syscall
    # ABI registers and handed to us directly. Return them verbatim (domain
    # values, possibly symbolic) — no register/stack read, no concretization.
    syscall_args = _get_syscall_args(state)
    if syscall_args is not None:
        if 0 <= idx < len(syscall_args):
            return syscall_args[idx]
        return state.domain.undef(_ptr_size(state))
    func = _get_active_callee(state)
    try:
        abi = resolve_call_abi(state, func)
        if idx < len(abi.arg_regs):
            # Register-passed argument.
            return state.get_reg(abi.arg_regs[idx])
        # Stack-passed argument.
        stack_idx = idx - len(abi.arg_regs)
        sp_reg = abi.sp_reg
        if sp_reg is None:
            _log_debug(
                f"procedures._arg: idx={idx} is stack-passed but sp_reg is None "
                f"(unknown arch); returning undef"
            )
            return state.domain.undef(abi.ptr_size)
        sp_val = state.get_reg(sp_reg)
        sp = state.domain.try_concretize(sp_val)
        if sp is None:
            _log_debug(
                f"procedures._arg: idx={idx} stack arg; SP register {sp_reg!r} "
                f"is non-concrete; returning undef"
            )
            return state.domain.undef(abi.ptr_size)
        addr = abi.stack_arg_addr(stack_idx, sp)
        return state.load(addr, abi.ptr_size)
    except Exception as exc:
        # resolve_call_abi never raises by construction; if it does, the legacy
        # table is sysv-only on x86_64, so a silent fall-through here could read
        # the WRONG registers on a non-sysv ABI. Make it visible.
        _log_warn(
            f"procedures._arg: ABI resolution raised ({exc!r}); falling back to "
            f"the legacy register table (may be wrong on non-sysv ABIs)"
        )
        name = _arch_name(state)
        regs = _ARG_REGS.get(name or "")
        if regs is None or idx >= len(regs):
            return state.domain.undef(_ptr_size(state))
        return state.get_reg(regs[idx])


def _arg_int(state: "State[Any]", idx: int) -> Optional[int]:
    """Read the `idx`-th argument as a CONCRETE int address/count, or `None`.

    Domain-agnostic: routes the raw arg value through
    ``state.domain.try_concretize`` so it works uniformly whether the register
    holds a plain ``int`` (``ConcreteDomain``) or a ``TaintedValue`` pointer
    (``TaintDomain``) — a tainted *pointer*'s concrete address is what the copy
    summaries need (its label is irrelevant to where it points; the per-byte
    taint travels via the copied data, not the pointer).  Returns ``None`` when
    the value can't be concretized (e.g. a genuinely symbolic address under
    ``SymbolicDomain``), so the summary takes its non-concrete fallback exactly
    as the prior ``isinstance(..., int)`` guard did.

    Under ``ConcreteDomain`` this is behaviour-preserving: an ``int`` arg
    concretizes to itself, so the copy summaries act exactly as before.
    """
    raw = _arg(state, idx)
    try:
        return state.domain.try_concretize(raw)
    except Exception:  # pragma: no cover - defensive (exotic domains)
        return None


def _write_return_value(state: "State[Any]", value: Any) -> None:
    """Write `value` into the architecture's return-value register.

    Routes through ``resolve_call_abi`` so the return register is correct
    for the active ABI (win64 → rax, sysv → rax, aarch64 → x0, etc.).

    If we don't know the architecture, the write is dropped (with a
    debug log) — better to skip than to corrupt some arbitrary
    register. The call has still been intercepted, so the engine won't
    enter the callee body either way.

    After the write, the value is mirrored across the return register's
    overlapping sub-registers — so a summarised call that returns into ``rax``
    also updates ``eax``/``ax``/``al`` (and the symbolic 32→64 zero-extend
    quirk).  Without this a summary returning 1 would leave ``eax`` stale,
    making the common ``if (eax == 1)`` test wrongly infeasible.

    Propagation is now centralised in ``State.set_reg`` (it runs the
    ``_regwidth`` helper for physical registers), so this function no longer
    bolts on its own propagation call.  We pass ``write_size`` derived from the
    value's declared ``size`` (falling back to the arch pointer width when a
    value carries no size, e.g. a plain int) so a 4-byte return value into
    ``rax`` triggers the 32→64 zero-extend quirk and refreshes ``eax`` — the
    exact Fix #2 behaviour, now via the centralised seam.
    """
    from ragnar_analysis_framework.core.arch import resolve_call_abi
    func = _get_active_callee(state)
    try:
        abi = resolve_call_abi(state, func)
        ret_reg = abi.ret_reg
    except Exception as exc:
        # resolve_call_abi is fully defensive; surface the unexpected rather
        # than silently degrading.
        _log_warn(
            f"procedures._write_return_value: ABI resolution raised ({exc!r}); "
            f"falling back to the legacy return-register table"
        )
        name = _arch_name(state)
        ret_reg = _RET_REGS.get(name or "")
    if not ret_reg:
        _log_debug(
            f"procedures: no return register known for arch={_arch_name(state)!r}; "
            f"dropping return value"
        )
        return
    size = getattr(value, "size", None)
    if not isinstance(size, int) or size <= 0:
        size = _ptr_size(state)
    state.set_reg(ret_reg, value, write_size=size)


# ----------------------------------------------------------------------
# The summary type and registry
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ProcedureSummary:
    """A summary of a library function's externally-visible behaviour.

    Attributes:
        name:  The symbol name BN reports for the callee (e.g. `"puts"`).
               The registry handles the Mach-O leading-underscore quirk
               (`_puts`) at lookup time, so summaries should register
               under the bare name.
        arity: Number of positional arguments. Purely advisory — the
               `apply` function decides what it actually reads from
               state. `-1` is the convention for variadics.
        apply: Callable `(state, bv, callee_function) -> value`.
               Mutates `state` if appropriate and returns the simulated
               return value (or `None` to leave the return register
               untouched).
    """

    name: str
    arity: int
    apply: Callable[["State[Any]", Any, Any], Any]


@dataclass
class ProcedureRegistry:
    """Name → `ProcedureSummary` lookup table.

    Construct an empty registry with `ProcedureRegistry()`, populate
    it via `register(summary)`, and use `lookup(name)` from an IL
    adapter. The default-shipped registry built by `default_registry()`
    holds a handful of cheap, useful libc summaries — see the module
    docstring for what is and isn't modelled.
    """

    by_name: dict[str, ProcedureSummary] = field(default_factory=dict)

    def register(self, summary: ProcedureSummary) -> None:
        """Add `summary` to the registry, replacing any prior entry by name."""
        self.by_name[summary.name] = summary

    def lookup(self, name: str) -> Optional[ProcedureSummary]:
        """Find a summary by the BN-reported callee name.

        Tries the bare name first, then strips a single leading
        underscore (Mach-O / some PE platforms decorate C symbols this
        way — `_puts` for `puts`).
        """
        if name in self.by_name:
            return self.by_name[name]
        if name.startswith("_") and name[1:] in self.by_name:
            return self.by_name[name[1:]]
        return None


# ----------------------------------------------------------------------
# Built-in summaries
# ----------------------------------------------------------------------
# The "fake heap" is a tiny linear allocator that lives on state. We
# attach it as an attribute so concurrent State instances don't share
# allocator state. Starts at a clearly-fake address (`arch.heap_base`) so
# it doesn't collide with anything BN might map.
def _next_fake_heap(state: "State[Any]", size: int) -> int:
    """Bump the per-state fake-heap pointer by `size` bytes and return it."""
    cur = getattr(state, "_fake_heap_next", None)
    if cur is None:
        cur = heap_base(state)
    # 16-byte align so callers that compute offsets behave reasonably.
    aligned_size = (size + 15) & ~15 if size > 0 else 16
    setattr(state, "_fake_heap_next", cur + aligned_size)
    return cur


def _read_cstring(state: "State[Any]", addr: int, max_len: int = 256) -> Optional[str]:
    """Try to read a NUL-terminated C string from state memory at `addr`.

    Returns `None` if the bytes aren't all mapped (memory holes count
    as "we don't know"), if no terminator is found within `max_len`, or
    if the bytes aren't decodable as latin-1. Latin-1 is a permissive
    "any byte → char" mapping — appropriate for logging arbitrary
    binary string data.

    On a cell miss, falls back to the binary image (``.rodata`` etc.) via
    ``core.memory.image.read_image_bytes`` — so a static format string that
    was never explicitly stored is still readable.  A stored cell always
    shadows the image (it is checked first, per byte).  The image fallback is
    a no-op when ``state.bv`` is absent (BN-less unit tests).
    """
    from ragnar_analysis_framework.core.memory.image import read_image_bytes

    try:
        buf = bytearray()
        for i in range(max_len):
            byte = state.memory.get(addr + i)
            if byte is None:
                # Distinguish a symbolic cell (mapped but non-int) from a
                # genuine miss (not in the model at all).
                # ``state.memory.__contains__`` hides symbolic cells for the
                # dict-compat shim (see PagedSymbolicMemory.__contains__), so
                # we use ``state._is_byte_mapped`` which checks the raw cell
                # (including symbolic ones).
                if state._is_byte_mapped(addr + i):
                    # Symbolic byte — we cannot read through it; stop here.
                    # Return whatever was accumulated if we've seen a NUL
                    # (already handled above), else return None.
                    return None
                # Genuine miss — try the initialized image (.rodata/.data).
                img = read_image_bytes(state.bv, addr + i, 1)
                if img is None:
                    return None
                byte = img[0]
            if byte == 0:
                return buf.decode("latin-1")
            buf.append(byte)
    except Exception:  # pragma: no cover - defensive
        return None
    return None


def _read_sym_byte(state: "State[Any]", addr: int) -> Optional[Any]:
    """Return a z3 8-bit expression for the byte at ``addr``, or ``None``.

    This is the symbolic-aware companion to ``state.memory.get(addr)``.  The
    dict-compat shim of ``PagedSymbolicMemory`` deliberately returns ``None``
    for a symbolic cell (it is concrete-byte-only), which severs the dataflow
    for the constraint-linked string models in ``sim/procedures/libc.py``.
    This helper instead reaches the raw cell:

    * **Symbolic cell** (1-byte z3 ``BitVecRef`` in ``PagedSymbolicMemory``):
      returned as-is so the caller can build an algebraic relationship.
    * **Concrete int byte** (any backend): wrapped as ``z3.BitVecVal(b, 8)`` so
      it composes uniformly with symbolic bytes in a z3 expression.
    * **Genuinely unmapped** byte: ``None``.

    Returns ``None`` (rather than raising) when z3 is not installed — callers
    must guard and fall back to their concrete / unconstrained path.  The raw
    cell is reached via ``state.mem._get_cell`` when the backend exposes it
    (``PagedSymbolicMemory``); otherwise we fall back to ``state.memory.get``
    (concrete backends), which never holds a symbolic cell.
    """
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - exercised only without symbex extra
        return None

    get_cell = getattr(state.mem, "_get_cell", None)
    if get_cell is not None:
        cell = get_cell(addr)
    else:
        cell = state.memory.get(addr)
    if cell is None:
        return None
    if isinstance(cell, int):
        return z3.BitVecVal(cell & 0xFF, 8)
    # Already a z3 BitVecRef (1-byte symbolic slice from PagedSymbolicMemory).
    return cell


# -- puts(s) --------------------------------------------------------------
def _summary_puts(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Log what `puts` would have printed; return 0."""
    s = _arg(state, 0)
    if isinstance(s, int):
        text = _read_cstring(state, s)
        if text is not None:
            _log_debug(f"procedures.puts: printed {text!r}")
        else:
            _log_debug(f"procedures.puts: pointer={s:#x} (string not in state)")
    else:
        _log_debug("procedures.puts: pointer not concrete")
    return state.domain.const(0, 4)


# -- printf(fmt, ...) -----------------------------------------------------
def _summary_printf(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Log the format string, if reachable; return 0.

    Variadic argument decoding is out of scope: we'd need to parse the
    format string to know which arg registers / stack slots to read.
    For now treat printf as "observed call" + zero return.
    """
    fmt = _arg(state, 0)
    if isinstance(fmt, int):
        text = _read_cstring(state, fmt)
        if text is not None:
            _log_debug(f"procedures.printf: fmt={text!r}")
        else:
            _log_debug(f"procedures.printf: fmt-pointer={fmt:#x}")
    else:
        _log_debug("procedures.printf: fmt-pointer not concrete")
    return state.domain.const(0, 4)


# -- malloc(size) ---------------------------------------------------------
def _summary_malloc(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Return a fresh fake-heap address, bumping the allocator pointer.

    If the size argument isn't concrete, default to a 64-byte bump so
    the allocator still makes forward progress.
    """
    size_arg = _arg(state, 0)
    size = int(size_arg) if isinstance(size_arg, int) and size_arg > 0 else 64
    addr = _next_fake_heap(state, size)
    _log_debug(f"procedures.malloc: size={size} → {addr:#x}")
    return state.domain.const_ptr(addr, _ptr_size(state))


# -- free(p) --------------------------------------------------------------
def _summary_free(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """No-op: free returns void; we don't deallocate from the fake heap."""
    p = _arg(state, 0)
    if isinstance(p, int):
        _log_debug(f"procedures.free: {p:#x} (no-op)")
    return None


# -- memcpy(dst, src, n) -------------------------------------------------
def _summary_memcpy(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Copy `n` bytes from `src` to `dst` if all three are concrete.

    If any operand is non-concrete, fall back to marking the (unknown)
    destination range as undef — i.e. clear nothing rather than
    silently leaving stale bytes in place. Returns `dst` to match C's
    `void *memcpy` semantics.
    """
    # Concretize the pointer/count args (domain-agnostic): under TaintDomain
    # the args are TaintedValue pointers, not plain ints — _arg_int unwraps
    # their concrete address so taint can flow through the copied DATA below.
    dst = _arg_int(state, 0)
    src = _arg_int(state, 1)
    n = _arg_int(state, 2)
    if dst is not None and src is not None and n is not None and n >= 0:
        for i in range(n):
            # Mapped-check uses the concrete-byte shim EXACTLY as before (no
            # image fallback here — preserves memcpy's original semantics);
            # the byte itself is MOVED through the value path so taint flows.
            if state.memory.get(src + i) is None:
                # Source byte unknown → drop the destination byte too.
                state.memory.pop(dst + i, None)
            else:
                _copy_byte_value(state, dst + i, src + i)
        _log_debug(f"procedures.memcpy: {src:#x} → {dst:#x} ({n} bytes)")
        return state.domain.const_ptr(dst, _ptr_size(state))
    _log_debug("procedures.memcpy: non-concrete operand(s); skipping copy")
    return state.domain.undef(_ptr_size(state))


# Bound for the constraint-linked strlen model over a symbolic buffer.  Mirrors
# the libc string-op bound (``sim/procedures/libc.MAX_LEN``); kept local here to
# avoid a module import cycle (libc imports from this module, not vice versa).
_STRLEN_MAX_LEN: int = 64


def _strlen_sym_expr(state: "State[Any]", p: int) -> Optional[Any]:
    """Build a bounded constraint-linked z3 expr for ``strlen(p)``, or ``None``.

    Counts bytes before the first NUL over a ``_STRLEN_MAX_LEN`` window via a
    nested ``If``-tree built from the back forward.  At byte position ``i``::

        If(b_i == 0, i, rest_{i+1})

    so the result equals the index of the first NUL.  Returns a ``_ptr_size``-
    wide ``BitVecRef`` (matching the C ``size_t`` return on the target arch), or
    ``None`` only when z3 is unavailable or NO byte at ``p`` is mapped at all.

    Bounded-tail handling (mirrors ``_strcmp_expr``)
    ------------------------------------------------
    A symbolic ``read(buf, count)`` buffer is only ``count`` bytes long, so
    scanning past it hits an unmapped hole well before ``_STRLEN_MAX_LEN``.
    Returning ``None`` on the FIRST unmapped byte (the prior behaviour) demanded
    all 64 window bytes be mapped and severed linkage for any buffer shorter
    than that.  Instead we build the ``If``-tree over the MAPPED prefix and bound
    the tail at the first unmapped byte: if no NUL is found within the prefix,
    the length is the mapped-prefix length (the sound bounded answer — the model
    cannot see beyond what is mapped).  Only ZERO mapped bytes yields ``None``,
    so the caller takes its ``undef`` fallback.
    """
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - exercised only without symbex extra
        return None

    bits = _ptr_size(state) * 8
    bytes_: list[Any] = []
    for i in range(_STRLEN_MAX_LEN):
        b = _read_sym_byte(state, p + i)
        if b is None:
            break  # unmapped boundary → bound the model at the mapped prefix
        bytes_.append(b)
    if not bytes_:
        return None  # nothing mapped at all → caller's undef fallback

    mapped = len(bytes_)
    zero8 = z3.BitVecVal(0, 8)
    # Base case: no NUL found within the mapped prefix → length == prefix length
    # (the model cannot see beyond the mapped bytes — the sound bounded answer).
    expr = z3.BitVecVal(mapped, bits)
    for i in range(mapped - 1, -1, -1):
        expr = z3.If(bytes_[i] == zero8, z3.BitVecVal(i, bits), expr)
    return expr


# -- strlen(s) ------------------------------------------------------------
def _summary_strlen(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Compute the C-string length at `s` if reachable; else undef.

    Reads bytes from `state.memory` (which BN's data-segment loader can
    pre-populate, and `LLIL_STORE` will populate at run time) up to the
    first NUL.

    Symbolic buffer: when ``s`` is a concrete address but the bytes are
    symbolic (``_read_cstring`` returns ``None``), build a bounded
    constraint-linked z3 length expression (``_strlen_sym_expr``) instead of
    ``undef`` — so a ``read()`` → ``strlen()`` chain keeps its dataflow and the
    solver can reason about the length.  Falls back to ``undef`` only when the
    target is genuinely unmapped or z3 is unavailable.
    """
    s = _arg(state, 0)
    if isinstance(s, int):
        text = _read_cstring(state, s)
        if text is not None:
            _log_debug(f"procedures.strlen: {s:#x} → {len(text)}")
            return state.domain.const(len(text), _ptr_size(state))
        # Concrete address, but the buffer content is symbolic (or partially):
        # build a constraint-linked bounded length expr.
        expr = _strlen_sym_expr(state, s)
        if expr is not None:
            from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

            _log_debug(
                f"procedures.strlen: {s:#x} symbolic buffer; returning "
                "constraint-linked bounded length expr"
            )
            return SymbolicValue(expr=expr, size=_ptr_size(state))
    _log_debug("procedures.strlen: target not concrete-or-mapped; returning undef")
    return state.domain.undef(_ptr_size(state))


# ----------------------------------------------------------------------
# Concrete string / memory / conversion summaries
# ----------------------------------------------------------------------
# These mirror the BYTE-LEVEL logic of the richer SYMBOLIC SimProcedures in
# `core/sim/procedures/libc.py`, but stay CONCRETE and simple: they only act
# when their pointer/length arguments are concrete ints and the source bytes
# are mapped concrete bytes. When an operand is non-concrete (taint/symbolic
# V) or a source byte is unmapped, they degrade gracefully — leaving the
# destination untouched and returning a sentinel — rather than corrupting
# state. This keeps the emulator's registry self-contained.
#
# NOTE: there are TWO libc registries — this
# concrete one and the symbolic `sim/procedures/libc.py` SimProcedure set.
# They are deliberately NOT unified here; merging them (a single registry
# that dispatches on domain) is a separate refactor.


def _read_concrete_byte(state: "State[Any]", addr: int) -> Optional[int]:
    """Return the concrete byte at `addr`, or `None` if symbolic / unmapped.

    Routes through `state.memory.get` (concrete-byte surface) first; on a miss
    it distinguishes a symbolic cell (don't coerce) from a genuine miss, and for
    a genuine miss falls back to the initialized binary image (`.rodata`/`.data`)
    via `read_image_bytes` — exactly like `_read_cstring`. Without this, the
    concrete string summaries (strcmp/strcpy/...) read static string literals
    (which are never explicitly stored) as "unknown", so on a real binary
    `strcmp(a, b)` over two `.rodata` literals would resolve to undef==0 (equal).
    """
    byte = state.memory.get(addr)
    if isinstance(byte, int):
        return byte
    # Mapped-but-non-int = a symbolic cell — we must not coerce it to an int.
    try:
        if state._is_byte_mapped(addr):
            return None
    except Exception:  # pragma: no cover - defensive (fakes without the helper)
        return None
    # Genuine miss — try the initialized image (.rodata/.data). No-op (None)
    # when `state.bv` is absent (pure unit-test fakes).
    from ragnar_analysis_framework.core.memory.image import read_image_bytes

    img = read_image_bytes(state.bv, addr, 1)
    return img[0] if img else None


def _copy_byte_value(state: "State[Any]", dst: int, src: int) -> None:
    """Copy ONE byte src→dst through the DOMAIN VALUE path (carries labels).

    Reads via ``state.load(src, 1)`` and writes via ``state.store(dst, v, 1)``
    so whatever the active memory model carries on that byte travels with it:

    * Under ``ConcreteDomain`` + ``FlatByteMemory`` the value is a plain ``int``
      and this is byte-IDENTICAL to the old ``state.memory[dst] = state.memory[src]``
      shim path — same concrete byte, same result.
    * Under ``TaintDomain`` + ``TaintedMemory`` the value is a ``TaintedValue``
      whose per-byte shadow label set is read by ``load_value`` and re-tagged
      onto ``dst`` by ``store_value`` — so taint flows src→dst across the copy.

    ``state.load`` already does the binary-image fallback, so a static
    ``.rodata`` source byte (never explicitly stored) still copies correctly.

    The control-flow decisions in the copy summaries (NUL detection, strlen,
    the ``n`` bound) are made separately via ``_read_concrete_byte`` /
    ``_concrete_strlen`` — this helper ONLY moves the byte, it does not decide
    how many bytes to move.
    """
    value = state.load(src, 1)
    state.store(dst, value, 1)


def _concrete_strlen(state: "State[Any]", addr: int, max_len: int = 4096) -> Optional[int]:
    """Length of the concrete C string at `addr`, or `None` if not all mapped.

    Walks bytes until a NUL. Returns `None` if any byte is unmapped /
    non-concrete before the terminator, or if no NUL is seen within
    `max_len` (a guard against runaway scans on unterminated data).
    """
    for i in range(max_len):
        b = _read_concrete_byte(state, addr + i)
        if b is None:
            return None
        if b == 0:
            return i
    return None


# -- strcpy(dst, src) -----------------------------------------------------
def _summary_strcpy(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Copy the NUL-terminated string at `src` to `dst`, including the NUL.

    Concrete-only: requires both pointers concrete and the source bytes
    mapped through the terminator. Returns `dst` (C `char *strcpy`). On a
    non-concrete operand or a hole in the source, leaves `dst` untouched
    and returns `dst` if known, else `undef`.
    """
    dst = _arg_int(state, 0)
    src = _arg_int(state, 1)
    if dst is not None and src is not None:
        n = _concrete_strlen(state, src)
        if n is not None:
            # Copy through the value path so taint (TaintedMemory) flows
            # src→dst; byte-identical for concrete emulation.  The byte COUNT
            # (n+1, through the NUL) is decided above via _concrete_strlen.
            for i in range(n + 1):  # +1 to copy the terminating NUL
                _copy_byte_value(state, dst + i, src + i)
            _log_debug(f"procedures.strcpy: {src:#x} → {dst:#x} ({n} chars)")
            return state.domain.const_ptr(dst, _ptr_size(state))
        _log_debug("procedures.strcpy: source string not concrete-mapped; skipping")
        return state.domain.const_ptr(dst, _ptr_size(state))
    _log_debug("procedures.strcpy: non-concrete pointer(s); skipping copy")
    return state.domain.undef(_ptr_size(state))


# -- strncpy(dst, src, n) -------------------------------------------------
def _summary_strncpy(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Copy at most `n` bytes from `src` to `dst`, NUL-padding the remainder.

    Matches C `strncpy`: copies up to the source NUL, then pads `dst` with
    NULs out to `n` bytes. Concrete-only on `dst`/`src`/`n`. Returns `dst`.
    """
    dst = _arg_int(state, 0)
    src = _arg_int(state, 1)
    n = _arg_int(state, 2)
    if dst is not None and src is not None and n is not None and n >= 0:
        hit_nul = False
        for i in range(n):
            if not hit_nul:
                # Concrete byte drives the NUL decision (image-fallback aware);
                # the byte itself is MOVED through the value path so taint flows.
                b = _read_concrete_byte(state, src + i)
                if b is None:
                    # Source byte unknown — drop the destination byte rather
                    # than write a guessed value.
                    state.memory.pop(dst + i, None)
                    continue
                if b == 0:
                    hit_nul = True
                _copy_byte_value(state, dst + i, src + i)
            else:
                state.store(dst + i, state.domain.const(0, 1), 1)  # NUL-pad tail
        _log_debug(f"procedures.strncpy: {src:#x} → {dst:#x} (n={n})")
        return state.domain.const_ptr(dst, _ptr_size(state))
    _log_debug("procedures.strncpy: non-concrete operand(s); skipping copy")
    return state.domain.undef(_ptr_size(state))


# -- strcat(dst, src) -----------------------------------------------------
def _summary_strcat(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Append the string at `src` onto the end of the string at `dst`.

    Finds the NUL at the end of `dst`, then copies `src` (with its NUL)
    starting there. Concrete-only. Returns `dst`.
    """
    dst = _arg_int(state, 0)
    src = _arg_int(state, 1)
    if dst is not None and src is not None:
        dlen = _concrete_strlen(state, dst)
        slen = _concrete_strlen(state, src)
        if dlen is not None and slen is not None:
            # dst end is found via _concrete_strlen (control flow unchanged);
            # the appended bytes are MOVED through the value path so taint flows.
            for i in range(slen + 1):  # +1 for the terminating NUL
                _copy_byte_value(state, dst + dlen + i, src + i)
            _log_debug(f"procedures.strcat: {src:#x} → {dst:#x}+{dlen} ({slen} chars)")
            return state.domain.const_ptr(dst, _ptr_size(state))
        _log_debug("procedures.strcat: dst/src not concrete-mapped; skipping")
        return state.domain.const_ptr(dst, _ptr_size(state))
    _log_debug("procedures.strcat: non-concrete pointer(s); skipping")
    return state.domain.undef(_ptr_size(state))


# -- strcmp(s1, s2) -------------------------------------------------------
def _summary_strcmp(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Compare the C strings at `s1` and `s2`; return -1 / 0 / +1.

    Concrete-only; returns `undef` if either pointer is non-concrete or a
    byte is unmapped before a decision is reached. The sign convention
    matches the C contract (difference of the first unequal byte).
    """
    s1 = _arg(state, 0)
    s2 = _arg(state, 1)
    if isinstance(s1, int) and isinstance(s2, int):
        i = 0
        while True:
            b1 = _read_concrete_byte(state, s1 + i)
            b2 = _read_concrete_byte(state, s2 + i)
            if b1 is None or b2 is None:
                _log_debug("procedures.strcmp: byte not concrete-mapped; undef")
                return state.domain.undef(4)
            if b1 != b2:
                return state.domain.const(1 if b1 > b2 else _twos(-1, 4), 4)
            if b1 == 0:  # both NUL → equal
                return state.domain.const(0, 4)
            i += 1
    _log_debug("procedures.strcmp: non-concrete pointer(s); undef")
    return state.domain.undef(4)


# -- strncmp(s1, s2, n) ---------------------------------------------------
def _summary_strncmp(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Compare at most `n` bytes of the strings at `s1` and `s2`.

    Like `strcmp` but bounded by `n`; returns 0 if the first `n` bytes
    match (or both strings end first). Concrete-only.
    """
    s1 = _arg(state, 0)
    s2 = _arg(state, 1)
    n = _arg(state, 2)
    if isinstance(s1, int) and isinstance(s2, int) and isinstance(n, int) and n >= 0:
        for i in range(n):
            b1 = _read_concrete_byte(state, s1 + i)
            b2 = _read_concrete_byte(state, s2 + i)
            if b1 is None or b2 is None:
                _log_debug("procedures.strncmp: byte not concrete-mapped; undef")
                return state.domain.undef(4)
            if b1 != b2:
                return state.domain.const(1 if b1 > b2 else _twos(-1, 4), 4)
            if b1 == 0:
                return state.domain.const(0, 4)
        return state.domain.const(0, 4)
    _log_debug("procedures.strncmp: non-concrete operand(s); undef")
    return state.domain.undef(4)


# -- memset(ptr, c, n) ----------------------------------------------------
def _summary_memset(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Fill `n` bytes at `ptr` with `(c & 0xFF)`. Concrete-only. Returns `ptr`."""
    ptr = _arg(state, 0)
    c = _arg(state, 1)
    n = _arg(state, 2)
    if isinstance(ptr, int) and isinstance(c, int) and isinstance(n, int) and n >= 0:
        byte = c & 0xFF
        for i in range(n):
            state.memory[ptr + i] = byte
        _log_debug(f"procedures.memset: {ptr:#x} ← {byte:#04x} × {n}")
        return state.domain.const_ptr(ptr, _ptr_size(state))
    _log_debug("procedures.memset: non-concrete operand(s); skipping fill")
    return state.domain.undef(_ptr_size(state))


# -- memcmp(a, b, n) ------------------------------------------------------
def _summary_memcmp(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Compare `n` bytes at `a` and `b`; return -1 / 0 / +1. Concrete-only."""
    a = _arg(state, 0)
    b = _arg(state, 1)
    n = _arg(state, 2)
    if isinstance(a, int) and isinstance(b, int) and isinstance(n, int) and n >= 0:
        for i in range(n):
            ba = _read_concrete_byte(state, a + i)
            bb = _read_concrete_byte(state, b + i)
            if ba is None or bb is None:
                _log_debug("procedures.memcmp: byte not concrete-mapped; undef")
                return state.domain.undef(4)
            if ba != bb:
                return state.domain.const(1 if ba > bb else _twos(-1, 4), 4)
        return state.domain.const(0, 4)
    _log_debug("procedures.memcmp: non-concrete operand(s); undef")
    return state.domain.undef(4)


# -- atoi(s) --------------------------------------------------------------
def _summary_atoi(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Parse a leading ASCII decimal int from the string at `s` (32-bit).

    Skips leading ASCII whitespace, honours a single optional `+`/`-`, then
    consumes `'0'`–`'9'`. Mirrors `SimAtoi`'s concrete path. Concrete-only;
    returns 0 if the pointer is non-concrete or unmapped (C returns 0 on a
    non-numeric string anyway, so 0 is a safe sentinel here).
    """
    s = _arg(state, 0)
    if not isinstance(s, int):
        _log_debug("procedures.atoi: non-concrete pointer; returning 0")
        return state.domain.const(0, 4)
    i = 0
    # Skip leading whitespace (space, tab, newline, CR, VT, FF).
    while True:
        b = _read_concrete_byte(state, s + i)
        if b is None:
            return state.domain.const(0, 4)
        if b not in (0x20, 0x09, 0x0A, 0x0D, 0x0B, 0x0C):
            break
        i += 1
    sign = 1
    if b in (0x2B, 0x2D):  # '+' / '-'
        if b == 0x2D:
            sign = -1
        i += 1
    value = 0
    saw_digit = False
    while True:
        b = _read_concrete_byte(state, s + i)
        if b is None or not (0x30 <= b <= 0x39):
            break
        value = value * 10 + (b - 0x30)
        saw_digit = True
        i += 1
    if not saw_digit:
        return state.domain.const(0, 4)
    _log_debug(f"procedures.atoi: {s:#x} → {sign * value}")
    return state.domain.const(_twos(sign * value, 4), 4)


# -- calloc(nmemb, size) --------------------------------------------------
def _summary_calloc(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Allocate `nmemb * size` zero-initialised bytes from the fake heap.

    Bumps the same fake-heap allocator as `malloc`, then writes NULs across
    the requested span so a subsequent read sees zeros (C `calloc`'s
    guarantee). Non-concrete sizes fall back to a 64-byte bump, uninitialised.
    """
    nmemb = _arg(state, 0)
    size = _arg(state, 1)
    if isinstance(nmemb, int) and isinstance(size, int) and nmemb >= 0 and size >= 0:
        total = nmemb * size
    else:
        total = 0
    addr = _next_fake_heap(state, total if total > 0 else 64)
    for i in range(total):
        state.memory[addr + i] = 0
    _log_debug(f"procedures.calloc: {nmemb}×{size} → {addr:#x} (zeroed {total})")
    return state.domain.const_ptr(addr, _ptr_size(state))


# -- realloc(ptr, size) ---------------------------------------------------
def _summary_realloc(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Allocate a fresh `size`-byte block and copy the old contents over.

    The fake heap never frees, so `realloc` always returns a NEW block and
    copies as many bytes as are concretely mapped from the old pointer. We
    don't know the old allocation size, so we copy until the first unmapped
    byte (bounded by `size`). `realloc(NULL, size)` behaves like `malloc`.
    """
    ptr = _arg(state, 0)
    size = _arg(state, 1)
    new_size = int(size) if isinstance(size, int) and size > 0 else 64
    addr = _next_fake_heap(state, new_size)
    if isinstance(ptr, int) and ptr != 0:
        for i in range(new_size):
            b = _read_concrete_byte(state, ptr + i)
            if b is None:
                break
            state.memory[addr + i] = b
    _log_debug(f"procedures.realloc: {ptr if isinstance(ptr, int) else '?'} "
               f"size={new_size} → {addr:#x}")
    return state.domain.const_ptr(addr, _ptr_size(state))


# -- getenv(name) ---------------------------------------------------------
def _summary_getenv(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Model an empty environment: always return NULL.

    A real environment model is out of scope for the concrete emulator;
    returning NULL is the safe, common-case answer (variable not set) and
    keeps callers that null-check the result on a well-defined path.
    """
    name = _arg(state, 0)
    if isinstance(name, int):
        var = _read_cstring(state, name)
        if var is not None:
            _log_debug(f"procedures.getenv: {var!r} → NULL (empty env model)")
    return state.domain.const_ptr(0, _ptr_size(state))


# -- snprintf(str, size, fmt, ...) ----------------------------------------
def _summary_snprintf(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Best-effort `snprintf`: copy a literal (no-conversion) format string.

    Full printf-style format expansion (decoding `%`-conversions and their
    variadic args) is out of scope. As a useful approximation, when the
    format string contains NO `%` conversions we copy it verbatim into the
    `size`-bounded destination buffer (NUL-terminated) and return its
    length. Any `%` present means we can't faithfully render the output, so
    we leave the buffer untouched and return 0. Concrete-only.
    """
    dst = _arg(state, 0)
    size = _arg(state, 1)
    fmt = _arg(state, 2)
    if isinstance(dst, int) and isinstance(size, int) and isinstance(fmt, int):
        text = _read_cstring(state, fmt)
        if text is not None and "%" not in text:
            data = text.encode("latin-1")
            # Honour the size bound: write at most size-1 chars + a NUL.
            limit = max(size - 1, 0)
            written = data[:limit]
            for i, byte in enumerate(written):
                state.memory[dst + i] = byte
            if size > 0:
                state.memory[dst + len(written)] = 0  # terminating NUL
            _log_debug(f"procedures.snprintf: {dst:#x} ← {text!r} (size={size})")
            # C returns the length that WOULD have been written (full text).
            return state.domain.const(len(data), 4)
        _log_debug("procedures.snprintf: format has conversions / not mapped; no-op")
    return state.domain.const(0, 4)


def _twos(value: int, size: int) -> int:
    """Return `value`'s two's-complement bit pattern at `size` bytes.

    Lets the comparison summaries return a literal `-1` as the unsigned bit
    pattern the ConcreteDomain stores (`0xFFFFFFFF` at 4 bytes), so a caller
    that reinterprets the result as signed sees `-1`.
    """
    return value & ((1 << (size * 8)) - 1)


# -- exit(code) -----------------------------------------------------------
def _summary_exit(state: "State[Any]", bv: Any, callee: Any) -> Any:
    """Signal the engine to halt the run, recording the exit status.

    `exit` terminates the process, so the engine must stop walking after
    this call. We set `state.globals["_exited"] = True` (the halt signal
    the engine polls after each step) and `state.globals["_exit_status"]`
    to the integer code. This unifies the libc-`exit` path with the raw
    `exit`/`exit_group` syscall path, which already sets the same flag.

    The `state.globals` access is guarded: it is a lazily-created plugin,
    and an exotic / minimal state may not expose one. If we can't reach
    it, we degrade to the prior log-and-fall-through behaviour rather
    than crashing the summary (which would still be caught by
    `apply_summary_if_any`, but losing the diagnostic).

    Returns `None` — `exit` is `noreturn`, so there is no return value to
    write into the result register.
    """
    code = _arg(state, 0)
    code_int = int(code) if isinstance(code, int) else None
    code_repr = f"{code_int:#x}" if code_int is not None else "<undef>"
    try:
        state.globals["_exited"] = True
        state.globals["_exit_status"] = code_int
        _log_debug(
            f"procedures.exit: called with code={code_repr}; signaling halt"
        )
    except Exception:  # pragma: no cover - states without a globals plugin
        _log_debug(
            f"procedures.exit: called with code={code_repr} "
            f"(no globals plugin; cannot signal halt — falling through)"
        )
    return None


_BUILTINS: list[ProcedureSummary] = [
    ProcedureSummary("puts", 1, _summary_puts),
    ProcedureSummary("printf", -1, _summary_printf),  # variadic
    ProcedureSummary("malloc", 1, _summary_malloc),
    ProcedureSummary("free", 1, _summary_free),
    ProcedureSummary("memcpy", 3, _summary_memcpy),
    ProcedureSummary("strlen", 1, _summary_strlen),
    ProcedureSummary("exit", 1, _summary_exit),
    # Concrete string / memory / conversion summaries (modest expansion so
    # real-binary emulation falls through to "unimplemented call" less often).
    ProcedureSummary("strcpy", 2, _summary_strcpy),
    ProcedureSummary("strncpy", 3, _summary_strncpy),
    ProcedureSummary("strcat", 2, _summary_strcat),
    ProcedureSummary("strcmp", 2, _summary_strcmp),
    ProcedureSummary("strncmp", 3, _summary_strncmp),
    ProcedureSummary("memset", 3, _summary_memset),
    ProcedureSummary("memcmp", 3, _summary_memcmp),
    ProcedureSummary("atoi", 1, _summary_atoi),
    ProcedureSummary("calloc", 2, _summary_calloc),
    ProcedureSummary("realloc", 2, _summary_realloc),
    ProcedureSummary("getenv", 1, _summary_getenv),
    ProcedureSummary("snprintf", -1, _summary_snprintf),  # variadic
]


def default_registry() -> ProcedureRegistry:
    """Return a fresh `ProcedureRegistry` pre-populated with libc summaries.

    Each call returns a *new* registry instance so adapters can mutate
    theirs without leaking state across runs.
    """
    reg = ProcedureRegistry()
    for s in _BUILTINS:
        reg.register(s)
    return reg


# ----------------------------------------------------------------------
# Adapter integration helper
# ----------------------------------------------------------------------
def callee_name(callee: Any) -> Optional[str]:
    """Best-effort extract a stable symbol name from a BN `Function`.

    BN's `Function` exposes `.name` (frequently demangled) and
    `.symbol.short_name` (raw symbol). We prefer `.symbol.short_name`
    since that's what `puts`/`_puts` look like in the binary; fall back
    to `.name`.
    """
    if callee is None:
        return None
    symbol = getattr(callee, "symbol", None)
    if symbol is not None:
        short = getattr(symbol, "short_name", None)
        if isinstance(short, str) and short:
            return short
    name = getattr(callee, "name", None)
    if isinstance(name, str) and name:
        return name
    return None


def apply_summary_if_any(
    state: "State[Any]",
    callee: Any,
    registry: Optional[ProcedureRegistry],
) -> bool:
    """If `callee` has a registered summary, apply it and return True.

    Looks up the callee's name through `callee_name`, finds a matching
    summary in `registry`, calls `summary.apply(state, state.bv,
    callee)`, and writes the return value into the architecture's
    return register (if the summary returned a non-`None` value).

    Returns `True` if a summary was applied (caller should treat the
    call as handled — i.e. NOT push a frame), `False` if no summary
    matched (caller falls back to the engine's normal call behaviour).
    """
    if registry is None:
        return False
    name = callee_name(callee)
    if name is None:
        return False
    summary = registry.lookup(name)
    if summary is None:
        return False
    # Store the callee BN Function so _arg / _ptr_size / _write_return_value
    # can thread it into resolve_call_abi (rung-1 per-function CC).
    _prev_callee: Any = None
    _stored_callee = False
    try:
        _prev_callee = state.globals.get("_active_callee")
        state.globals["_active_callee"] = callee
        _stored_callee = True
    except Exception:
        pass  # state has no globals plugin — proceed without per-func CC
    try:
        value = summary.apply(state, state.bv, callee)
        # Write the return value while _active_callee is STILL set, so the
        # return register resolves via the same (rung-1) per-function CC as the
        # argument reads did. Doing this after the finally-restore would resolve
        # it via the platform default (rung-2) instead. Harmless today —
        # the integer return register is CC-invariant per arch — but correct by
        # construction for any future CC-dependent return register.
        if value is not None:
            _write_return_value(state, value)
    except Exception as exc:  # pragma: no cover - defensive
        _log_warn(
            f"procedures: summary for {name!r} raised {type(exc).__name__}: "
            f"{exc}; treating call as a no-op"
        )
        return True
    finally:
        # Restore the previous callee (supports nested summaries).
        if _stored_callee:
            try:
                state.globals["_active_callee"] = _prev_callee
            except Exception:
                pass
    return True


__all__ = [
    "ProcedureSummary",
    "ProcedureRegistry",
    "default_registry",
    "callee_name",
    "apply_summary_if_any",
    "_read_sym_byte",
]
