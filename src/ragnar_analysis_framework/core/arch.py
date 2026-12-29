"""ABI resolver — BN-derived calling-convention capture.

Introduces ``CallABI`` (a frozen dataclass describing arg/ret/ptr/shadow/
endianness for one ABI invocation) and ``resolve_call_abi(state, func)``
which derives it from Binary Ninja with a three-rung priority chain:

  1. ``func.calling_convention`` — per-function CC (honours __stdcall /
     __fastcall mixes in a single binary).
  2. ``bv.platform.default_calling_convention`` — the correct C ABI for the
     loaded OS/arch pair.
  3. Hardcoded fallback keyed on ``(platform_substring, arch_name)`` — the
     BN-less rung used by unit tests with fake ``bv`` objects.  Real BN runs
     never reach this rung.

``CallABI.stack_arg_addr(idx, sp)`` computes the address of the ``idx``-th
stack-passed argument at the point a procedure summary runs.  The formula is
``sp + shadow_space + idx * ptr_size``.

There is deliberately NO return-address term.  A summary replaces the callee,
so it runs at the call site, before the return address is saved.  At that point
the stack pointer is at the base of the caller's outgoing-argument area on
*every* architecture.  ``visit_llil_call`` saves the return address only when it
enters a callee, and ``visit_llil_tailcall`` drops the one that is already
there before it runs a summary.  ``shadow_space`` is the area that sits between
SP and the first stack argument: 32 bytes for win64, 16 bytes for the MIPS o32
argument save area, the PowerPC linkage area, 0 elsewhere.

Entering a function
-------------------
``prepare_call`` and ``prepare_entry`` put a state into the condition that a
caller would leave it in: a stack pointer, a return address, the arguments, and
the registers that position-independent code expects to hold the address of the
function (``$t9`` on MIPS, ``r12`` on 64-bit PowerPC).

BN-less importability
---------------------
No ``binaryninja`` symbol is imported at module top.  ``bv.platform``,
``bv.arch``, and ``func.calling_convention`` are all reached via ``getattr``
with safe defaults, so a ``types.SimpleNamespace`` fake resolves to the
rung-3 fallback cleanly.

Caching
-------
The resolved ``CallABI`` is cached on ``state.globals`` keyed by a string
``"_call_abi_{func_start}_{arch_name}"`` so it is never computed twice per
function per state.  No module-level cache — that would leak across ``bv``
instances and between unit-test runs.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_debug,
    _log_warn,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Rung-3 fallback tables (BN-less / test-only).
# Keyed on (platform_substring, arch_name): platform_substring is the
# lower-cased substring to search for in the platform name (e.g. "windows"),
# or "" to mean "any / non-windows".
# ---------------------------------------------------------------------------

# (platform_substring_match, arch_name) → arg_regs
# platform_substring_match = "windows" means the platform name contains
# "windows"; "" means non-windows / default.
_FALLBACK_ARG_REGS: dict[tuple[str, str], tuple[str, ...]] = {
    # x86-64 — two ABI variants keyed by platform substring
    ("windows", "x86_64"): ("rcx", "rdx", "r8", "r9"),  # win64 fastcall
    ("", "x86_64"): ("rdi", "rsi", "rdx", "rcx", "r8", "r9"),  # sysv
    # aarch64 / arm64 — AAPCS64
    ("", "aarch64"): ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
    ("", "arm64"): ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
    # 32-bit ARM — AAPCS
    ("", "armv7"): ("r0", "r1", "r2", "r3"),
    ("", "thumb2"): ("r0", "r1", "r2", "r3"),
    ("", "armv7eb"): ("r0", "r1", "r2", "r3"),
    ("", "thumb2eb"): ("r0", "r1", "r2", "r3"),
    # MIPS o32 (LE + BE)
    ("", "mips32"): ("$a0", "$a1", "$a2", "$a3"),
    ("", "mipsel32"): ("$a0", "$a1", "$a2", "$a3"),
    # MIPS n64 — args 5-8 are architecturally $a4-$a7, but BN's lifter/CC
    # NAMES those physical registers $t0-$t3 (verified against BN's own n64
    # calling_convention.int_arg_regs). Register names here must match BN's
    # vocabulary because state.regs is keyed by it — using the spec names
    # ($a4-$a7) would fail to read. This fallback is BN-less-test-only anyway;
    # real n64 binaries resolve via rung-2 (BN's platform CC) directly.
    ("", "mips64"): ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
    ("", "mipsel64"): ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
    ("", "cavium-mips64"): ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
    # i386 / x86-32 — cdecl: all args on the stack (empty tuple)
    ("windows", "i386"): (),  # stdcall/cdecl — stack
    ("windows", "x86"): (),
    ("", "i386"): (),  # cdecl — stack
    ("", "x86"): (),
    # RISC-V — RISC-V calling convention (RVG/RVGC psABI): a0-a7 for args.
    # Source: RISC-V ELF psABI (riscv-non-isa/riscv-elf-psabi-doc §3).
    # Both 32-bit (rv32gc) and 64-bit (rv64gc) use the same register names.
    ("", "rv32gc"): ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"),
    ("", "rv64gc"): ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"),
    # PowerPC — ELF ABI (32-bit: SYSV PPC EABI; 64-bit: ELFv2).
    # Source: PowerPC 32-bit ABI Supplement §3.3; IBM POWER ELFv2 ABI §2.2.
    # r3-r10 for integer args; r3 for return.  All variants (BE/LE) share names.
    ("", "ppc"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppc64"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppc_le"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppc64_le"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    # MSP430 — MSPABI (TI MSP430 ABI §4.3): r15,r14,r13,r12 for integer args.
    # Source: SPNU151W §4.3 "Register Conventions" (Texas Instruments MSP430
    # ABI).  16-bit ISA; ptr_size=2.  No Linux/POSIX syscall ABI.
    ("", "msp430"): ("r15", "r14", "r13", "r12"),
    # Embedded PowerPC variants — SPE (e500/automotive), VLE (variable-length-
    # encoding), paired-single, QPX.  All share the PPC family integer ABI
    # (r3-r10 args, r3 ret) and are big-endian 32-bit (ptr=4).  Real RE targets
    # (e.g. automotive ECUs).  BN exposes these as distinct arch names.
    ("", "ppc_spe"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppcvle"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppc_ps"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    ("", "ppc_qpx"): ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"),
    # r5900l — PlayStation-2 Emotion Engine (MIPS-based).  BN's default CC is
    # ``ps2`` (PS2-specific): args $a0-$a3, ret $v0.  Little-endian, ptr 4.
    ("", "r5900l"): ("$a0", "$a1", "$a2", "$a3"),
    # MIPS-III ISA (BE + LE).  BN's DEFAULT CC for these is o32 (verified), so
    # the o32 integer arg ABI applies: $a0-$a3, ret $v0.  ptr 4.
    ("", "mips3"): ("$a0", "$a1", "$a2", "$a3"),
    ("", "mipsel3"): ("$a0", "$a1", "$a2", "$a3"),
    # x86_16 — 16-bit real-mode x86.  BN exposes NO default calling convention
    # (DOS conventions are interrupt/stack-based and vary), so arg_regs is empty
    # and ret_reg is None.  Recognized only for ptr_size=2 / sp.  (No entry here
    # for ret; the generic-key lookup returns () for args.)
}

_FALLBACK_RET_REG: dict[tuple[str, str], str] = {
    ("windows", "x86_64"): "rax",
    ("", "x86_64"): "rax",
    ("", "aarch64"): "x0",
    ("", "arm64"): "x0",
    ("", "armv7"): "r0",
    ("", "thumb2"): "r0",
    ("", "armv7eb"): "r0",
    ("", "thumb2eb"): "r0",
    ("", "mips32"): "$v0",
    ("", "mipsel32"): "$v0",
    ("", "mips64"): "$v0",
    ("", "mipsel64"): "$v0",
    ("", "cavium-mips64"): "$v0",
    ("windows", "i386"): "eax",
    ("windows", "x86"): "eax",
    ("", "i386"): "eax",
    ("", "x86"): "eax",
    # RISC-V: a0 is the integer return register (RISC-V psABI §3).
    ("", "rv32gc"): "a0",
    ("", "rv64gc"): "a0",
    # PowerPC: r3 is the return register (PPC ELF ABI / ELFv2 ABI).
    ("", "ppc"): "r3",
    ("", "ppc64"): "r3",
    ("", "ppc_le"): "r3",
    ("", "ppc64_le"): "r3",
    # MSP430: r15 is the return register (SPNU151W §4.3).
    ("", "msp430"): "r15",
    # Embedded PowerPC variants: r3 is the return register (PPC ELF ABI).
    ("", "ppc_spe"): "r3",
    ("", "ppcvle"): "r3",
    ("", "ppc_ps"): "r3",
    ("", "ppc_qpx"): "r3",
    # r5900l (PS2 EE / MIPS): $v0 is the return register (ps2 CC).
    ("", "r5900l"): "$v0",
    # MIPS-III (o32 default CC): $v0 is the return register.
    ("", "mips3"): "$v0",
    ("", "mipsel3"): "$v0",
    # x86_16: no default CC — ret_reg is None (no entry).
}

_FALLBACK_PTR_SIZE: dict[str, int] = {
    "x86_64": 8,
    "aarch64": 8,
    "arm64": 8,
    "armv7": 4,
    "thumb2": 4,
    "armv7eb": 4,
    "thumb2eb": 4,
    "mips32": 4,
    "mipsel32": 4,
    "mips64": 8,
    "mipsel64": 8,
    "cavium-mips64": 8,
    "i386": 4,
    "x86": 4,
    # RISC-V: rv32gc is 32-bit (ptr=4), rv64gc is 64-bit (ptr=8).
    "rv32gc": 4,
    "rv64gc": 8,
    # PowerPC: 32-bit variants (ppc / ppc_le) have ptr=4; 64-bit have ptr=8.
    "ppc": 4,
    "ppc_le": 4,
    "ppc64": 8,
    "ppc64_le": 8,
    # MSP430: 16-bit microcontroller — ptr_size=2.
    "msp430": 2,
    # Embedded PowerPC variants: all 32-bit, big-endian (ptr=4).
    "ppc_spe": 4,
    "ppcvle": 4,
    "ppc_ps": 4,
    "ppc_qpx": 4,
    # r5900l (PS2 EE / MIPS): 32-bit, ptr=4.
    "r5900l": 4,
    # MIPS-III (mips3 BE / mipsel3 LE): 32-bit ISA target, ptr=4.
    "mips3": 4,
    "mipsel3": 4,
    # x86_16: 16-bit real-mode x86 — ptr_size=2.
    "x86_16": 2,
}


def _fallback_key(platform_name: Optional[str], arch_name: str) -> tuple[str, str]:
    """Derive the rung-3 lookup key from platform name + arch name.

    Returns ``("windows", arch_name)`` if the platform name (lower-cased)
    contains ``"windows"``, else ``("", arch_name)``.
    """
    plat_lower = (platform_name or "").lower()
    if "windows" in plat_lower:
        return ("windows", arch_name)
    return ("", arch_name)


def fallback_abi(arch_name: str) -> tuple[tuple[str, ...], Optional[str], int]:
    """Return ``(arg_regs, ret_reg, ptr_size)`` for ``arch_name`` (non-windows).

    This is the SINGLE SOURCE OF TRUTH for the BN-less ABI fallback tables.
    It reads the generic ``("", arch_name)`` entries of ``_FALLBACK_ARG_REGS``
    and ``_FALLBACK_RET_REG`` plus ``_FALLBACK_PTR_SIZE``.  Defaults match the
    rung-3 resolver: unknown arg regs → ``()``, unknown ret reg → ``None``,
    unknown ptr size → ``8``.

    ``core/procedures.py`` derives its module-level ``_ARG_REGS`` / ``_RET_REGS``
    / ``_PTR_SIZE`` dicts from this so there is exactly one place that knows the
    per-arch fallback ABI (``CallingConvention`` then inherits all arches for
    free).  Windows-specific entries (e.g. win64 fastcall) are deliberately NOT
    surfaced here — they live behind the ``("windows", ...)`` keys and are only
    reachable via ``resolve_call_abi``'s platform-aware rung-3 path.
    """
    arg_regs = _FALLBACK_ARG_REGS.get(("", arch_name), ())
    ret_reg = _FALLBACK_RET_REG.get(("", arch_name))
    ptr_size = _FALLBACK_PTR_SIZE.get(arch_name, 8)
    return (arg_regs, ret_reg, ptr_size)


# ---------------------------------------------------------------------------
# shadow_space and sp_reg helpers
# ---------------------------------------------------------------------------

# Where a simulated stack, process data and heap go.  The low layout is for
# targets whose addresses must fit in 32 bits.  It includes 64-bit PowerPC,
# because Binary Ninja lifts 64-bit PowerPC address arithmetic at 32 bits.
STACK_TOP: int = 0x7FFF_F000_0000
DATA_REGION_BASE: int = 0x7FFF_0000_0000
HEAP_BASE: int = 0x7F_0000_0000
_LOW_STACK_TOP = 0x7FFF_0000
_LOW_DATA_REGION_BASE = 0x7000_0000
_LOW_HEAP_BASE = 0x6000_0000

# The outermost function returns here.  Nothing is mapped at this address.
ENTRY_RETURN_ADDRESS = 0xFFFF_FFF0

_PPC64_ARCH_NAMES: frozenset[str] = frozenset({"ppc64", "ppc64_le"})
_PPC32_ARCH_NAMES: frozenset[str] = frozenset(
    {"ppc", "ppc_le", "ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"}
)
# Used only when the architecture object does not say whether it has a link
# register.  Binary Ninja reports no link register for exactly these.
_PUSHES_RETURN_ADDRESS: frozenset[str] = frozenset({"x86", "i386", "x86_64", "x86_16"})
_UNKNOWN = object()

# MIPS o32 reserves a 16-byte argument save ("home") area at the base of the
# outgoing-argument region for $a0-$a3, so the first STACK-passed arg (the 5th)
# sits at [$sp + 16]. n32/n64/mips64 have no such fixed o32 save area.
_MIPS_O32_ARCH_NAMES: frozenset[str] = frozenset({"mips32", "mipsel32"})
_MIPS_ARCH_NAMES: frozenset[str] = _MIPS_O32_ARCH_NAMES | {
    "mips64", "mipsel64", "cavium-mips64", "mips3", "mipsel3", "r5900l",
}

# SP register name per arch family (for BN-less fallback / when BN's
# arch.stack_pointer is unavailable).  Mirrors the _SP_REGS dict in
# core/sim/simos.py but is the authoritative copy for the ABI resolver.
_FALLBACK_SP_REGS: dict[str, str] = {
    "x86_64": "rsp",
    "x86": "esp",
    "i386": "esp",
    "aarch64": "sp",
    "arm64": "sp",
    "armv7": "sp",
    "thumb2": "sp",
    "armv7eb": "sp",
    "thumb2eb": "sp",
    "mips32": "$sp",
    "mipsel32": "$sp",
    "mips64": "$sp",
    "mipsel64": "$sp",
    "cavium-mips64": "$sp",
    # RISC-V: sp is the stack pointer (RISC-V psABI §2.1, x2 = sp).
    "rv32gc": "sp",
    "rv64gc": "sp",
    # PowerPC: r1 is the dedicated stack pointer (PPC ELF ABI §3.2).
    "ppc": "r1",
    "ppc_le": "r1",
    "ppc64": "r1",
    "ppc64_le": "r1",
    # MSP430: sp (r1) is the stack pointer (SPNU151W §2.1).
    "msp430": "sp",
    # Embedded PowerPC variants: r1 is the dedicated stack pointer (PPC ELF ABI).
    "ppc_spe": "r1",
    "ppcvle": "r1",
    "ppc_ps": "r1",
    "ppc_qpx": "r1",
    # r5900l (PS2 EE / MIPS): $sp is the stack pointer.
    "r5900l": "$sp",
    # MIPS-III (mips3 / mipsel3): $sp is the stack pointer.
    "mips3": "$sp",
    "mipsel3": "$sp",
    # x86_16: sp is the 16-bit stack pointer.
    "x86_16": "sp",
}


def _shadow_space_for(
    platform_name: Optional[str], arch_name: str, bv: Any = None
) -> int:
    """Bytes between SP (at summary time) and the first stack-passed argument.

    This is the caller-reserved home/save area — NOT a return-address slot
    (see the module docstring). Values:

    * win64 (Windows + x86_64): 32-byte shadow/home space.
    * MIPS o32 (``mips32`` / ``mipsel32``): 16-byte argument save area.
    * 32-bit PowerPC: 8 bytes, the back chain and the saved link register.
    * 64-bit PowerPC: the linkage area and the save area for the eight register
      arguments, 96 bytes in version 2 of the ELF ABI and 112 in version 1.
    * everything else: 0 — SP points straight at the first stack argument.
    """
    if _is_win64(platform_name, arch_name):
        return 32
    if arch_name in _MIPS_O32_ARCH_NAMES:
        return 16
    if arch_name in _PPC32_ARCH_NAMES:
        return 8
    if arch_name in _PPC64_ARCH_NAMES:
        return 112 if _uses_function_descriptors(bv, arch_name) else 96
    return 0


def _uses_function_descriptors(bv: Any, arch_name: str) -> bool:
    """True for version 1 of the 64-bit PowerPC ELF ABI.

    It keeps function descriptors in ``.opd``.  Little-endian targets always
    use version 2.
    """
    if arch_name != "ppc64":
        return False
    get_section = getattr(bv, "get_section_by_name", None)
    return get_section is not None and get_section(".opd") is not None


def _sp_reg_for_arch(arch: Any, arch_name: str) -> Optional[str]:
    """Resolve the stack-pointer register name for ``arch_name``.

    Prefers ``arch.stack_pointer`` (a string attribute on a real BN
    Architecture); falls back to the ``_FALLBACK_SP_REGS`` table.
    Returns ``None`` for completely unknown arches.
    """
    # BN's arch.stack_pointer is a str on real BN Architecture objects.
    sp = getattr(arch, "stack_pointer", None)
    if isinstance(sp, str) and sp:
        return sp
    return _FALLBACK_SP_REGS.get(arch_name)


# ---------------------------------------------------------------------------
# CallABI — the resolved calling-convention descriptor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CallABI:
    """Resolved calling-convention descriptor for one function invocation.

    All fields are immutable (frozen dataclass).  Derived once per function
    per state via ``resolve_call_abi`` and cached on ``state.globals``.

    Attributes
    ----------
    arg_regs : tuple[str, ...]
        Integer argument registers in order.  Empty for cdecl/stdcall
        where all args are stack-passed.
    ret_reg : str or None
        Integer return register, or ``None`` if unknown.
    ptr_size : int
        Pointer width in bytes (4 or 8).
    shadow_space : int
        Bytes of caller-reserved home/save area between SP (at summary time)
        and the first stack argument: 32 for win64, 16 for MIPS o32, the
        linkage area for PowerPC, 0 elsewhere.  This is NOT a return-address slot (see ``stack_arg_addr``).
    endianness : str
        ``"little"`` or ``"big"`` (from ``arch.endianness``).
    sp_reg : str or None
        Stack-pointer register name (e.g. ``"rsp"``, ``"sp"``, ``"$sp"``),
        or ``None`` for unknown architectures.  Used by ``_arg`` /
        ``_arg_int`` to read the current SP from the engine state when
        resolving stack-passed arguments.
    """

    arg_regs: tuple[str, ...]
    ret_reg: Optional[str]
    ptr_size: int
    shadow_space: int
    endianness: str
    sp_reg: Optional[str] = None

    def stack_arg_addr(self, idx: int, sp: int) -> int:
        """Address of the ``idx``-th stack-passed argument at summary time.

        ::

            sp + shadow_space + idx * ptr_size

        There is NO return-address term: a procedure summary runs at the call
        site, before the return address is saved.  So ``sp`` points at the base
        of the caller's outgoing-argument area for *every* architecture; only
        the home/save area (``shadow_space``) sits between it and the first
        stack argument.

        For cdecl/stdcall where ``arg_regs`` is empty, every argument is
        stack-passed and ``idx`` is the 0-based argument index.  For sysv /
        win64 / o32 where some arguments are register-passed, ``idx`` here is
        the *stack* argument index — callers that branch on
        ``idx < len(arg_regs)`` pass the excess ``idx - len(arg_regs)``.
        """
        return sp + self.shadow_space + idx * self.ptr_size


# ---------------------------------------------------------------------------
# Internal BN attribute helpers (all via getattr — BN-less safe)
# ---------------------------------------------------------------------------

def _bn_endianness(arch: Any) -> str:
    """Return ``"little"`` or ``"big"`` from a BN arch object.

    BN's ``arch.endianness`` is a ``binaryninja.Endianness`` enum; the string
    representation of the ``BigEndian`` member contains ``"big"`` (case-
    insensitive).  We stringify and check so a missing or fake arch safely
    defaults to ``"little"``.
    """
    end = getattr(arch, "endianness", None)
    if end is None:
        return "little"
    s = str(end).lower()
    if "big" in s:
        return "big"
    return "little"


def _bn_ptr_size(arch: Any, arch_name: str) -> int:
    """Return pointer width from ``arch.address_size`` with fallback table."""
    size = getattr(arch, "address_size", None)
    if isinstance(size, int) and size > 0:
        return size
    return _FALLBACK_PTR_SIZE.get(arch_name, 8)


def _int_arg_regs(cc_obj: Any) -> Optional[tuple[str, ...]]:
    """Read ``.int_arg_regs`` from a BN CallingConvention object.

    Returns ``None`` if the attribute is missing or not a non-empty
    sequence of strings.  An empty list is a valid result (cdecl) —
    returned as an empty tuple.
    """
    raw = getattr(cc_obj, "int_arg_regs", None)
    if raw is None:
        return None
    try:
        regs = tuple(str(r) for r in raw)
    except Exception:
        return None
    return regs


def _int_ret_reg(cc_obj: Any) -> Optional[str]:
    """Read ``.int_return_reg`` from a BN CallingConvention object."""
    raw = getattr(cc_obj, "int_return_reg", None)
    if isinstance(raw, str) and raw:
        return raw
    return None


def _is_win64(platform_name: Optional[str], arch_name: str) -> bool:
    """True iff this is the win64 ABI (Windows + x86_64)."""
    plat_lower = (platform_name or "").lower()
    return "windows" in plat_lower and arch_name == "x86_64"


def _abi_from_bn_cc(
    cc_obj: Any,
    arch: Any,
    arch_name: str,
    platform_name: Optional[str],
    bv: Any = None,
) -> Optional["CallABI"]:
    """Build a ``CallABI`` from a BN ``CallingConvention`` object.

    Returns ``None`` if ``cc_obj`` is ``None`` or does not expose the
    required attributes (falls through to the next rung).
    """
    if cc_obj is None:
        return None
    arg_regs = _int_arg_regs(cc_obj)
    if arg_regs is None:
        return None
    ret_reg = _int_ret_reg(cc_obj)
    ptr_size = _bn_ptr_size(arch, arch_name)
    shadow = _shadow_space_for(platform_name, arch_name, bv)
    endianness = _bn_endianness(arch)
    sp_reg = _sp_reg_for_arch(arch, arch_name)
    return CallABI(
        arg_regs=arg_regs,
        ret_reg=ret_reg,
        ptr_size=ptr_size,
        shadow_space=shadow,
        endianness=endianness,
        sp_reg=sp_reg,
    )


# ---------------------------------------------------------------------------
# resolve_call_abi — the public entry point
# ---------------------------------------------------------------------------

def endianness_of(state: "State[Any]") -> str:
    """Return ``"little"`` or ``"big"`` for ``state``'s loaded architecture.

    The single source of truth is ``bv.arch.endianness`` (a BN
    ``Endianness`` enum), surfaced here via the same ``_bn_endianness``
    stringify-and-check used by ``resolve_call_abi``.  This is the helper
    the memory models thread through ``load_value`` / ``store_value`` to pick
    the byte<->address mapping: little-endian places the LSB at the
    lowest address; big-endian places the MSB there.

    BN-less safe: a missing ``bv`` / ``arch`` (the unit-test rung-3 path)
    defaults to ``"little"`` — the historical assumption — so existing
    BN-less callers and tests are byte-identical.
    """
    bv = getattr(state, "bv", None)
    arch = getattr(bv, "arch", None)
    return _bn_endianness(arch)


def resolve_call_abi(state: "State[Any]", func: Any = None) -> "CallABI":
    """Resolve the calling convention for an intercepted call.

    Priority chain (highest to lowest):

    1. ``func.calling_convention`` — per-function CC from BN when a callee
       ``Function`` is available.
    2. ``bv.platform.default_calling_convention`` — the platform's default
       C ABI.
    3. Hardcoded ``(platform_substring, arch_name)`` fallback — for BN-less
       unit tests.

    The result is cached on ``state.globals`` so it is computed at most once
    per ``(func_start, arch_name)`` pair per state.

    Parameters
    ----------
    state : State
        The current analysis state (provides ``bv``, ``globals``).
    func : BN Function or None
        The callee function whose CC is checked first (rung 1).

    Returns
    -------
    CallABI
        The resolved calling-convention descriptor.
    """
    # --- Derive arch name and platform name --------------------------------
    bv = getattr(state, "bv", None)
    arch = getattr(bv, "arch", None)
    arch_name: str = ""
    try:
        n = getattr(arch, "name", None)
        if isinstance(n, str):
            arch_name = n
    except Exception:
        pass

    platform = getattr(bv, "platform", None)
    platform_name: Optional[str] = None
    try:
        p = getattr(platform, "name", None)
        if isinstance(p, str):
            platform_name = p
    except Exception:
        pass

    # --- Cache key ---------------------------------------------------------
    # The platform-default (func=None) entry MUST NOT share a key with any
    # per-function entry — otherwise a callee whose ``.start`` is ``None``
    # (thunk / synthetic / import stub) would alias onto the platform-default
    # ABI (or vice versa) and silently get the wrong calling convention
    # So: func=None → a dedicated "default" key; a func with a
    # concrete int ``.start`` → its start; a func WITHOUT a stable id
    # (``.start`` is None) → no caching, compute fresh every time.
    cache_key: Optional[str] = None
    if func is None:
        cache_key = f"_call_abi_default_{arch_name}"
    else:
        func_start: Any = None
        try:
            func_start = getattr(func, "start", None)
        except Exception:
            func_start = None
        if isinstance(func_start, int):
            cache_key = f"_call_abi_{func_start}_{arch_name}"
        # else: per-function CC with no stable identity — never cache it.

    # Check cache first (only when this resolution is cacheable).
    if cache_key is not None:
        try:
            cached = state.globals.get(cache_key)
            if isinstance(cached, CallABI):
                return cached
        except Exception:
            pass  # state has no globals plugin yet — compute without caching

    # --- Rung 1: per-function CC ------------------------------------------
    abi: Optional[CallABI] = None
    if func is not None:
        try:
            func_cc = getattr(func, "calling_convention", None)
            abi = _abi_from_bn_cc(func_cc, arch, arch_name, platform_name, bv)
            if abi is not None:
                _log_debug(
                    f"resolve_call_abi: rung-1 (func CC) → arch={arch_name!r} "
                    f"args={abi.arg_regs} ret={abi.ret_reg}"
                )
        except Exception as exc:
            _log_warn(
                f"resolve_call_abi: rung-1 (func CC) failed ({exc!r}); "
                f"falling through to platform default"
            )
            abi = None

    # --- Rung 2: platform default CC --------------------------------------
    if abi is None:
        try:
            plat_cc = getattr(platform, "default_calling_convention", None)
            abi = _abi_from_bn_cc(plat_cc, arch, arch_name, platform_name, bv)
            if abi is not None:
                _log_debug(
                    f"resolve_call_abi: rung-2 (platform CC) → arch={arch_name!r} "
                    f"args={abi.arg_regs} ret={abi.ret_reg}"
                )
        except Exception as exc:
            _log_warn(
                f"resolve_call_abi: rung-2 (platform CC) failed ({exc!r}); "
                f"falling through to hardcoded fallback"
            )
            abi = None

    # --- Rung 3: hardcoded fallback ---------------------------------------
    if abi is None:
        key = _fallback_key(platform_name, arch_name)
        # Try the specific key first, then the generic non-windows key.
        arg_regs = _FALLBACK_ARG_REGS.get(key)
        if arg_regs is None:
            generic_key = ("", arch_name)
            arg_regs = _FALLBACK_ARG_REGS.get(generic_key, ())
            ret_reg = _FALLBACK_RET_REG.get(generic_key)
        else:
            ret_reg = _FALLBACK_RET_REG.get(key)

        ptr_size = _FALLBACK_PTR_SIZE.get(arch_name, 8)
        shadow = _shadow_space_for(platform_name, arch_name, bv)
        # Rung 3 fakes do not have a real arch.endianness — default little.
        endianness = _bn_endianness(arch)
        sp_reg = _sp_reg_for_arch(arch, arch_name)
        abi = CallABI(
            arg_regs=arg_regs,
            ret_reg=ret_reg,
            ptr_size=ptr_size,
            shadow_space=shadow,
            endianness=endianness,
            sp_reg=sp_reg,
        )
        _log_debug(
            f"resolve_call_abi: rung-3 (fallback) key={key!r} → "
            f"args={abi.arg_regs} ret={abi.ret_reg}"
        )

    # --- Cache the result (only when we have a stable cache key) -----------
    if cache_key is not None:
        try:
            state.globals[cache_key] = abi
        except Exception:
            pass  # state has no globals plugin — not fatal

    return abi


# ---------------------------------------------------------------------------
# Entering a function: stack, return address, arguments, entry registers
# ---------------------------------------------------------------------------

def _arch_of(state: "State[Any]") -> tuple[Any, str]:
    arch = getattr(getattr(state, "bv", None), "arch", None)
    name = getattr(arch, "name", None)
    return arch, name if isinstance(name, str) else ""


def _uses_low_addresses(state: "State[Any]") -> bool:
    arch, name = _arch_of(state)
    return name in _PPC64_ARCH_NAMES or _bn_ptr_size(arch, name) == 4


def stack_top(state: "State[Any]") -> int:
    """First address above the simulated stack."""
    return _LOW_STACK_TOP if _uses_low_addresses(state) else STACK_TOP


def data_region_base(state: "State[Any]") -> int:
    """Where simulated process data such as ``argv`` starts."""
    return _LOW_DATA_REGION_BASE if _uses_low_addresses(state) else DATA_REGION_BASE


def heap_base(state: "State[Any]") -> int:
    """Where the simulated heap starts."""
    return _LOW_HEAP_BASE if _uses_low_addresses(state) else HEAP_BASE


def link_register(state: "State[Any]") -> Optional[str]:
    """The register that receives the return address, or ``None`` if there is none."""
    reg = getattr(_arch_of(state)[0], "link_reg", None)
    return reg if isinstance(reg, str) and reg else None


def pushes_return_address(state: "State[Any]") -> bool:
    """True when a call stores the return address on the stack.

    This is the case where the architecture has no link register.
    """
    arch, name = _arch_of(state)
    if getattr(arch, "link_reg", _UNKNOWN) is _UNKNOWN:
        return name in _PUSHES_RETURN_ADDRESS
    return link_register(state) is None and _sp_reg_for_arch(arch, name) is not None


def return_address(state: "State[Any]", il_function: Any, address: int) -> int:
    """Address of the instruction that runs after the call at ``address``.

    A branch delay slot belongs to the call, so the return address is after it.
    Thumb code marks its return addresses by setting bit 0.
    """
    bv = getattr(state, "bv", None)
    source = getattr(il_function, "source_function", None)
    arch = getattr(source, "arch", None) or getattr(bv, "arch", None)
    get_length = getattr(bv, "get_instruction_length", None)
    if bv is None or get_length is None or arch is None:
        return address
    length = int(get_length(address, arch) or 0)
    info = arch.get_instruction_info(bv.read(address, 16), address)
    result = address + length * (2 if info is not None and info.branch_delay else 1)
    return result | 1 if str(arch.name).startswith("thumb2") else result


def initial_stack_pointer(state: "State[Any]", stack_args: int = 0, shadow: int = 0) -> int:
    """Stack pointer on entry to a function with ``stack_args`` words on the stack."""
    arch, name = _arch_of(state)
    ptr = _bn_ptr_size(arch, name)
    # The area for outgoing arguments ends at the top of the stack, and its
    # start is aligned to 16 bytes, which is enough for every supported ABI.
    pushes = pushes_return_address(state)
    linkage = 0 if pushes and not stack_args else 128
    base = (stack_top(state) - linkage - shadow - stack_args * ptr) & ~15
    return base - ptr if pushes else base


def entry_function(bv: Any) -> Any:
    """Return the function at ``bv.entry_point``, or ``None``.

    The entry point of a Thumb program has bit 0 set, as in the ELF header.
    """
    entry = getattr(bv, "entry_point", None)
    getter = getattr(bv, "get_function_at", None)
    if entry is None or getter is None:
        return None
    function = getter(entry)
    if function is None:
        split = getattr(getattr(bv, "arch", None), "get_associated_arch_by_address", None)
        if split is not None:
            function = getter(int(split(entry)[1]))
    return function


def entry_registers(state: "State[Any]", function: Any) -> dict[str, int]:
    """Registers that must hold the address of ``function`` when it starts.

    Position-independent MIPS code computes ``$gp`` from ``$t9``.  Version 2 of
    the 64-bit PowerPC ELF ABI computes the TOC pointer ``r2`` from ``r12``.
    """
    function = getattr(function, "source_function", None) or function
    start = getattr(function, "start", None)
    if not isinstance(start, int):
        return {}
    name = _arch_of(state)[1]
    if name in _PPC64_ARCH_NAMES:
        bv = getattr(state, "bv", None)
        return {} if _uses_function_descriptors(bv, name) else {"r12": start}
    if name in _MIPS_ARCH_NAMES:
        return {"$t9": start}
    return {}


def prepare_entry_registers(state: "State[Any]", function: Any) -> None:
    """Set the registers from ``entry_registers`` that have no value yet."""
    _, arch_name = _arch_of(state)
    ptr = _FALLBACK_PTR_SIZE.get(arch_name, 8)
    for name, value in entry_registers(state, function).items():
        if name not in state.regs:
            state.set_reg(name, state.domain.const_ptr(value, ptr))


def prepare_entry(state: "State[Any]", function: Any) -> None:
    """Prepare ``state`` to start in ``function``, keeping values already set.

    A state without a stack pointer gets one, together with a return address.
    A state with a stack pointer gets a return address if it has none.
    """
    arch, arch_name = _arch_of(state)
    sp_reg = _sp_reg_for_arch(arch, arch_name)
    if sp_reg is None:
        return
    current = state.regs.get(sp_reg)
    if current is None or state.domain.try_concretize(current) is None:
        prepare_call(state, function)
    else:
        prepare_entry_registers(state, function)
        prepare_return_address(state)


def prepare_return_address(state: "State[Any]") -> None:
    """Give the entry function a return address, unless the state has one."""
    arch, arch_name = _arch_of(state)
    ptr = _bn_ptr_size(arch, arch_name)
    back = state.domain.const_ptr(ENTRY_RETURN_ADDRESS, ptr)
    link = link_register(state)
    if link is not None:
        if link not in state.regs:
            state.set_reg(link, back)
    elif pushes_return_address(state):
        sp_reg = _sp_reg_for_arch(arch, arch_name)
        value = None if sp_reg is None else state.regs.get(sp_reg)
        sp = None if value is None else state.domain.try_concretize(value)
        if sp is not None and state._load_mapped_value(sp, ptr) is None:
            state.store(sp, back, ptr)


def prepare_call(
    state: "State[Any]", function: Any, args: "Sequence[Any]" = ()
) -> None:
    """Put ``state`` on the first instruction of ``function``, called with ``args``.

    Each argument is a domain value for one argument register or one stack
    slot.  Split a wider argument as the calling convention of the target does.
    """
    function = getattr(function, "source_function", None) or function
    abi = resolve_call_abi(state, function)
    ptr = abi.ptr_size
    in_registers = len(abi.arg_regs)
    stack_args = args[in_registers:]
    if abi.sp_reg is not None:
        shadow = abi.shadow_space
        sp = initial_stack_pointer(state, len(stack_args), shadow)
        pushes = pushes_return_address(state)
        state.set_reg(abi.sp_reg, state.domain.const_ptr(sp, ptr), write_size=ptr)
        back = state.domain.const_ptr(ENTRY_RETURN_ADDRESS, ptr)
        link = link_register(state)
        if pushes:
            state.store(sp, back, ptr)
        elif link is not None and link not in state.regs:
            state.set_reg(link, back)
        # The callee sees its stack arguments above the return address.
        base = sp + ptr if pushes else sp
        for index, value in enumerate(stack_args):
            state.store(abi.stack_arg_addr(index, base), value, ptr)
    elif stack_args:
        raise ValueError("cannot pass stack arguments without a known stack pointer")
    for reg, value in zip(abi.arg_regs, args):
        state.set_reg(reg, value)
    prepare_entry_registers(state, function)


__all__ = [
    "CallABI",
    "ENTRY_RETURN_ADDRESS",
    "resolve_call_abi",
    "endianness_of",
    "fallback_abi",
    "prepare_call",
    "prepare_entry",
    "prepare_return_address",
    "return_address",
]
