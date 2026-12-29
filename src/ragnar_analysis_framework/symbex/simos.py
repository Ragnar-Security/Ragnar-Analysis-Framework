"""SimOS — OS/ABI process-image setup + CallingConvention for symbex.

Generalizes the per-arch ``_ARG_REGS``/``_RET_REGS``/``_PTR_SIZE`` dicts in
``core.procedures`` into a ``CallingConvention`` object that queries
``bv.arch`` at runtime, with the existing dicts as a static fallback when
``bv`` is not available (BN-less unit tests or unknown arch).

``SimOS`` wraps a ``CallingConvention`` and provides two entry points:

``state_setup_entry(state, args, env, stdin, symbolic_stdin_len)``
    Lay out a CTF-style process image:

    * Concrete stack pointer set to ``STACK_TOP - 8`` (sentinel guard page).
    * ``argv`` and ``envp`` null-terminated string arrays written into a
      ``DATA_REGION`` just below the stack, with each string null-terminated.
    * ``argc``, ``argv``, ``envp`` placed in the first three argument
      registers so the engine can ``call main(argc, argv, envp)`` cleanly.
    * If ``stdin`` is supplied (bytes), it is fed into ``state.posix``
      fd 0 read buffer so ``SimRead(fd=0)`` drains it.
    * If ``symbolic_stdin_len > 0``, the stdin read buffer is instead filled
      with ``symbolic_stdin_len`` fresh symbolic bytes (one ``BVS`` per byte)
      stored in ``PagedSymbolicMemory`` and also queued in the PosixPlugin so
      SimRead routes them correctly.

``setup_call(state, addr, args)``
    Place positional arguments ``args`` into the calling-convention argument
    registers (for ``call_state``-style use where we jump straight to a
    function under test).  ``addr`` is unused here — it is accepted so callers
    follow the same signature as angr's ``call_state``.

``make_symbolic_arg(state, name, n_bytes)``
    Write ``n_bytes`` fresh symbolic bytes into the fake-heap region, return
    the pointer to it as a concrete ``int`` and store the BVS list on
    ``state.globals["_sym_args"]`` so callers can recover the symbols for
    solving.

Symbolic stdin helpers
----------------------
``seed_symbolic_stdin(state, n_bytes, name_prefix)``
    Fill the ``state.posix`` stdin buffer with ``n_bytes`` fresh symbolic
    bytes and (when using ``PagedSymbolicMemory``) also write them into a
    known region so ``SimRead(fd=0)`` picks them up from there.  Returns the
    list of per-byte z3 BVS symbols.

Per-fd SimRead/Write routing
----------------------------
The ``SimRead``/``SimWrite`` procedures in ``core.sim.procedures.libc`` now
route stdin bytes through ``state.posix.read(fd, n)`` when the fd's read
buffer is non-empty (i.e. it was seeded by ``seed_symbolic_stdin`` or
``state.posix.feed``).  This module documents the contract; the actual routing
happens in ``SimReadPosix``/``SimWritePosix`` below, which shadow the base
versions when the registry is built via ``build_registry()``.

Raw syscalls
------------
Raw ``LLIL_SYSCALL`` / ``MLIL_SYSCALL`` opcodes are ONLY emitted by BN for
stripped/kernel-space binaries that issue the ``syscall`` / ``int 0x80``
instruction directly.  Typical CTF-style targets are
standard user-space, libc-linked binaries: at LLIL/MLIL they appear as
``CALL read`` / ``CALL write`` instructions, NOT as ``LLIL_SYSCALL`` nodes.

The adapters (``llil.py``, ``mlil.py``) currently have no ``visit_*_syscall``
handler.  Adding one would intercept the raw syscall and route to the syscall
number in the calling-convention's syscall register, but:

1. This *does not* affect libc-linked targets such as the ``branchy``
   fixture (they call ``read``/``write`` through PLT → SimProcedure).
2. Adding a syscall table to the IL adapters requires modifying
   ``llil.py``/``mlil.py`` and is a separate adapter change.

The adapters therefore do not dispatch raw syscalls; symbolic stdin/argv
matters much more.  The ``SimRead``/``SimWrite`` SimProcedures intercept the far more
common libc-call path and now route per-fd through the PosixPlugin.

A minimal ``_LINUX_X86_64_SYSCALL_TABLE`` and ``_LINUX_AARCH64_SYSCALL_TABLE``
are provided as data so a future ``visit_llil_syscall`` visitor can reuse them
without redoing the research.

BN-less importability
---------------------
No ``binaryninja`` import at module level.  ``bv.arch`` / ``bv.platform`` are
accessed lazily via ``getattr`` so the module imports cleanly in BN-less unit
tests with a fake ``bv``.

``z3`` is also lazy: ``seed_symbolic_stdin`` and ``make_symbolic_arg`` call
``_try_z3()`` so they degrade to concrete-zero fill when z3 is absent.

"""

from __future__ import annotations

import itertools

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from ragnar_analysis_framework.core.arch import (
    _FALLBACK_SP_REGS,
    DATA_REGION_BASE,
    STACK_TOP,
    data_region_base,
    prepare_call,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    _ARG_REGS,
    _RET_REGS,
    _PTR_SIZE,
    ProcedureRegistry,
    _next_fake_heap,
    default_registry,
)
from ragnar_analysis_framework.core.sim.procedures.libc import add_expanded_libc

if TYPE_CHECKING:  # pragma: no cover
    from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Layout constants — CTF process model
# ---------------------------------------------------------------------------
# ``STACK_TOP`` and ``DATA_REGION_BASE`` come from ``core.arch``.  They hold for
# 64-bit targets; ``stack_top(state)`` and ``data_region_base(state)`` give the
# values for any target.


# ---------------------------------------------------------------------------
# Syscall tables (data only here — the IL adapters do not dispatch raw
# syscalls, see the module docstring).
# ---------------------------------------------------------------------------
#: Linux x86-64 syscall numbers for the most common I/O syscalls.
_LINUX_X86_64_SYSCALL_TABLE: Dict[int, str] = {
    0: "read",
    1: "write",
    2: "open",
    3: "close",
    12: "brk",
    60: "exit",
    231: "exit_group",
}

#: Linux aarch64 syscall numbers.
_LINUX_AARCH64_SYSCALL_TABLE: Dict[int, str] = {
    63: "read",
    64: "write",
    56: "openat",
    57: "close",
    214: "brk",
    93: "exit",
    94: "exit_group",
}

#: Linux i386 syscall numbers (int 0x80 ABI).
#
# Source: Linux arch/x86/entry/syscalls/syscall_32.tbl (and the corresponding
# ``asm/unistd_32.h`` generated header).  These numbers are the classic
# ``int 0x80`` system-call interface — distinct from x86-64 (e.g. ``write``
# is 4 here, 1 on x86-64; ``exit`` is 1 here, 60 on x86-64).
#
# ``fork`` (2) is included because it appears in every ABI reference; it is
# not exercised by typical CTF targets but costs nothing to list.
# ``openat`` was added to the i386 table in kernel 2.6.16 as nr 295
# (``arch/x86/entry/syscalls/syscall_32.tbl``).
_LINUX_I386_SYSCALL_TABLE: Dict[int, str] = {
    1: "exit",
    2: "fork",
    3: "read",
    4: "write",
    5: "open",
    6: "close",
    45: "brk",
    252: "exit_group",
    295: "openat",
}

#: Linux ARM EABI syscall numbers.
#
# Source: Linux ``arch/arm/tools/syscall.tbl`` (EABI base numbers — NOT the
# OABI 0x900000-offset form used by old ``swi`` binaries).  ARM EABI
# syscalls are issued via ``swi 0`` with the number in ``r7``; the argument
# layout (r0-r6) and return register (r0) come from the EABI calling
# convention.  ``openat`` is nr 322 on ARM EABI
# (``arch/arm/tools/syscall.tbl``).
_LINUX_ARM_EABI_SYSCALL_TABLE: Dict[int, str] = {
    1: "exit",
    2: "fork",
    3: "read",
    4: "write",
    5: "open",
    6: "close",
    45: "brk",
    248: "exit_group",
    322: "openat",
}

#: Linux MIPS o32 syscall numbers.
#
# Source: Linux ``arch/mips/kernel/syscalls/syscall_o32.tbl``.  The MIPS o32
# ABI uses a 4000-based offset (``__NR_Linux = 4000``), so ``read`` is 4003,
# ``write`` is 4004, etc.  The syscall number is placed in ``$v0``; arguments
# go in ``$a0–$a3`` (and on the stack for args 5+).  ``openat`` is nr 4288
# on MIPS o32.  ``fork`` is 4002 (``vfork`` is separate, not listed here).
_LINUX_MIPS_O32_SYSCALL_TABLE: Dict[int, str] = {
    4001: "exit",
    4002: "fork",
    4003: "read",
    4004: "write",
    4005: "open",
    4006: "close",
    4045: "brk",
    4246: "exit_group",
    4288: "openat",
}

#: Linux MIPS n64 syscall numbers.
#
# Source: Linux ``arch/mips/kernel/syscalls/syscall_n64.tbl``.  The MIPS n64
# ABI uses ``__NR_Linux = 5000`` as the base offset — completely distinct from
# the o32 4000-based range.  The divergence is intentional: ``read`` is 5000
# on n64 but 4003 on o32; ``write`` is 5001 on n64 but 4004 on o32.
# The syscall number is placed in ``$v0``; arguments go in ``$a0–$a3`` (and
# ``$a4–$a7`` for the 5th–8th arg in n64, which has 64-bit integer arg regs).
# ``fork`` is 5056 on n64.  ``exit_group`` is 5205.  ``openat`` is 5247.
_LINUX_MIPS_N64_SYSCALL_TABLE: Dict[int, str] = {
    5000: "read",
    5001: "write",
    5002: "open",
    5003: "close",
    5012: "brk",
    5056: "fork",
    5058: "exit",
    5205: "exit_group",
    5247: "openat",
}

#: Linux RISC-V syscall numbers (asm-generic ABI).
#
# RISC-V uses the Linux ``include/uapi/asm-generic/unistd.h`` ("asm-generic")
# syscall numbering, which is the SAME table shared with AArch64.  There is no
# ``open`` (nr 2) in the generic ABI — only ``openat`` (nr 56).
#
# Source: Linux ``include/uapi/asm-generic/unistd.h``.
# Both rv32gc and rv64gc share this table; the syscall mechanism and numbers
# are identical for 32-bit and 64-bit RISC-V Linux targets.
#
# Note: ``_LINUX_RISCV_SYSCALL_TABLE`` is a distinct dict (not an alias to
# ``_LINUX_AARCH64_SYSCALL_TABLE``) so that future per-arch entries can diverge
# without touching the aarch64 copy.  The current values are byte-for-byte
# identical to the aarch64 table because both use the asm-generic base.
_LINUX_RISCV_SYSCALL_TABLE: Dict[int, str] = {
    56: "openat",
    57: "close",
    63: "read",
    64: "write",
    93: "exit",
    94: "exit_group",
    214: "brk",
}

#: Linux PowerPC syscall numbers.
#
# Source: Linux ``arch/powerpc/kernel/syscalls/syscall.tbl``.
# PowerPC uses a distinct, historically-stable table (no asm-generic base).
# Both 32-bit (ppc / ppc_le) and 64-bit (ppc64 / ppc64_le) share the same
# syscall numbers (the 64-bit syscall table is an extension of the 32-bit one).
# The syscall number is placed in ``r0``; arguments go in ``r3–r9``; the
# return value is in ``r3``.
_LINUX_PPC_SYSCALL_TABLE: Dict[int, str] = {
    1: "exit",
    2: "fork",
    3: "read",
    4: "write",
    5: "open",
    6: "close",
    45: "brk",
    234: "exit_group",
    286: "openat",
}


# ---------------------------------------------------------------------------
# CallingConvention — arch-driven, with static-dict fallback
# ---------------------------------------------------------------------------
class CallingConvention:
    """Calling-convention descriptor for a single architecture.

    Attributes
    ----------
    arch_name : str or None
        The BN ``arch.name`` string, e.g. ``"x86_64"`` or ``"aarch64"``.
        ``None`` means "unknown / no BN arch available".
    arg_regs : tuple[str, ...]
        Register names for positional arguments in order.
    ret_reg : str or None
        Register name for the return value.
    ptr_size : int
        Pointer width in bytes (4 or 8).
    stack_reg : str or None
        Stack-pointer register name.
    """

    def __init__(self, arch_name: Optional[str]) -> None:
        self.arch_name: Optional[str] = arch_name

        # Source from the static fallback tables first; the BN-driven path
        # is available via ``from_bv`` and may add additional regs if BN
        # exposes them.  For now the tables capture the arches we exercise.
        self.arg_regs: Tuple[str, ...] = _ARG_REGS.get(arch_name or "", ())
        ret = _RET_REGS.get(arch_name or "")
        self.ret_reg: Optional[str] = ret
        self.ptr_size: int = _PTR_SIZE.get(arch_name or "", 8)

        # Stack pointer — standard names per arch.
        self.stack_reg: Optional[str] = _FALLBACK_SP_REGS.get(arch_name or "")

        # Syscall number register.
        #
        # i386 Linux (int 0x80 ABI): syscall number goes in eax.
        # MIPS o32 / n64: syscall number goes in $v0.
        # RISC-V Linux: syscall number goes in a7 (RISC-V psABI §3 / Linux ABI).
        # PowerPC Linux: syscall number goes in r0 (arch/powerpc/kernel/syscalls).
        # References:
        #   i386:    arch/x86/entry/syscalls/syscall_32.tbl / man 2 syscall
        #   MIPS:    arch/mips/kernel/syscalls/{syscall_o32,syscall_n64}.tbl
        #   RISC-V:  include/uapi/asm-generic/unistd.h + man 2 syscall (riscv)
        #   PowerPC: arch/powerpc/kernel/syscalls/syscall.tbl + man 2 syscall (ppc)
        _SYSCALL_NR_REGS: Dict[str, str] = {
            "x86_64": "rax",
            "aarch64": "x8",
            "arm64": "x8",
            "armv7": "r7",
            "thumb2": "r7",
            # 32-bit x86 — int 0x80 ABI places nr in eax.
            "x86": "eax",
            "i386": "eax",
            # MIPS o32 / n64 — nr in $v0.
            "mips32": "$v0",
            "mipsel32": "$v0",
            "mips": "$v0",
            "mipsel": "$v0",
            # MIPS 64-bit (n64) — nr also in $v0.
            "mips64": "$v0",
            "mipsel64": "$v0",
            "cavium-mips64": "$v0",
            "mips3": "$v0",
            "mipsel3": "$v0",
            # RISC-V — nr in a7 (Linux RISC-V syscall ABI).
            "rv32gc": "a7",
            "rv64gc": "a7",
            # PowerPC — nr in r0 (Linux PowerPC syscall ABI).
            "ppc": "r0",
            "ppc_le": "r0",
            "ppc64": "r0",
            "ppc64_le": "r0",
            # Embedded PowerPC variants — Linux PPC syscall ABI also puts nr in r0.
            "ppc_spe": "r0",
            "ppcvle": "r0",
            "ppc_ps": "r0",
            "ppc_qpx": "r0",
            # NOTE: r5900l (PS2) uses its own (non-Linux-o32) syscall mechanism —
            # no syscall-nr register is registered here. x86_16 (DOS int 0x21)
            # is likewise not modeled.
        }
        self.syscall_nr_reg: Optional[str] = _SYSCALL_NR_REGS.get(arch_name or "")

        # Syscall argument registers in order (Linux ABI).
        # x86-64 Linux: rdi, rsi, rdx, r10, r8, r9 (note: r10, NOT rcx).
        # aarch64 Linux: x0-x5 (same as function-call ABI).
        # i386 Linux (int 0x80 ABI): ebx, ecx, edx, esi, edi, ebp.
        # MIPS o32: $a0-$a3 (args 5+ on the stack).
        # MIPS n64: $a0-$a7 (64-bit registers).
        # RISC-V Linux: a0-a6 (nr in a7; args in a0-a6; ret in a0).
        # PowerPC Linux: r3-r9 (nr in r0; args in r3-r9; ret in r3).
        _SYSCALL_ARG_REGS: Dict[str, Tuple[str, ...]] = {
            "x86_64": ("rdi", "rsi", "rdx", "r10", "r8", "r9"),
            "aarch64": ("x0", "x1", "x2", "x3", "x4", "x5"),
            "arm64": ("x0", "x1", "x2", "x3", "x4", "x5"),
            "armv7": ("r0", "r1", "r2", "r3"),
            "thumb2": ("r0", "r1", "r2", "r3"),
            # i386 int 0x80: ebx=arg0, ecx=arg1, edx=arg2, esi=arg3, edi=arg4, ebp=arg5.
            "x86": ("ebx", "ecx", "edx", "esi", "edi", "ebp"),
            "i386": ("ebx", "ecx", "edx", "esi", "edi", "ebp"),
            # MIPS o32: $a0-$a3 (args 5+ on stack).
            "mips32": ("$a0", "$a1", "$a2", "$a3"),
            "mipsel32": ("$a0", "$a1", "$a2", "$a3"),
            "mips": ("$a0", "$a1", "$a2", "$a3"),
            "mipsel": ("$a0", "$a1", "$a2", "$a3"),
            # MIPS n64: eight 64-bit arg regs.  BN names the last four $t0-$t3.
            "mips64": ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
            "mipsel64": ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
            "cavium-mips64": ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3"),
            # MIPS-III: BN's DEFAULT CC for mips3/mipsel3 is o32 (verified), so
            # the o32 syscall ABI applies — $a0-$a3 (args 5+ on the stack), NOT
            # the n64 eight-register form.
            "mips3": ("$a0", "$a1", "$a2", "$a3"),
            "mipsel3": ("$a0", "$a1", "$a2", "$a3"),
            # RISC-V: a0-a6 (nr in a7; 7 syscall args in a0-a6; ret in a0).
            # Source: man 2 syscall (riscv); RISC-V psABI + Linux ABI contract.
            "rv32gc": ("a0", "a1", "a2", "a3", "a4", "a5", "a6"),
            "rv64gc": ("a0", "a1", "a2", "a3", "a4", "a5", "a6"),
            # PowerPC: r3-r9 (nr in r0; 7 syscall args in r3-r9; ret in r3).
            # Source: arch/powerpc/kernel/syscalls/syscall.tbl + man 2 syscall (ppc).
            "ppc": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppc_le": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppc64": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppc64_le": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            # Embedded PowerPC variants — same Linux PPC syscall arg ABI (r3-r9).
            "ppc_spe": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppcvle": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppc_ps": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
            "ppc_qpx": ("r3", "r4", "r5", "r6", "r7", "r8", "r9"),
        }
        self.syscall_arg_regs: Tuple[str, ...] = _SYSCALL_ARG_REGS.get(arch_name or "", ())

        # Syscall return-value register (same as function-call ret reg for these arches).
        _SYSCALL_RET_REGS: Dict[str, str] = {
            "x86_64": "rax",
            "aarch64": "x0",
            "arm64": "x0",
            "armv7": "r0",
            "thumb2": "r0",
            # i386: return value in eax.
            "x86": "eax",
            "i386": "eax",
            # MIPS o32 / n64: return value in $v0.
            "mips32": "$v0",
            "mipsel32": "$v0",
            "mips": "$v0",
            "mipsel": "$v0",
            "mips64": "$v0",
            "mipsel64": "$v0",
            "cavium-mips64": "$v0",
            "mips3": "$v0",
            "mipsel3": "$v0",
            # RISC-V: return value in a0 (RISC-V psABI §3).
            "rv32gc": "a0",
            "rv64gc": "a0",
            # PowerPC: return value in r3 (PPC ELF ABI / ELFv2 ABI).
            "ppc": "r3",
            "ppc_le": "r3",
            "ppc64": "r3",
            "ppc64_le": "r3",
            # Embedded PowerPC variants — same r3 syscall return register.
            "ppc_spe": "r3",
            "ppcvle": "r3",
            "ppc_ps": "r3",
            "ppc_qpx": "r3",
        }
        self.syscall_ret_reg: Optional[str] = _SYSCALL_RET_REGS.get(arch_name or "")

    @classmethod
    def from_bv(cls, bv: Any) -> "CallingConvention":
        """Construct from a BN ``BinaryView`` (or a fake for unit tests).

        Derives syscall registers from ``bv.platform.system_call_convention``
        (where available) so new targets are supported without hardcoding.
        Falls back to the static tables when ``bv`` or its platform / arch is
        absent, keeping unit tests BN-less.
        """
        arch = getattr(bv, "arch", None)
        arch_name: Optional[str] = None
        if arch is not None:
            arch_name = getattr(arch, "name", None)
            if not isinstance(arch_name, str):
                arch_name = None
        inst = cls(arch_name)

        # Override syscall regs from BN platform.system_call_convention when
        # available — this sources the correct registers at runtime rather than
        # from the hardcoded dicts.  The int_arg_regs[0] is the syscall-number
        # register and [1:] are the argument registers (Linux / POSIX ABI).
        platform = getattr(bv, "platform", None)
        if platform is not None:
            try:
                sc_cc = getattr(platform, "system_call_convention", None)
                if sc_cc is not None:
                    sc_regs_raw = getattr(sc_cc, "int_arg_regs", None)
                    if sc_regs_raw is not None:
                        sc_regs = [str(r) for r in sc_regs_raw]
                        if sc_regs:
                            # [0] = syscall-number register
                            inst.syscall_nr_reg = sc_regs[0]
                            # [1:] = syscall argument registers
                            inst.syscall_arg_regs = tuple(sc_regs[1:])
                        # Syscall return reg = int_return_reg when available.
                        sc_ret_raw = getattr(sc_cc, "int_return_reg", None)
                        if isinstance(sc_ret_raw, str) and sc_ret_raw:
                            inst.syscall_ret_reg = sc_ret_raw
            except Exception:
                pass  # leave the static-dict values intact

        return inst

    def get_arg(self, state: "State[Any]", idx: int) -> Any:
        """Read the ``idx``-th positional argument from ``state``.

        An argument that is not passed in a register is read from the stack, as
        it is at a call site.  Returns ``domain.undef(ptr_size)`` when the stack
        pointer is not concrete.
        """
        if idx < len(self.arg_regs):
            return state.get_reg(self.arg_regs[idx])
        address = self._stack_slot(state, idx)
        if address is None:
            return state.domain.undef(self.ptr_size)
        return state.load(address, self.ptr_size)

    def _stack_slot(self, state: "State[Any]", idx: int) -> Optional[int]:
        """Address of a stack-passed argument at a call site, if it is known."""
        if not self.stack_reg or self.stack_reg not in state.regs:
            return None
        sp = state.domain.try_concretize(state.regs[self.stack_reg])
        if sp is None:
            return None
        return resolve_call_abi(state).stack_arg_addr(idx - len(self.arg_regs), sp)

    def set_arg(self, state: "State[Any]", idx: int, value: Any) -> None:
        """Write ``value`` where the ``idx``-th argument is passed at a call site.

        A stack-passed argument needs a concrete stack pointer; without one it
        is dropped with a warning.  Use ``core.arch.prepare_call`` to set up a
        state that starts inside a function.
        """
        if idx < len(self.arg_regs):
            state.set_reg(self.arg_regs[idx], value)
            return
        address = self._stack_slot(state, idx)
        if address is None:
            _log_warn(
                f"CallingConvention.set_arg: index {idx} is passed on the stack "
                f"for arch {self.arch_name!r}, but the stack pointer is unknown; "
                f"argument dropped"
            )
        else:
            state.store(address, value, self.ptr_size)

    def write_return(self, state: "State[Any]", value: Any) -> None:
        """Write ``value`` into the return register.

        No-op with a debug log if ``ret_reg`` is unknown.
        """
        if self.ret_reg:
            state.set_reg(self.ret_reg, value)
        else:
            _log_debug(
                f"CallingConvention.write_return: unknown ret reg for "
                f"arch {self.arch_name!r}; skipping"
            )

    def set_stack_pointer(self, state: "State[Any]", addr: int) -> None:
        """Set the stack pointer register to ``addr``."""
        if self.stack_reg:
            state.set_reg(self.stack_reg, state.domain.const_ptr(addr, self.ptr_size))
        else:
            _log_debug(
                f"CallingConvention.set_stack_pointer: unknown sp reg for "
                f"arch {self.arch_name!r}; skipping"
            )


# ---------------------------------------------------------------------------
# z3 lazy import helper
# ---------------------------------------------------------------------------
def _try_z3() -> Optional[Any]:
    """Return the ``z3`` module or ``None`` if not installed."""
    try:
        import z3
        return z3
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# SimOS — state-setup entry point
# ---------------------------------------------------------------------------
class SimOS:
    """CTF-style OS/ABI process-image setup.

    Constructed once per session; reused across ``state_setup_entry``
    calls.  Holds a ``CallingConvention`` and a reference to the ``bv``
    used to construct it.

    Parameters
    ----------
    bv : BinaryView or fake
        The BN binary view (or a minimal fake ``SimpleNamespace`` for
        BN-less unit tests).
    """

    def __init__(self, bv: Any) -> None:
        self.bv = bv
        self.cc: CallingConvention = CallingConvention.from_bv(bv)

    # ------------------------------------------------------------------
    # Main entry-state setup
    # ------------------------------------------------------------------
    def state_setup_entry(
        self,
        state: "State[Any]",
        args: Optional[Sequence[Any]] = None,
        env: Optional[Sequence[str]] = None,
        stdin: Optional[bytes] = None,
        symbolic_stdin_len: int = 0,
        stdin_name: str = "stdin",
    ) -> None:
        """Set up a CTF-style initial process image on ``state``.

        Writes argc/argv/envp into the first three argument registers so
        ``main(argc, argv, envp)`` starts correctly.  Lays out the
        actual string bytes in ``DATA_REGION_BASE``.

        Parameters
        ----------
        state : State
            The state to mutate.
        args : sequence of str or bytes or int, optional
            ``argv`` entries.  Strings / bytes are written into memory
            as null-terminated C strings; ints are treated as already-
            placed pointers (e.g. from ``make_symbolic_arg``).
        env : sequence of str, optional
            ``envp`` entries (``"KEY=VALUE"`` strings).
        stdin : bytes, optional
            Concrete bytes to pre-seed into ``state.posix`` fd 0.
        symbolic_stdin_len : int
            If > 0, seed ``state.posix`` fd 0 with this many fresh
            symbolic bytes instead (overrides ``stdin``).
        stdin_name : str
            BVS name prefix for symbolic stdin bytes.
        """
        if args is None:
            args = []
        if env is None:
            env = []

        # 1. Lay out argv strings in the data region.
        ptr = data_region_base(state)
        argv_ptrs: List[int] = []
        for arg in args:
            if isinstance(arg, int):
                # Pre-placed symbolic buffer — just record the pointer.
                argv_ptrs.append(arg)
            else:
                # Concrete string/bytes — write null-terminated into memory.
                if isinstance(arg, str):
                    data = arg.encode("utf-8") + b"\x00"
                elif isinstance(arg, (bytes, bytearray)):
                    data = bytes(arg) + b"\x00"
                else:
                    data = str(arg).encode("utf-8") + b"\x00"
                for i, b in enumerate(data):
                    state.memory[ptr + i] = b
                argv_ptrs.append(ptr)
                ptr += len(data)
                # Align to ptr_size.
                ptr = (ptr + self.cc.ptr_size - 1) & ~(self.cc.ptr_size - 1)

        # 2. Lay out envp strings.
        envp_ptrs: List[int] = []
        for entry in env:
            if isinstance(entry, str):
                data = entry.encode("utf-8") + b"\x00"
            elif isinstance(entry, (bytes, bytearray)):
                data = bytes(entry) + b"\x00"
            else:
                data = str(entry).encode("utf-8") + b"\x00"
            for i, b in enumerate(data):
                state.memory[ptr + i] = b
            envp_ptrs.append(ptr)
            ptr += len(data)
            ptr = (ptr + self.cc.ptr_size - 1) & ~(self.cc.ptr_size - 1)

        # 3. Write the argv[] and envp[] pointer arrays into memory.
        #    argv_array_ptr → [ &argv[0], &argv[1], ..., NULL ]
        argv_array_ptr = ptr
        ps = self.cc.ptr_size
        for i, ap in enumerate(argv_ptrs):
            _write_ptr(state, ptr + i * ps, ap, ps)
        _write_ptr(state, ptr + len(argv_ptrs) * ps, 0, ps)  # NULL terminator
        ptr += (len(argv_ptrs) + 1) * ps

        envp_array_ptr = ptr
        for i, ep in enumerate(envp_ptrs):
            _write_ptr(state, ptr + i * ps, ep, ps)
        _write_ptr(state, ptr + len(envp_ptrs) * ps, 0, ps)
        ptr += (len(envp_ptrs) + 1) * ps

        # 4. Set up the stack and pass argc/argv/envp (for main(argc, argv, envp)).
        argc_val = state.domain.const(len(argv_ptrs), ps)
        argv_ptr_val = state.domain.const_ptr(argv_array_ptr, ps)
        envp_ptr_val = state.domain.const_ptr(envp_array_ptr, ps)
        self._start_call(state, None, [argc_val, argv_ptr_val, envp_ptr_val])

        _log_debug(
            f"SimOS.state_setup_entry: argc={len(argv_ptrs)} "
            f"argv@{argv_array_ptr:#x} envp@{envp_array_ptr:#x}"
        )

        # 5. Seed stdin.
        if symbolic_stdin_len > 0:
            syms = seed_symbolic_stdin(
                state, symbolic_stdin_len, name_prefix=stdin_name
            )
            _log_debug(
                f"SimOS.state_setup_entry: seeded {symbolic_stdin_len} symbolic "
                f"stdin bytes ({len(syms)} BVS symbols)"
            )
        elif stdin is not None:
            state.posix.feed(0, stdin)
            _log_debug(
                f"SimOS.state_setup_entry: seeded {len(stdin)} concrete "
                f"stdin bytes"
            )

    # ------------------------------------------------------------------
    # Call-state argument placement
    # ------------------------------------------------------------------
    def _start_call(self, state: "State[Any]", function: Any, args: Sequence[Any]) -> None:
        """Give ``state`` a fresh stack and pass ``args`` to ``function``."""
        if self.cc.stack_reg:
            state.regs.pop(self.cc.stack_reg, None)
        prepare_call(state, function, args)

    def setup_call(
        self,
        state: "State[Any]",
        addr: int,
        args: Sequence[Any],
    ) -> None:
        """Pass positional ``args`` in registers and on the stack.

        Also sets a concrete sentinel stack pointer so stack-using functions
        explored via ``call_state`` do not silently read ``undef`` from every
        stack slot.  ``state_setup_entry`` uses the same layout.

        Parameters
        ----------
        state : State
        addr : int
            Target function address.  Its calling convention decides where the
            arguments go; callers set ``curr_function`` themselves.
        args : sequence
            Values to pass.  Must be domain values
            (e.g. ``domain.const(42, 4)`` for a concrete int, or a z3 BVS
            wrapped as ``SymbolicValue`` for symbolic).
        """
        getter = getattr(self.bv, "get_function_at", None)
        self._start_call(state, None if getter is None else getter(addr), args)
        _log_debug(
            f"SimOS.setup_call: {len(args)} args placed for call to {addr:#x}"
        )

    # ------------------------------------------------------------------
    # Symbolic-arg factory helper
    # ------------------------------------------------------------------
    def make_symbolic_arg(
        self,
        state: "State[Any]",
        name: str,
        n_bytes: int,
    ) -> int:
        """Allocate ``n_bytes`` symbolic bytes in the fake-heap region.

        Each byte is a fresh 1-byte BVS.  The symbols are recorded under
        ``state.globals["_sym_args"][name]`` so callers can retrieve them
        for solving.  Returns the pointer (concrete int) to the buffer.

        Parameters
        ----------
        state : State
        name : str
            Name prefix for the BVS symbols (e.g. ``"password"``).
        n_bytes : int
            Length of the symbolic buffer.

        Returns
        -------
        int
            Concrete address of the buffer in the fake-heap region, or 0
            if z3 is unavailable (falls back to a zero-filled buffer in
            that case).
        """
        ptr = _next_fake_heap(state, n_bytes + 1)  # +1 for NUL sentinel
        z3 = _try_z3()
        syms: List[Any] = []
        concat_expr: Any = None  # single z3 Concat expression (MSB = byte 0)

        if z3 is not None:
            # Try to write symbolic bytes via the value-path.
            try:
                from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
                from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
                if isinstance(state.mem, PagedSymbolicMemory):
                    for i in range(n_bytes):
                        bvs = z3.BitVec(f"{name}_{i}", 8)
                        syms.append(bvs)
                        sym_byte = SymbolicValue(expr=bvs, size=1)
                        state.store(ptr + i, sym_byte, 1)
                    # NUL sentinel.
                    state.memory[ptr + n_bytes] = 0
                    # Build a single solver-ready Concat expression:
                    # byte 0 = MSB so that cast_to=bytes returns the natural
                    # big-endian byte order (same as angr's convention).
                    if syms:
                        if len(syms) == 1:
                            concat_expr = syms[0]
                        else:
                            concat_expr = z3.Concat(*syms)
                else:
                    # FlatByteMemory — write concrete zeros.
                    _log_warn(
                        f"SimOS.make_symbolic_arg: '{name}' — state.mem is not "
                        f"PagedSymbolicMemory; falling back to concrete-zero fill.  "
                        f"The argument will NOT be symbolic."
                    )
                    for i in range(n_bytes + 1):
                        state.memory[ptr + i] = 0
            except ImportError:
                _log_warn(
                    f"SimOS.make_symbolic_arg: '{name}' — PagedSymbolicMemory "
                    f"import failed; falling back to concrete-zero fill."
                )
                for i in range(n_bytes + 1):
                    state.memory[ptr + i] = 0
        else:
            # No z3 — concrete zeros with a clear warning.
            _log_warn(
                f"SimOS.make_symbolic_arg: '{name}' — z3 not installed; "
                f"falling back to concrete-zero fill.  "
                f"The argument will NOT be symbolic."
            )
            for i in range(n_bytes + 1):
                state.memory[ptr + i] = 0

        # Record on state.globals for caller retrieval.
        # - state.globals[name]              → single z3 Concat expr (for solver.eval)
        # - state.globals["_sym_args"][name] → per-byte BVS list (for internal use)
        try:
            sym_args = state.globals.get("_sym_args", {})
            sym_args[name] = syms
            state.globals["_sym_args"] = sym_args
            # Store the solver-ready Concat under the plain name key so the
            # headline API example works: state.globals["password"].
            if concat_expr is not None:
                state.globals[name] = concat_expr
        except AttributeError:
            pass  # globals plugin not attached — shouldn't happen in symbex

        _log_debug(
            f"SimOS.make_symbolic_arg: '{name}' @ {ptr:#x} ({n_bytes} bytes, "
            f"{'symbolic' if syms else 'concrete-zero'})"
        )
        return ptr


# ---------------------------------------------------------------------------
# Module-level symbolic-stdin helper
# ---------------------------------------------------------------------------
def seed_symbolic_stdin(
    state: "State[Any]",
    n_bytes: int,
    name_prefix: str = "stdin",
) -> List[Any]:
    """Seed ``state.posix`` fd 0 with ``n_bytes`` fresh symbolic bytes.

    If ``state.mem`` is a ``PagedSymbolicMemory``, each byte is written
    via ``state.store`` so it lands as a genuinely-symbolic cell (branchable
    by the symbex engine).  The bytes are also queued into
    ``state.posix.feed(0, ...)`` as a concrete-zero fallback bytearray so
    the ``posix.read(fd, n)`` path returns something even on a FlatByteMemory
    backend.

    The PosixPlugin's stdin read-buffer is also populated with the symbolic
    bytes as a ``bytearray`` of zeros (concrete placeholder) so that
    ``SimReadPosix.run`` can detect a non-empty buffer and route I/O through
    posix; the actual symbolic content is accessed via ``state.mem`` on the
    symbolic backend.

    Returns
    -------
    list
        The list of z3 BVS symbols (one 8-bit BVS per byte), or an empty
        list if z3 is unavailable.
    """
    z3 = _try_z3()
    syms: List[Any] = []

    if z3 is not None:
        try:
            from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
            from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
            if isinstance(state.mem, PagedSymbolicMemory):
                # Allocate a region for stdin in the data area.
                stdin_ptr = _next_fake_heap(state, n_bytes)
                for i in range(n_bytes):
                    bvs = z3.BitVec(f"{name_prefix}_{i}", 8)
                    syms.append(bvs)
                    sym_byte = SymbolicValue(expr=bvs, size=1)
                    state.store(stdin_ptr + i, sym_byte, 1)
                # Store the stdin pointer so SimReadPosix can find it.
                try:
                    g = state.globals.get("_stdin_ptr", None)
                    if g is None:
                        state.globals["_stdin_ptr"] = stdin_ptr
                        state.globals["_stdin_len"] = n_bytes
                        state.globals["_stdin_pos"] = 0
                except AttributeError:
                    pass
            else:
                _log_warn(
                    f"seed_symbolic_stdin: state.mem is not PagedSymbolicMemory; "
                    f"falling back to concrete-zero stdin fill for '{name_prefix}'.  "
                    f"The stdin bytes will NOT be symbolic."
                )
        except ImportError:
            _log_warn(
                f"seed_symbolic_stdin: PagedSymbolicMemory import failed; "
                f"falling back to concrete-zero fill for '{name_prefix}'."
            )
    else:
        _log_warn(
            f"seed_symbolic_stdin: z3 not installed; falling back to concrete-zero "
            f"stdin fill for '{name_prefix}'.  The stdin bytes will NOT be symbolic."
        )

    # Always seed the PosixPlugin concrete read buffer (even if zero) so
    # SimRead.run() knows there is something to drain.
    state.posix.feed(0, b"\x00" * n_bytes)

    # Also record symbols in state.globals for caller retrieval.
    try:
        state.globals["_stdin_syms"] = syms
    except AttributeError:
        pass

    _log_debug(
        f"seed_symbolic_stdin: {n_bytes} bytes "
        f"({'symbolic BVS' if syms else 'concrete-zero'})"
    )
    return syms


# ---------------------------------------------------------------------------
# Per-fd SimRead/Write routing via PosixPlugin (the base SimRead ignores fd)
# ---------------------------------------------------------------------------
from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure  # noqa: E402
from ragnar_analysis_framework.core.procedures import _ptr_size  # noqa: E402


def _concrete_int(v: Any, state: Any = None) -> Optional[int]:
    """Return ``v`` as a concrete int, resolving a ``SymbolicValue(BitVecVal)``.

    A plain Python ``int`` returns directly.  On a real-binary symbolic run the
    buf/count/fd arguments arrive as a ``SymbolicValue`` wrapping a concrete
    ``BitVecVal`` (NOT a bare ``int``), so when ``state`` is supplied we fall
    back to ``state.domain.try_concretize`` — without this, a concrete pointer
    is misread as symbolic and ``read``/``write`` degrade to a no-op even
    though the address folds to a constant.  Genuinely-symbolic values still
    return ``None``.
    """
    if isinstance(v, int):
        return v
    if state is not None:
        try_conc = getattr(getattr(state, "domain", None), "try_concretize", None)
        if try_conc is not None:
            try:
                c = try_conc(v)
            except Exception:  # pragma: no cover - defensive
                return None
            if c is not None:
                try:
                    return int(c)
                except Exception:  # pragma: no cover - defensive
                    return None
    return None


# Monotonic, process-unique counter for naming read() symbolic bytes.  MUST be
# module-level (not class-level): distinct read() calls across instances, forks,
# and test runs must never reuse a BVS name, because z3 treats same-named
# BitVecs as the SAME variable — a collision would silently alias unrelated
# symbolic input bytes and produce unsound constraints.
_READ_CALL_COUNTER = itertools.count()


class SimReadPosix(SimProcedure):
    """``read(fd, buf, count)`` — per-fd routing via PosixPlugin.

    Replaces the base ``SimRead`` for runs that have ``state.posix``
    available (i.e. any state that uses the PluginHub — all symbex states).

    Routing logic
    -------------
    * **fd == 0 (stdin) with a seeded PosixPlugin read buffer:**
      Drains ``min(count, len(buf))`` bytes from ``state.posix.read(0, n)``.
      If the backend is ``PagedSymbolicMemory`` AND ``state.globals``
      contains ``_stdin_ptr``, the bytes are loaded from the symbolic region
      (so they carry their z3 link) rather than from the posix bytearray.

    * **Other fds or empty posix buffer:**
      Falls back to the base behaviour (zero-fill on FlatByteMemory, BVS-fill
      on PagedSymbolicMemory), keeping the fallback deterministic.

    Symbolic policy: if buf or count is non-concrete, returns 0 (no data
    read), same as the base ``SimRead``.
    """

    name = "read"
    arity = 3

    def run(self, fd: Any, buf: Any, count: Any) -> Any:
        buf_i = _concrete_int(buf, self.state)
        count_i = _concrete_int(count, self.state)
        fd_i = _concrete_int(fd, self.state)
        if buf_i is None or count_i is None or count_i < 0:
            _log_debug("SimReadPosix: non-concrete buf/count; returning 0")
            return self.ret(self.state.domain.const(0, _ptr_size(self.state)))

        call_id = next(_READ_CALL_COUNTER)

        # Try to route via PosixPlugin when fd is concrete and the buffer
        # has been seeded.
        posix = getattr(self.state, "posix", None)
        if posix is not None and fd_i is not None:
            posix_bytes = posix.read(fd_i, count_i)
            if posix_bytes:
                # We consumed bytes from posix; now fill the memory buffer.
                # If the memory is symbolic AND we have a _stdin_ptr, load
                # from the symbolic region instead (the posix bytes are
                # concrete placeholders; the symbolic content is in mem).
                actual_count = min(count_i, len(posix_bytes))
                self._fill_from_posix_or_mem(
                    buf_i, actual_count, fd_i, posix_bytes
                )
                _log_debug(
                    f"SimReadPosix: fd={fd_i} buf={buf_i:#x} count={actual_count} "
                    f"(posix-routed)"
                )
                return self.ret(
                    self.state.domain.const(actual_count, _ptr_size(self.state))
                )

        # Fall back to the base behaviour (generate fresh BVS or zero-fill).
        return self._fallback_fill(buf_i, count_i, fd_i, call_id)

    def _fill_from_posix_or_mem(
        self,
        buf_i: int,
        count: int,
        fd_i: int,
        posix_bytes: bytes,
    ) -> None:
        """Fill buf from the symbolic stdin region if available, else concrete."""
        z3 = _try_z3()
        use_sym = False
        stdin_ptr = None
        stdin_len = None
        stdin_pos = None

        if z3 is not None:
            try:
                from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
                if isinstance(self.state.mem, PagedSymbolicMemory):
                    try:
                        stdin_ptr = self.state.globals.get("_stdin_ptr")
                        stdin_len = self.state.globals.get("_stdin_len")
                        stdin_pos = self.state.globals.get("_stdin_pos", 0)
                        if stdin_ptr is not None and stdin_len is not None:
                            use_sym = True
                    except AttributeError:
                        pass
            except ImportError:
                pass

        if use_sym and stdin_ptr is not None and stdin_len is not None:
            # Copy cells directly from the symbolic stdin region to buf.
            # Using PagedSymbolicMemory.copy_cell avoids the double-Extract
            # anti-pattern that a load_value → store round-trip would produce:
            #   load_value returns Extract(7,0, bvs)      (already 8-bit slice)
            #   store(buf+i, loaded, 1) Extracts AGAIN → Extract(7,0, Extract(7,0, bvs))
            # copy_cell moves the already-sliced cell verbatim (no new z3 nodes).
            from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
            pos = stdin_pos if stdin_pos is not None else 0
            for i in range(count):
                if pos + i < stdin_len:
                    cell_addr = stdin_ptr + pos + i
                    if isinstance(self.state.mem, PagedSymbolicMemory):
                        # Fast path: verbatim cell copy, no re-extract.
                        self.state.mem.copy_cell(buf_i + i, cell_addr)
                    else:
                        # Fallback for non-paged backends (shouldn't occur here,
                        # but defensive — load_value → store round-trip).
                        loaded = self.state.mem.load_value(cell_addr, 1, self.state.domain)
                        if loaded is not None:
                            self.state.store(buf_i + i, loaded, 1)
                        else:
                            self.state.memory[buf_i + i] = 0
                else:
                    self.state.memory[buf_i + i] = 0
            # Advance the position pointer.
            try:
                self.state.globals["_stdin_pos"] = pos + count
            except AttributeError:
                pass
        else:
            # Concrete fill from posix_bytes.
            for i in range(count):
                if i < len(posix_bytes):
                    self.state.memory[buf_i + i] = posix_bytes[i]
                else:
                    self.state.memory[buf_i + i] = 0

    def _fallback_fill(self, buf_i: int, count_i: int, fd_i: Any, call_id: int) -> Any:
        """Fallback: fresh BVS per byte (PagedSymbolicMemory) or zero."""
        z3 = _try_z3()
        use_symbolic = False
        z3_mod = None
        try:
            from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
            if isinstance(self.state.mem, PagedSymbolicMemory):
                z3_mod = z3
                use_symbolic = z3_mod is not None
        except ImportError:
            pass

        if use_symbolic and z3_mod is not None:
            from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
            for i in range(count_i):
                bvs = z3_mod.BitVec(
                    f"read_byte_{fd_i}_{call_id}_{i}", 8
                )
                sym_byte = SymbolicValue(expr=bvs, size=1)
                self.state.store(buf_i + i, sym_byte, 1)
        else:
            for i in range(count_i):
                self.state.memory[buf_i + i] = 0

        _log_debug(
            f"SimReadPosix: fallback fd={fd_i} buf={buf_i:#x} count={count_i} "
            f"({'symbolic' if use_symbolic else 'zero'})"
        )
        return self.ret(
            self.state.domain.const(count_i, _ptr_size(self.state))
        )


class SimWritePosix(SimProcedure):
    """``write(fd, buf, count)`` — routes stdout/stderr to PosixPlugin.

    When ``fd`` is concrete and the PosixPlugin is available, the bytes
    at ``buf..buf+count-1`` are read from memory and appended to the
    posix write buffer for that fd, so ``state.posix.dumps(1)`` captures
    stdout after a run.

    Symbolic policy: if count is non-concrete, returns 0.  If buf is
    non-concrete, the write to memory is skipped; the return is still
    ``count`` (or 0).
    """

    name = "write"
    arity = 3

    def run(self, fd: Any, buf: Any, count: Any) -> Any:
        count_i = _concrete_int(count, self.state)
        fd_i = _concrete_int(fd, self.state)
        buf_i = _concrete_int(buf, self.state)

        if count_i is None or count_i < 0:
            _log_debug("SimWritePosix: non-concrete count; returning 0")
            return self.ret(self.state.domain.const(0, _ptr_size(self.state)))

        posix = getattr(self.state, "posix", None)
        if posix is not None and fd_i is not None and buf_i is not None:
            # Read up to count_i concrete bytes from memory.
            data = bytearray()
            for i in range(count_i):
                b = self.state.memory.get(buf_i + i)
                if b is None or not isinstance(b, int):
                    break  # stop at unmapped or symbolic byte
                data.append(b)
            if data:
                posix.write(fd_i, bytes(data))
            _log_debug(
                f"SimWritePosix: fd={fd_i} buf={buf_i:#x} count={count_i} "
                f"({len(data)} bytes to posix)"
            )
        else:
            _log_debug(
                f"SimWritePosix: fd={fd} buf={buf} count={count_i} (no-op; "
                f"posix or concrete args unavailable)"
            )

        return self.ret(self.state.domain.const(count_i, _ptr_size(self.state)))


# ---------------------------------------------------------------------------
# SimProcedure for raw syscall exit / exit_group
# ---------------------------------------------------------------------------
class SimExitSyscall(SimProcedure):
    """Exit syscall handler — terminates the current path.

    Sets the ``_exited`` flag in ``state.globals`` so the symbex engine /
    caller can detect that the path has ended cleanly.  Does NOT call
    ``sys.exit``; the framework models it as an end-of-path condition.
    """

    name = "exit"
    arity = 1

    def run(self, status: Any) -> Any:
        status_i = _concrete_int(status, self.state)
        _log_debug(
            f"SimExitSyscall: exit(status={status_i}) — marking path as exited"
        )
        try:
            self.state.globals["_exited"] = True
            if status_i is not None:
                self.state.globals["_exit_status"] = status_i
        except AttributeError:
            pass
        # Return 0 to the return register (not meaningful for exit, but keeps
        # the engine from reading stale data after the SimProcedure runs).
        return self.ret(self.state.domain.const(0, _ptr_size(self.state)))


# Singleton SimExitSyscall instance so dispatch_syscall can reuse it.
_SIM_EXIT_SYSCALL = SimExitSyscall()


# ---------------------------------------------------------------------------
# dispatch_syscall — raw LLIL_SYSCALL / MLIL_SYSCALL routing
# ---------------------------------------------------------------------------
#: Per-arch syscall table mapping: arch_name → {syscall_nr → name}
#
# Aliases handle the multiple BN arch strings that map to the same ABI:
#   ``aarch64`` / ``arm64`` → aarch64 (64-bit ARM; BN uses both strings).
#   ``i386`` / ``x86``     → i386 int-0x80 (BN typically uses ``x86`` for 32-bit
#                             x86; ``i386`` is included for forward-compat and
#                             test symmetry — the ABI is identical).
#   ``armv7`` / ``thumb2`` / ``armv7eb`` / ``thumb2eb`` → ARM EABI (the
#                             big-endian *eb variants share the same syscall
#                             numbers; endianness only affects byte layout, not
#                             the number-to-name mapping).
#   ``mips32`` / ``mipsel32`` / ``mips`` / ``mipsel`` → MIPS o32 (BN may use
#                             either the explicit-width or the short form; all
#                             four resolve to the same 4000-based o32 table).
#   ``mips64`` / ``mipsel64`` / ``cavium-mips64`` → MIPS n64 (unambiguously
#                             64-bit BN arch names; n64 uses a 5000-based offset
#                             — see ``_LINUX_MIPS_N64_SYSCALL_TABLE``).
#   ``mips3`` / ``mipsel3`` → MIPS o32.  BN's DEFAULT calling convention for the
#                             MIPS-III ISA names is o32 (verified empirically), so
#                             they map to the same 4000-based o32 table as
#                             ``mips32``/``mipsel32``.  (This reverses an earlier
#                             conservative "leave unmapped" decision — BN settling
#                             on o32 by default makes o32 the correct mapping.)
_SYSCALL_TABLES: Dict[str, Dict[int, str]] = {
    # 64-bit x86 / AArch64 (existing; unchanged)
    "x86_64": _LINUX_X86_64_SYSCALL_TABLE,
    "aarch64": _LINUX_AARCH64_SYSCALL_TABLE,
    "arm64": _LINUX_AARCH64_SYSCALL_TABLE,
    # 32-bit x86 (i386 int-0x80 ABI)
    "i386": _LINUX_I386_SYSCALL_TABLE,
    "x86": _LINUX_I386_SYSCALL_TABLE,
    # ARM 32-bit EABI (LE and BE variants share the same syscall numbers)
    "armv7": _LINUX_ARM_EABI_SYSCALL_TABLE,
    "thumb2": _LINUX_ARM_EABI_SYSCALL_TABLE,
    "armv7eb": _LINUX_ARM_EABI_SYSCALL_TABLE,
    "thumb2eb": _LINUX_ARM_EABI_SYSCALL_TABLE,
    # MIPS o32 (LE and BE; explicit-width and short BN arch names)
    "mips32": _LINUX_MIPS_O32_SYSCALL_TABLE,
    "mipsel32": _LINUX_MIPS_O32_SYSCALL_TABLE,
    "mips": _LINUX_MIPS_O32_SYSCALL_TABLE,
    "mipsel": _LINUX_MIPS_O32_SYSCALL_TABLE,
    # MIPS-III ISA (mips3 BE / mipsel3 LE) — BN's DEFAULT CC is o32 (verified),
    # so these map to the same 4000-based o32 table.  (Reverses an earlier
    # "leave unmapped" decision — BN defaulting to o32 makes o32 correct.)
    "mips3": _LINUX_MIPS_O32_SYSCALL_TABLE,
    "mipsel3": _LINUX_MIPS_O32_SYSCALL_TABLE,
    # MIPS n64 (64-bit MIPS; 5000-based offset, BN arch names). Only the
    # unambiguously-64-bit names are mapped to n64.
    "mips64": _LINUX_MIPS_N64_SYSCALL_TABLE,
    "mipsel64": _LINUX_MIPS_N64_SYSCALL_TABLE,
    "cavium-mips64": _LINUX_MIPS_N64_SYSCALL_TABLE,
    # RISC-V (32-bit and 64-bit) — asm-generic ABI shared with AArch64.
    # Both rv32gc and rv64gc use the same asm-generic syscall numbers.
    "rv32gc": _LINUX_RISCV_SYSCALL_TABLE,
    "rv64gc": _LINUX_RISCV_SYSCALL_TABLE,
    # PowerPC (32-bit and 64-bit, BE and LE) — arch/powerpc syscall.tbl numbers.
    # All four variants share the same Linux syscall table.
    "ppc": _LINUX_PPC_SYSCALL_TABLE,
    "ppc_le": _LINUX_PPC_SYSCALL_TABLE,
    "ppc64": _LINUX_PPC_SYSCALL_TABLE,
    "ppc64_le": _LINUX_PPC_SYSCALL_TABLE,
    # Embedded PowerPC variants (SPE/e500, VLE, paired-single, QPX) — PPC family,
    # same Linux PPC syscall numbers as the base ppc table.
    "ppc_spe": _LINUX_PPC_SYSCALL_TABLE,
    "ppcvle": _LINUX_PPC_SYSCALL_TABLE,
    "ppc_ps": _LINUX_PPC_SYSCALL_TABLE,
    "ppc_qpx": _LINUX_PPC_SYSCALL_TABLE,
    # NOTE: r5900l (PS2 Emotion Engine) is intentionally ABSENT — PS2 uses its
    # own syscall mechanism, not Linux o32.  x86_16 (DOS int 0x21) is likewise
    # absent (not modeled).
}


def dispatch_syscall(state: "State[Any]", registry: "ProcedureRegistry") -> bool:
    """Dispatch a raw syscall (LLIL_SYSCALL / MLIL_SYSCALL) on ``state``.

    Called from ``visit_llil_syscall`` / ``visit_mlil_syscall`` in the IL
    adapters.  Reads the syscall number from the arch's syscall-number
    register (e.g. ``rax`` on x86-64, ``x8`` on aarch64), maps it to a
    name via the per-arch table, then dispatches to a ``SimProcedure`` in
    ``registry`` OR to the built-in ``read``/``write``/``exit`` handlers.

    Argument registers are read in ABI order (x86-64: rdi/rsi/rdx/r10;
    aarch64: x0-x5) and passed positionally to the procedure's ``run``
    method via the same ``as_summary().apply(state, ...)`` path used by
    ``apply_summary_if_any``.

    Returns ``True`` if the syscall was handled (caller may proceed to
    next instruction), ``False`` if unhandled or if the syscall number
    could not be concretized (caller should fall through with a debug log).

    The ``exit``/``exit_group`` syscalls set ``state.globals["_exited"]``
    to ``True`` so the engine can detect path termination.

    Limitations (raw-syscall path is for stripped / static-no-libc targets;
    libc-linked binaries never reach it):

    * **read/write require a Posix-aware registry.**  ``read``/``write`` route
      through ``registry.lookup(name)``, which only resolves when ``registry``
      is the Posix registry from ``build_registry()`` (what ``Project`` uses).
      With a bare ``default_registry()`` they have no summary, so ``read``/
      ``write`` fall through gracefully (return ``False``) — no crash, but no
      symbolic-stdin effect.
    * **Nested exit pops one frame.**  The caller (``visit_*_syscall``) turns a
      dispatched ``exit`` into ``StepResult(is_return=True)``, which terminates
      the path cleanly when ``exit`` is issued at the top frame (the common
      case) but only pops ONE call frame for a deeply-nested raw ``exit``.  The
      ``_exited`` flag is set regardless; a future engine-level hard-terminate
      on ``_exited`` would make nested exit fully correct.
    """
    arch = getattr(state.bv, "arch", None)
    arch_name: Optional[str] = getattr(arch, "name", None)
    if not isinstance(arch_name, str):
        arch_name = None

    # Use from_bv to get BN-derived syscall regs where available (sources
    # platform.system_call_convention).  Falls back to the static tables on
    # BN-less fakes.
    cc = CallingConvention.from_bv(state.bv)

    # 1. Read syscall number from the arch's dedicated register.
    nr_reg = cc.syscall_nr_reg
    if nr_reg is None:
        _log_debug(
            f"dispatch_syscall: unknown syscall-number register for arch "
            f"{arch_name!r}; falling through"
        )
        return False

    nr_val = state.get_reg(nr_reg)
    nr: Optional[int] = None
    try_conc = getattr(getattr(state, "domain", None), "try_concretize", None)
    if try_conc is not None:
        try:
            c = try_conc(nr_val)
        except Exception:
            c = None
        if c is not None:
            try:
                nr = int(c)
            except Exception:
                pass
    if nr is None and isinstance(nr_val, int):
        nr = nr_val
    if nr is None:
        _log_debug(
            f"dispatch_syscall: symbolic syscall number in {nr_reg}; "
            f"falling through (no dispatch)"
        )
        return False

    # 2. Map syscall number → name.
    table = _SYSCALL_TABLES.get(arch_name or "")
    name: Optional[str] = None
    if table is not None:
        name = table.get(nr)

    if name is None:
        _log_debug(
            f"dispatch_syscall: syscall nr={nr} unknown for arch {arch_name!r}; "
            f"falling through"
        )
        return False

    _log_debug(
        f"dispatch_syscall: arch={arch_name!r} nr={nr} → {name!r}"
    )

    # 3. Collect syscall args from the ABI arg registers.
    arg_regs = cc.syscall_arg_regs
    # The standard I/O syscalls (read/write/exit) take up to 3 args; we read
    # up to 6 for completeness but only pass as many as the procedure's arity.
    all_args = [state.get_reg(r) for r in arg_regs] if arg_regs else []

    # 4a. Handle exit / exit_group BEFORE the registry: path-termination
    #     semantics must always apply regardless of what the registry holds for
    #     "exit" (the default_registry() entry is a log+fall-through that does
    #     NOT set _exited).  We always set the flag and return True so the
    #     adapters can signal is_return=True to the engine.
    if name in ("exit", "exit_group"):
        status_val = all_args[0] if all_args else state.domain.const(0, 8)
        status_i = _concrete_int(status_val, state)
        _log_debug(
            f"dispatch_syscall: exit(status={status_i}) — marking path as exited"
        )
        try:
            state.globals["_exited"] = True
            if status_i is not None:
                state.globals["_exit_status"] = status_i
        except AttributeError:
            pass
        return True

    # 4b. Dispatch via the registry (allows user overrides of read/write/etc).
    #
    # SimProcedures read their args via ``_arg(state, i)``, which uses the
    # FUNCTION-CALL calling convention (e.g. rdi/rsi on x86-64, the stack for
    # i386 cdecl). A raw syscall, however, puts its args in the SYSCALL ABI
    # registers (i386 int 0x80: nr=eax, args=ebx/ecx/edx; MIPS o32: nr=$v0,
    # args=$a0-$a3). Rather than stage those values into function-call register
    # or stack positions (which would have to mutate — and then perfectly
    # restore — process memory mid-path, and would silently concretize a
    # symbolic arg), we hand the already-collected arg DOMAIN VALUES to ``_arg``
    # directly via a ``state.globals`` override. This preserves symbolic args
    # verbatim, touches no simulated memory, and needs no rollback. Restored in
    # ``finally`` so nested/subsequent dispatches see a clean slate.
    summary = registry.lookup(name)
    if summary is not None:
        _fake_callee_obj = type(
            "_FakeCallee", (),
            {"name": name, "symbol": type("_S", (), {"short_name": name})()}
        )()

        _had_override = False
        _prev_override: Any = None
        try:
            try:
                _prev_override = state.globals.get("_syscall_args")
                state.globals["_syscall_args"] = list(all_args)
                _had_override = True
            except Exception:
                pass  # no globals plugin — _arg will fall back to the ABI path
            result = summary.apply(state, state.bv, _fake_callee_obj)
        finally:
            if _had_override:
                try:
                    state.globals["_syscall_args"] = _prev_override
                except Exception:
                    pass

        # Write the return value (if any) into the syscall return register.
        ret_reg = cc.syscall_ret_reg
        if result is not None and ret_reg is not None:
            state.set_reg(ret_reg, result)
        return True

    _log_debug(
        f"dispatch_syscall: {name!r} (nr={nr}) has no summary; falling through"
    )
    return False


# ---------------------------------------------------------------------------
# Registry helper — builds a registry with posix-aware SimRead/Write
# ---------------------------------------------------------------------------
def build_registry() -> ProcedureRegistry:
    """Return a ``ProcedureRegistry`` with posix-routed read/write.

    Starts from the standard ``default_registry()`` (7 builtin libc
    summaries), adds the expanded libc SimProcedures, then overrides
    ``read`` and ``write`` with the posix-aware versions.

    Use this registry for symbolic runs where ``state.posix`` is seeded with
    stdin data.  Concrete/taint runs can continue to use ``default_registry()``
    — the posix-aware procedures degrade to zero-fill / no-op on FlatByteMemory.
    """
    reg = default_registry()
    add_expanded_libc(reg)
    # Override read/write with posix-aware versions.
    SimReadPosix().register_into(reg)
    SimWritePosix().register_into(reg)
    return reg


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------
def _write_ptr(
    state: "State[Any]",
    addr: int,
    ptr_val: int,
    ptr_size: int,
) -> None:
    """Write a pointer value into ``state.memory`` at ``addr`` (endianness-aware).

    Writes raw concrete bytes through the dict shim (not ``state.store``) so the
    bytes stay concrete-readable for the argv/envp pointer-array layout and the
    procedure helpers.  Byte order follows the loaded architecture
    (``arch.endianness_of``): little-endian places the LSB at ``addr`` (the
    historical behaviour, byte-identical for x86_64/aarch64); big-endian places
    the MSB at ``addr`` (``mipseb`` / ``*eb``).
    """
    from ragnar_analysis_framework.core.arch import endianness_of

    big_endian = endianness_of(state) == "big"
    for i in range(ptr_size):
        byte = (ptr_val >> (i * 8)) & 0xFF  # i-th LSB
        dst = addr + (ptr_size - 1 - i) if big_endian else addr + i
        state.memory[dst] = byte


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = [
    "CallingConvention",
    "SimOS",
    "SimReadPosix",
    "SimWritePosix",
    "SimExitSyscall",
    "build_registry",
    "seed_symbolic_stdin",
    "dispatch_syscall",
    "STACK_TOP",
    "DATA_REGION_BASE",
    "_LINUX_X86_64_SYSCALL_TABLE",
    "_LINUX_AARCH64_SYSCALL_TABLE",
    "_LINUX_I386_SYSCALL_TABLE",
    "_LINUX_ARM_EABI_SYSCALL_TABLE",
    "_LINUX_MIPS_O32_SYSCALL_TABLE",
    "_LINUX_MIPS_N64_SYSCALL_TABLE",
    "_LINUX_RISCV_SYSCALL_TABLE",
    "_LINUX_PPC_SYSCALL_TABLE",
    "_SYSCALL_TABLES",
]
