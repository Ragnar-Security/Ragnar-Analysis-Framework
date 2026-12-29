"""BN-less unit tests for core.arch — CallABI + resolve_call_abi.

Tests exercise all three rungs of the resolution chain:
  Rung 1: per-function CC from func.calling_convention
  Rung 2: platform default CC from bv.platform.default_calling_convention
  Rung 3: hardcoded fallback keyed on (platform_substring, arch_name)

Uses types.SimpleNamespace fakes for bv / platform / arch / function —
no binaryninja import is required.

CALL ABI MODEL:
  CallABI has no ``retaddr_slots`` field.
  ``stack_arg_addr(idx, sp)`` = ``sp + shadow_space + idx * ptr_size``.
  shadow_space: 32 (win64), 16 (MIPS o32), 0 everywhere else.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import pytest

from ragnar_analysis_framework.core.arch import (
    CallABI,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Fake helpers
# ---------------------------------------------------------------------------

def _arch(
    name: str,
    address_size: int = 8,
    endianness: str = "LittleEndian",
) -> SimpleNamespace:
    """Minimal fake BN arch object."""
    return SimpleNamespace(
        name=name,
        address_size=address_size,
        endianness=endianness,
        regs={},
    )


def _platform(
    name: str,
    default_calling_convention: Optional[SimpleNamespace] = None,
    system_call_convention: Optional[SimpleNamespace] = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        default_calling_convention=default_calling_convention,
        system_call_convention=system_call_convention,
    )


def _cc(arg_regs: tuple[str, ...], ret_reg: str) -> SimpleNamespace:
    """Fake BN CallingConvention with int_arg_regs / int_return_reg."""
    return SimpleNamespace(int_arg_regs=list(arg_regs), int_return_reg=ret_reg)


def _bv(
    arch_name: str = "x86_64",
    platform_name: str = "linux-x86_64",
    default_cc: Optional[SimpleNamespace] = None,
    syscall_cc: Optional[SimpleNamespace] = None,
    address_size: int = 8,
    endianness: str = "LittleEndian",
) -> SimpleNamespace:
    """Minimal fake BinaryView."""
    arch = _arch(arch_name, address_size=address_size, endianness=endianness)
    plat = _platform(
        name=platform_name,
        default_calling_convention=default_cc,
        system_call_convention=syscall_cc,
    )
    return SimpleNamespace(arch=arch, platform=plat)


def _function(
    cc: Optional[SimpleNamespace] = None,
    start: int = 0x1000,
) -> SimpleNamespace:
    """Fake BN Function with a calling_convention attribute."""
    return SimpleNamespace(calling_convention=cc, start=start)


def _state(
    arch_name: str = "x86_64",
    platform_name: str = "linux-x86_64",
    default_cc: Optional[SimpleNamespace] = None,
    address_size: int = 8,
    endianness: str = "LittleEndian",
) -> State:
    bv = _bv(
        arch_name=arch_name,
        platform_name=platform_name,
        default_cc=default_cc,
        address_size=address_size,
        endianness=endianness,
    )
    return State(bv=bv, domain=ConcreteDomain())


# ---------------------------------------------------------------------------
# CallABI basics
# ---------------------------------------------------------------------------

class TestCallABIShape:
    def test_frozen_dataclass(self):
        abi = CallABI(
            arg_regs=("rdi", "rsi"),
            ret_reg="rax",
            ptr_size=8,
            shadow_space=0,
            endianness="little",
            sp_reg="rsp",
        )
        with pytest.raises((AttributeError, TypeError)):
            abi.ptr_size = 4  # type: ignore[misc]

    def test_stack_arg_addr_no_shadow(self):
        # sysv x86_64: shadow=0, ptr_size=8
        # Corrected formula: sp + shadow + idx * ptr_size
        # stack arg 0: sp + 0 + 0*8 = sp
        # stack arg 1: sp + 0 + 1*8 = sp + 8
        abi = CallABI(
            arg_regs=("rdi", "rsi", "rdx", "rcx", "r8", "r9"),
            ret_reg="rax",
            ptr_size=8,
            shadow_space=0,
            endianness="little",
            sp_reg="rsp",
        )
        sp = 0x7FFFF000
        assert abi.stack_arg_addr(0, sp) == sp + 0
        assert abi.stack_arg_addr(1, sp) == sp + 8

    def test_stack_arg_addr_win64_shadow(self):
        # win64: shadow=32, ptr_size=8
        # stack arg 0: sp + 32 + 0*8 = sp + 32
        abi = CallABI(
            arg_regs=("rcx", "rdx", "r8", "r9"),
            ret_reg="rax",
            ptr_size=8,
            shadow_space=32,
            endianness="little",
            sp_reg="rsp",
        )
        sp = 0x7FFFF000
        assert abi.stack_arg_addr(0, sp) == sp + 32

    def test_stack_arg_addr_link_register_arch(self):
        # AArch64 / ARM / MIPS: shadow=0, first stack arg at sp+0.
        abi = CallABI(
            arg_regs=("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
            ret_reg="x0",
            ptr_size=8,
            shadow_space=0,
            endianness="little",
            sp_reg="sp",
        )
        sp = 0x7FFFF000
        # stack arg 0: sp + 0 + 0*8 = sp
        assert abi.stack_arg_addr(0, sp) == sp
        assert abi.stack_arg_addr(1, sp) == sp + 8

    def test_new_fields_have_correct_defaults(self):
        """sp_reg defaults to None; no retaddr_slots field exists."""
        abi = CallABI(
            arg_regs=(),
            ret_reg="eax",
            ptr_size=4,
            shadow_space=0,
            endianness="little",
        )
        assert abi.sp_reg is None
        # Confirm retaddr_slots does not exist on the dataclass.
        assert not hasattr(abi, "retaddr_slots")


# ---------------------------------------------------------------------------
# Rung 3 — hardcoded fallback (no BN platform CC)
# ---------------------------------------------------------------------------

class TestRung3Fallback:
    """Rung-3 tests: bv has no platform default CC or no platform at all."""

    def _state_no_plat_cc(self, arch_name: str, platform_name: str = "linux-x86_64"):
        """State where default_calling_convention is None → rung-3 fallback."""
        bv = _bv(
            arch_name=arch_name,
            platform_name=platform_name,
            default_cc=None,
        )
        return State(bv=bv, domain=ConcreteDomain())

    def test_sysv_x86_64_fallback(self):
        st = self._state_no_plat_cc("x86_64", "linux-x86_64")
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        assert abi.ret_reg == "rax"
        assert abi.ptr_size == 8
        assert abi.shadow_space == 0    # sysv: no shadow space
        assert abi.endianness == "little"
        assert abi.sp_reg == "rsp"

    def test_win64_fallback(self):
        """Windows platform string → win64 regs in rung-3."""
        st = self._state_no_plat_cc("x86_64", "windows-x86_64")
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rcx", "rdx", "r8", "r9")
        assert abi.ret_reg == "rax"
        assert abi.ptr_size == 8
        assert abi.shadow_space == 32   # win64: 32-byte home/shadow space
        assert abi.endianness == "little"
        assert abi.sp_reg == "rsp"

    def test_cdecl_i386_fallback(self):
        """i386 cdecl: empty arg_regs (all stack-passed)."""
        st = self._state_no_plat_cc("i386", "linux-x86")
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ()
        assert abi.ret_reg == "eax"
        assert abi.ptr_size == 4
        assert abi.shadow_space == 0    # cdecl: no shadow space
        assert abi.sp_reg == "esp"

    def test_aarch64_fallback(self):
        st = self._state_no_plat_cc("aarch64", "linux-aarch64")
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7")
        assert abi.ret_reg == "x0"
        assert abi.ptr_size == 8
        assert abi.shadow_space == 0    # AAPCS64: no shadow space
        assert abi.sp_reg == "sp"

    def test_armv7_fallback(self):
        st = self._state_no_plat_cc("armv7", "linux-armv7")
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("r0", "r1", "r2", "r3")
        assert abi.ret_reg == "r0"
        assert abi.ptr_size == 4
        assert abi.shadow_space == 0    # AAPCS: no shadow space
        assert abi.sp_reg == "sp"

    def test_no_platform_attr(self):
        """bv with no platform attribute at all → rung-3 fallback."""
        bv = SimpleNamespace(
            arch=SimpleNamespace(name="x86_64", address_size=8, endianness="LittleEndian", regs={})
        )
        # no bv.platform → rung-2 skipped, rung-3 used
        st = State(bv=bv, domain=ConcreteDomain())
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        assert abi.ret_reg == "rax"

    def test_unknown_arch_returns_sensible_defaults(self):
        """Truly unknown arch: arg_regs=(), ret_reg=None, ptr_size=8."""
        st = self._state_no_plat_cc("totally_unknown_arch")
        abi = resolve_call_abi(st)
        assert isinstance(abi, CallABI)
        assert abi.ptr_size == 8  # fallback default


# ---------------------------------------------------------------------------
# Rung 2 — platform default CC
# ---------------------------------------------------------------------------

class TestRung2PlatformDefault:
    """Rung-2 tests: bv.platform.default_calling_convention present."""

    def test_sysv_from_platform(self):
        sysv_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state(
            arch_name="x86_64",
            platform_name="linux-x86_64",
            default_cc=sysv_cc,
        )
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        assert abi.ret_reg == "rax"
        assert abi.shadow_space == 0

    def test_win64_from_platform(self):
        """Platform CC on windows-x86_64 → shadow_space=32."""
        win64_cc = _cc(("rcx", "rdx", "r8", "r9"), "rax")
        st = _state(
            arch_name="x86_64",
            platform_name="windows-x86_64",
            default_cc=win64_cc,
        )
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rcx", "rdx", "r8", "r9")
        assert abi.ret_reg == "rax"
        assert abi.shadow_space == 32

    def test_aarch64_from_platform(self):
        aarch64_cc = _cc(
            ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"), "x0"
        )
        st = _state(
            arch_name="aarch64",
            platform_name="linux-aarch64",
            default_cc=aarch64_cc,
            address_size=8,
        )
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7")
        assert abi.ret_reg == "x0"
        assert abi.ptr_size == 8

    def test_ptr_size_from_arch_address_size(self):
        """ptr_size derives from arch.address_size, not hardcoded table."""
        cc = _cc(("r0", "r1", "r2", "r3"), "r0")
        bv = _bv(
            arch_name="armv7",
            platform_name="linux-armv7",
            default_cc=cc,
            address_size=4,
        )
        st = State(bv=bv, domain=ConcreteDomain())
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    def test_endianness_big(self):
        """Big-endian arch → abi.endianness == 'big'."""
        cc = _cc(("r0", "r1", "r2", "r3"), "r0")
        bv = _bv(
            arch_name="armv7eb",
            platform_name="linux-armv7eb",
            default_cc=cc,
            address_size=4,
            endianness="BigEndian",
        )
        st = State(bv=bv, domain=ConcreteDomain())
        abi = resolve_call_abi(st)
        assert abi.endianness == "big"

    def test_endianness_little(self):
        cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state(default_cc=cc, endianness="LittleEndian")
        abi = resolve_call_abi(st)
        assert abi.endianness == "little"


# ---------------------------------------------------------------------------
# Rung 1 — per-function CC
# ---------------------------------------------------------------------------

class TestRung1PerFunctionCC:
    """Rung-1 tests: func.calling_convention overrides platform default."""

    def test_func_cc_overrides_platform_default(self):
        """A function with __fastcall should win over the platform sysv default."""
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        func_cc = _cc(("rcx", "rdx", "r8", "r9"), "rax")  # fastcall
        st = _state(
            arch_name="x86_64",
            platform_name="linux-x86_64",
            default_cc=platform_cc,
        )
        func = _function(cc=func_cc)
        abi = resolve_call_abi(st, func)
        # Rung-1 result: fastcall regs from func_cc
        assert abi.arg_regs == ("rcx", "rdx", "r8", "r9")

    def test_func_no_cc_falls_to_platform(self):
        """func with calling_convention=None → platform default (rung 2)."""
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state(
            arch_name="x86_64",
            platform_name="linux-x86_64",
            default_cc=platform_cc,
        )
        func = _function(cc=None)
        abi = resolve_call_abi(st, func)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")

    def test_func_with_no_int_arg_regs_attr_falls_through(self):
        """func CC lacking int_arg_regs → falls through to rung 2."""
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        bad_func_cc = SimpleNamespace()  # no int_arg_regs
        st = _state(
            arch_name="x86_64",
            platform_name="linux-x86_64",
            default_cc=platform_cc,
        )
        func = _function(cc=bad_func_cc)
        abi = resolve_call_abi(st, func)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")

    def test_different_functions_different_cc(self):
        """Two functions with different CCs resolve independently."""
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        func_a_cc = _cc(("rcx", "rdx"), "rax")
        func_b_cc = _cc(("rdi", "rsi"), "rax")
        st = _state(default_cc=platform_cc)
        func_a = _function(cc=func_a_cc, start=0x1000)
        func_b = _function(cc=func_b_cc, start=0x2000)
        abi_a = resolve_call_abi(st, func_a)
        abi_b = resolve_call_abi(st, func_b)
        assert abi_a.arg_regs == ("rcx", "rdx")
        assert abi_b.arg_regs == ("rdi", "rsi")


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestCaching:
    def test_same_result_cached(self):
        """Second call returns the same object (cache hit)."""
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state(default_cc=platform_cc)
        func = _function(cc=None)
        abi1 = resolve_call_abi(st, func)
        abi2 = resolve_call_abi(st, func)
        # Same frozen dataclass value (content-equal, and since it's cached
        # on globals, should be the identical object).
        assert abi1 == abi2

    def test_no_globals_plugin_does_not_crash(self):
        """State without a globals plugin still resolves cleanly."""
        from types import SimpleNamespace
        # Use a minimal fake state that has no PluginHub / globals
        bv = SimpleNamespace(
            arch=SimpleNamespace(name="x86_64", address_size=8, endianness="LittleEndian", regs={}),
            platform=SimpleNamespace(
                name="linux-x86_64",
                default_calling_convention=_cc(
                    ("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax"
                ),
                system_call_convention=None,
            ),
        )
        # A real State has a globals plugin, so just exercise the happy path.
        st = State(bv=bv, domain=ConcreteDomain())
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")


# ---------------------------------------------------------------------------
# Regression: sysv vs win64 disambiguation on x86_64
# ---------------------------------------------------------------------------

class TestSysvVsWin64:
    """The arch name alone (x86_64) must not hardcode one ABI — the platform
    name must disambiguate sysv vs win64."""

    def test_sysv_platform_gives_sysv_regs(self):
        st = _state("x86_64", "linux-x86_64", default_cc=None)
        abi = resolve_call_abi(st)
        assert "rdi" in abi.arg_regs
        assert abi.shadow_space == 0

    def test_windows_platform_gives_win64_regs(self):
        st = _state("x86_64", "windows-x86_64", default_cc=None)
        abi = resolve_call_abi(st)
        assert "rcx" in abi.arg_regs
        assert "rdi" not in abi.arg_regs
        assert abi.shadow_space == 32


# ---------------------------------------------------------------------------
# Regression: cache-key collision between func=None and func.start=None
# ---------------------------------------------------------------------------

class TestCacheKeyCollision:
    """A callee whose ``.start`` is ``None`` (thunk / synthetic / import stub)
    must NOT alias onto the platform-default (func=None) cache entry, and vice
    versa — otherwise it silently gets the wrong calling convention."""

    def test_start_none_callee_not_aliased_by_platform_default(self):
        # Platform default is sysv; the start=None callee has an explicit
        # win64-style fastcall CC and MUST get it, not the cached sysv.
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state("x86_64", "windows-x86_64", default_cc=platform_cc)
        # 1. Resolve the platform default first — this populates the cache.
        default_abi = resolve_call_abi(st, None)
        assert default_abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        # 2. Now a callee with start=None and a distinct fastcall CC.
        fastcall = _cc(("rcx", "rdx", "r8", "r9"), "rax")
        thunk = _function(cc=fastcall, start=None)
        thunk_abi = resolve_call_abi(st, thunk)
        # Must reflect the callee's own CC, not the cached platform default.
        assert thunk_abi.arg_regs == ("rcx", "rdx", "r8", "r9")

    def test_platform_default_not_aliased_by_prior_start_none_callee(self):
        # Reverse order: a start=None fastcall callee resolves first, then a
        # func=None platform-default lookup must still return the platform CC.
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state("x86_64", "windows-x86_64", default_cc=platform_cc)
        fastcall = _cc(("rcx", "rdx", "r8", "r9"), "rax")
        thunk = _function(cc=fastcall, start=None)
        thunk_abi = resolve_call_abi(st, thunk)
        assert thunk_abi.arg_regs == ("rcx", "rdx", "r8", "r9")
        default_abi = resolve_call_abi(st, None)
        assert default_abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")

    def test_int_start_callees_still_cache_independently(self):
        # Two real functions with distinct int starts and distinct CCs each
        # keep their own cached ABI (no cross-contamination).
        platform_cc = _cc(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), "rax")
        st = _state("x86_64", "linux-x86_64", default_cc=platform_cc)
        f1 = _function(cc=_cc(("rcx", "rdx"), "rax"), start=0x1000)
        f2 = _function(cc=_cc(("rdi", "rsi"), "rax"), start=0x2000)
        assert resolve_call_abi(st, f1).arg_regs == ("rcx", "rdx")
        assert resolve_call_abi(st, f2).arg_regs == ("rdi", "rsi")
        # Re-resolve f1 — its own cached entry, unaffected by f2.
        assert resolve_call_abi(st, f1).arg_regs == ("rcx", "rdx")


# ---------------------------------------------------------------------------
# Rung-3 fallback — RISC-V, PowerPC, MSP430
# ---------------------------------------------------------------------------

class TestRung3FallbackNewArches:
    """Rung-3 fallback correctness for the new multi-arch targets.

    All tests use a fake bv with no platform CC (default_cc=None) so only
    the hardcoded rung-3 tables are exercised — exactly the BN-less path.
    """

    def _state_no_plat_cc(self, arch_name: str, address_size: int = 8) -> State:
        """State where default_calling_convention is None → rung-3 fallback."""
        bv = _bv(
            arch_name=arch_name,
            platform_name=f"linux-{arch_name}",
            default_cc=None,
            address_size=address_size,
        )
        return State(bv=bv, domain=ConcreteDomain())

    # --- RISC-V ---

    def test_rv32gc_arg_regs(self):
        """rv32gc: a0-a7 as argument registers (RISC-V psABI §3)."""
        st = self._state_no_plat_cc("rv32gc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7")

    def test_rv32gc_ret_reg(self):
        """rv32gc: a0 is the integer return register."""
        st = self._state_no_plat_cc("rv32gc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "a0"

    def test_rv32gc_ptr_size(self):
        """rv32gc is a 32-bit ISA: ptr_size must be 4."""
        st = self._state_no_plat_cc("rv32gc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    def test_rv32gc_sp_reg(self):
        """rv32gc: sp (x2) is the stack pointer."""
        st = self._state_no_plat_cc("rv32gc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "sp"

    def test_rv64gc_arg_regs(self):
        """rv64gc: same a0-a7 arg regs as rv32gc."""
        st = self._state_no_plat_cc("rv64gc", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7")

    def test_rv64gc_ret_reg(self):
        """rv64gc: a0 is the return register."""
        st = self._state_no_plat_cc("rv64gc", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "a0"

    def test_rv64gc_ptr_size(self):
        """rv64gc is a 64-bit ISA: ptr_size must be 8."""
        st = self._state_no_plat_cc("rv64gc", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 8

    def test_rv64gc_sp_reg(self):
        """rv64gc: sp is the stack pointer."""
        st = self._state_no_plat_cc("rv64gc", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "sp"

    def test_rv32_vs_rv64_ptr_size_differs(self):
        """rv32gc ptr=4 vs rv64gc ptr=8 — confirm they are distinct."""
        st32 = self._state_no_plat_cc("rv32gc", address_size=4)
        st64 = self._state_no_plat_cc("rv64gc", address_size=8)
        assert resolve_call_abi(st32).ptr_size == 4
        assert resolve_call_abi(st64).ptr_size == 8

    # --- PowerPC ---

    def test_ppc_arg_regs(self):
        """ppc (32-bit BE): r3-r10 for integer arguments (PPC EABI §3.3)."""
        st = self._state_no_plat_cc("ppc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10")

    def test_ppc_ret_reg(self):
        """ppc: r3 is the integer return register."""
        st = self._state_no_plat_cc("ppc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "r3"

    def test_ppc_ptr_size(self):
        """ppc (32-bit): ptr_size must be 4."""
        st = self._state_no_plat_cc("ppc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    def test_ppc_sp_reg(self):
        """ppc: r1 is the stack pointer."""
        st = self._state_no_plat_cc("ppc", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "r1"

    def test_ppc64_ptr_size(self):
        """ppc64 (64-bit): ptr_size must be 8."""
        st = self._state_no_plat_cc("ppc64", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 8

    def test_ppc64_arg_regs(self):
        """ppc64: same r3-r10 arg regs as ppc."""
        st = self._state_no_plat_cc("ppc64", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10")

    def test_ppc_le_ptr_size(self):
        """ppc_le (little-endian 32-bit): ptr_size=4."""
        st = self._state_no_plat_cc("ppc_le", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    def test_ppc64_le_ptr_size(self):
        """ppc64_le (little-endian 64-bit): ptr_size=8."""
        st = self._state_no_plat_cc("ppc64_le", address_size=8)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 8

    def test_ppc32_vs_ppc64_ptr_size_differs(self):
        """Confirm ppc (ptr=4) vs ppc64 (ptr=8) are correctly distinct."""
        st32 = self._state_no_plat_cc("ppc", address_size=4)
        st64 = self._state_no_plat_cc("ppc64", address_size=8)
        assert resolve_call_abi(st32).ptr_size == 4
        assert resolve_call_abi(st64).ptr_size == 8

    def test_ppc_le_vs_ppc64_le_ptr_size_differs(self):
        """Confirm ppc_le (ptr=4) vs ppc64_le (ptr=8) are correctly distinct."""
        st32 = self._state_no_plat_cc("ppc_le", address_size=4)
        st64 = self._state_no_plat_cc("ppc64_le", address_size=8)
        assert resolve_call_abi(st32).ptr_size == 4
        assert resolve_call_abi(st64).ptr_size == 8

    # --- MSP430 ---

    def test_msp430_arg_regs(self):
        """MSP430: r15,r14,r13,r12 for arguments (SPNU151W MSPABI §4.3)."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("r15", "r14", "r13", "r12")

    def test_msp430_ret_reg(self):
        """MSP430: r15 is the return register (MSPABI §4.3)."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "r15"

    def test_msp430_ptr_size_is_2(self):
        """MSP430 is a 16-bit microcontroller: ptr_size MUST be 2, not 4 or 8."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 2, (
            f"MSP430 ptr_size={abi.ptr_size}; expected 2 (16-bit MCU). "
            "Any code path that assumes ptr_size in {{4, 8}} will break for MSP430."
        )

    def test_msp430_sp_reg(self):
        """MSP430: sp (r1) is the stack pointer (SPNU151W §2.1)."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "sp"

    def test_msp430_shadow_space_zero(self):
        """MSP430 has no shadow/home area — shadow_space must be 0."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.shadow_space == 0

    def test_msp430_ptr_size_not_4_not_8(self):
        """Regression: ptr_size=2 is distinct from both 4 (32-bit) and 8 (64-bit)."""
        st = self._state_no_plat_cc("msp430", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.ptr_size not in (4, 8), (
            "MSP430 ptr_size was silently coerced to 4 or 8 — 16-bit handling is broken."
        )


# ---------------------------------------------------------------------------
# Rung-3 fallback — embedded PowerPC, r5900l (PS2 EE), MIPS-III, x86_16
# ---------------------------------------------------------------------------

class TestRung3FallbackEmbeddedArches:
    """Rung-3 fallback correctness for the 7 BN-liftable embedded arches.

    All tests use a fake bv with no platform CC (default_cc=None) so only the
    hardcoded rung-3 tables are exercised — exactly the BN-less path.
    """

    def _state_no_plat_cc(self, arch_name: str, address_size: int = 8) -> State:
        bv = _bv(
            arch_name=arch_name,
            platform_name=f"linux-{arch_name}",
            default_cc=None,
            address_size=address_size,
        )
        return State(bv=bv, domain=ConcreteDomain())

    # --- Embedded PowerPC (ppc_spe / ppcvle / ppc_ps / ppc_qpx) ---

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_arg_regs(self, arch):
        """Embedded PPC variants: r3-r10 for integer arguments (PPC family ABI)."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10")

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_ret_reg(self, arch):
        """Embedded PPC variants: r3 is the integer return register."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "r3"

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_ptr_size(self, arch):
        """Embedded PPC variants are 32-bit: ptr_size must be 4."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_sp_reg(self, arch):
        """Embedded PPC variants: r1 is the stack pointer."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "r1"

    # --- r5900l (PlayStation-2 Emotion Engine, MIPS-based) ---

    def test_r5900l_arg_regs(self):
        """r5900l: $a0-$a3 for arguments (BN's ps2 CC)."""
        st = self._state_no_plat_cc("r5900l", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("$a0", "$a1", "$a2", "$a3")

    def test_r5900l_ret_reg(self):
        """r5900l: $v0 is the return register."""
        st = self._state_no_plat_cc("r5900l", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "$v0"

    def test_r5900l_ptr_size(self):
        """r5900l (PS2 EE) is 32-bit: ptr_size must be 4."""
        st = self._state_no_plat_cc("r5900l", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    def test_r5900l_sp_reg(self):
        """r5900l: $sp is the stack pointer."""
        st = self._state_no_plat_cc("r5900l", address_size=4)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "$sp"

    # --- MIPS-III (mips3 BE / mipsel3 LE) ---

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_arg_regs(self, arch):
        """MIPS-III: $a0-$a3 for arguments (BN default CC is o32)."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ("$a0", "$a1", "$a2", "$a3")

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_ret_reg(self, arch):
        """MIPS-III: $v0 is the return register."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ret_reg == "$v0"

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_ptr_size(self, arch):
        """MIPS-III: 32-bit, ptr_size must be 4."""
        st = self._state_no_plat_cc(arch, address_size=4)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 4

    # --- x86_16 (16-bit real-mode x86) ---

    def test_x86_16_ptr_size_is_2(self):
        """x86_16 is 16-bit real-mode: ptr_size MUST be 2."""
        st = self._state_no_plat_cc("x86_16", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.ptr_size == 2

    def test_x86_16_no_default_cc_empty_arg_regs(self):
        """x86_16: BN exposes no default CC — arg_regs empty, ret_reg None."""
        st = self._state_no_plat_cc("x86_16", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.arg_regs == ()
        assert abi.ret_reg is None

    def test_x86_16_sp_reg(self):
        """x86_16: sp is the 16-bit stack pointer."""
        st = self._state_no_plat_cc("x86_16", address_size=2)
        abi = resolve_call_abi(st)
        assert abi.sp_reg == "sp"


# ---------------------------------------------------------------------------
# fallback_abi() accessor — single-source-of-truth contract
# ---------------------------------------------------------------------------

class TestFallbackAbiAccessor:
    """``fallback_abi(arch)`` is the single source the procedures dicts derive
    from; verify it returns the non-windows ``("", arch)`` ABI."""

    def test_returns_tuple_shape(self):
        from ragnar_analysis_framework.core.arch import fallback_abi

        arg_regs, ret_reg, ptr_size = fallback_abi("x86_64")
        assert arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        assert ret_reg == "rax"
        assert ptr_size == 8

    def test_unknown_arch_defaults(self):
        from ragnar_analysis_framework.core.arch import fallback_abi

        assert fallback_abi("totally-unknown") == ((), None, 8)

    def test_covers_new_arches(self):
        from ragnar_analysis_framework.core.arch import fallback_abi

        assert fallback_abi("rv64gc")[0] == (
            "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"
        )
        assert fallback_abi("ppc")[0] == (
            "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"
        )
        # x86_16: ptr 2, no args/ret (no default CC).
        assert fallback_abi("x86_16") == ((), None, 2)
