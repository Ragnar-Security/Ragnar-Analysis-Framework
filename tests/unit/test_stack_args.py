"""BN-less unit tests for stack-argument reading.

Covers:
  - ``CallABI.stack_arg_addr`` correctness for cdecl x86, sysv x86_64
    overflow, win64 overflow, MIPS o32, and a link-register (ARM) ABI.
  - ``_arg_int`` reading args 0/1/2 from a hand-laid-out concrete stack for
    a cdecl ``CallABI`` (empty ``arg_regs``).
  - A sysv 7th-arg-from-stack case (arg6 = 7th logical arg, first stack slot).
  - A win64 shadow-space case (shadow=32).
  - A MIPS o32 case (shadow=16, first stack arg at [$sp+16]).
  - A link-register-arch case (first stack arg at [sp+0], no retaddr pushed).
  - Register-passed reads are unchanged (idx < len(arg_regs) still reads the
    register, no stack access).

STACK ARGUMENT MODEL:
  ``stack_arg_addr(idx, sp)`` = ``sp + shadow_space + idx * ptr_size``.
  There is NO return-address term.  Procedure summaries run in
  ``visit_llil_call`` BEFORE the engine models the CALL, and this engine
  never simulates the CALL's implicit return-address push (returns are
  driven by ``CallFrame`` control flow, not a stacked retaddr — see
  ``il_adapter/llil.py::visit_llil_push``).  At summary time ``sp`` already
  points at the base of the caller's outgoing-argument area for EVERY
  architecture.  ``shadow_space`` is the caller-reserved home/save area:
  32 for win64, 16 for MIPS o32, 0 elsewhere.

All tests are BN-less: ``State`` is constructed with a ``SimpleNamespace`` fake
``bv`` and ``ConcreteDomain``.  The fake ``bv.arch.stack_pointer`` is set to
the SP register name so ``resolve_call_abi`` (rung-3 fallback) and
``_sp_reg_for_arch`` can find it.

``from __future__ import annotations`` like the rest of the package.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

from ragnar_analysis_framework.core.arch import (
    CallABI,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.procedures import _arg_int
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Helpers — fake BV / State construction
# ---------------------------------------------------------------------------

def _arch(
    name: str,
    address_size: int,
    stack_pointer: Optional[str] = None,
    endianness: str = "LittleEndian",
) -> SimpleNamespace:
    """Minimal fake BN arch with optional stack_pointer attribute."""
    return SimpleNamespace(
        name=name,
        address_size=address_size,
        endianness=endianness,
        stack_pointer=stack_pointer,
        regs={},
    )


def _bv_no_plat_cc(
    arch_name: str,
    address_size: int,
    stack_pointer: Optional[str] = None,
    platform_name: str = "linux",
) -> SimpleNamespace:
    """BV with no platform default CC → rung-3 fallback used."""
    return SimpleNamespace(
        arch=_arch(arch_name, address_size, stack_pointer=stack_pointer),
        platform=SimpleNamespace(
            name=platform_name,
            default_calling_convention=None,
            system_call_convention=None,
        ),
    )


def _make_state(
    arch_name: str,
    address_size: int,
    stack_pointer: Optional[str] = None,
    platform_name: str = "linux",
) -> "State[int]":
    bv = _bv_no_plat_cc(arch_name, address_size, stack_pointer, platform_name)
    return State(bv=bv, domain=ConcreteDomain())


def _cdecl_abi(sp_reg: str = "esp") -> CallABI:
    """Minimal cdecl CallABI (i386-like) with empty arg_regs.

    Corrected: no retaddr_slots field.  shadow_space=0 because cdecl has
    no caller home area — at summary time sp points directly at arg0.
    """
    return CallABI(
        arg_regs=(),
        ret_reg="eax",
        ptr_size=4,
        shadow_space=0,
        endianness="little",
        sp_reg=sp_reg,
    )


def _sysv_abi() -> CallABI:
    """Sysv x86_64 CallABI (6 register args, overflow to stack)."""
    return CallABI(
        arg_regs=("rdi", "rsi", "rdx", "rcx", "r8", "r9"),
        ret_reg="rax",
        ptr_size=8,
        shadow_space=0,
        endianness="little",
        sp_reg="rsp",
    )


def _win64_abi() -> CallABI:
    """Win64 CallABI (4 register args, 32-byte shadow space, overflow to stack)."""
    return CallABI(
        arg_regs=("rcx", "rdx", "r8", "r9"),
        ret_reg="rax",
        ptr_size=8,
        shadow_space=32,
        endianness="little",
        sp_reg="rsp",
    )


def _aarch64_abi() -> CallABI:
    """AArch64 AAPCS64 CallABI (8 register args, shadow=0, no retaddr pushed)."""
    return CallABI(
        arg_regs=("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
        ret_reg="x0",
        ptr_size=8,
        shadow_space=0,
        endianness="little",
        sp_reg="sp",
    )


def _mips_o32_abi() -> CallABI:
    """MIPS o32 CallABI (4 register args $a0-$a3, 16-byte save area, overflow to stack)."""
    return CallABI(
        arg_regs=("$a0", "$a1", "$a2", "$a3"),
        ret_reg="$v0",
        ptr_size=4,
        shadow_space=16,
        endianness="little",
        sp_reg="$sp",
    )


# ---------------------------------------------------------------------------
# Part 1 — stack_arg_addr formula correctness (no State needed)
# ---------------------------------------------------------------------------

class TestStackArgAddrFormula:
    """Verify the address formula for each ABI variant.

    Corrected formula: sp + shadow_space + idx * ptr_size.
    No return-address slot — summaries run before the CALL models its push.
    """

    def test_cdecl_x86_arg0(self):
        """cdecl i386: shadow=0, ptr=4 → stack_arg_addr(0,sp) = sp+0."""
        abi = _cdecl_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(0, sp) == sp + 0

    def test_cdecl_x86_arg1(self):
        """cdecl i386: stack_arg_addr(1,sp) = sp+4."""
        abi = _cdecl_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(1, sp) == sp + 4

    def test_cdecl_x86_arg2(self):
        """cdecl i386: stack_arg_addr(2,sp) = sp+8."""
        abi = _cdecl_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(2, sp) == sp + 8

    def test_sysv_x86_64_overflow_first(self):
        """Sysv x86_64 7th arg (stack index 0): shadow=0 → stack_arg_addr(0,sp)=sp."""
        abi = _sysv_abi()
        sp = 0x7FFF_F000
        # The 7th logical arg (idx=6) has stack_idx = 6 - 6 = 0.
        assert abi.stack_arg_addr(0, sp) == sp + 0

    def test_sysv_x86_64_overflow_second(self):
        """Sysv x86_64 8th arg (stack index 1): stack_arg_addr(1,sp)=sp+8."""
        abi = _sysv_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(1, sp) == sp + 8

    def test_win64_overflow_first(self):
        """Win64 5th arg (stack index 0): sp + 32 (shadow) + 0*8 = sp+32."""
        abi = _win64_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(0, sp) == sp + 32

    def test_win64_overflow_second(self):
        """Win64 6th arg (stack index 1): sp + 32 + 1*8 = sp+40."""
        abi = _win64_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(1, sp) == sp + 40

    def test_aarch64_overflow_first(self):
        """AArch64 9th arg (stack index 0): shadow=0 → stack_arg_addr(0,sp)=sp."""
        abi = _aarch64_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(0, sp) == sp

    def test_aarch64_overflow_second(self):
        """AArch64 10th arg (stack index 1): sp + 0 + 1*8 = sp+8."""
        abi = _aarch64_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(1, sp) == sp + 8

    def test_mips_o32_shadow_space(self):
        """MIPS o32: shadow_space==16 (argument save area for $a0-$a3)."""
        abi = _mips_o32_abi()
        assert abi.shadow_space == 16

    def test_mips_o32_overflow_first(self):
        """MIPS o32 5th arg (stack index 0): sp + 16 (save area) + 0*4 = sp+16."""
        abi = _mips_o32_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(0, sp) == sp + 16

    def test_mips_o32_overflow_second(self):
        """MIPS o32 6th arg (stack index 1): sp + 16 + 1*4 = sp+20."""
        abi = _mips_o32_abi()
        sp = 0x7FFF_F000
        assert abi.stack_arg_addr(1, sp) == sp + 20

    def test_link_register_first_stack_arg_at_sp(self):
        """Confirm LR arches start at sp+0: first stack arg at sp, not sp+8."""
        lr_abi = _aarch64_abi()
        sysv_abi = _sysv_abi()
        sp = 0x1000
        # LR arch and sysv both have shadow=0; first stack arg is at sp exactly.
        assert lr_abi.stack_arg_addr(0, sp) == sp
        assert sysv_abi.stack_arg_addr(0, sp) == sp


# ---------------------------------------------------------------------------
# Part 2 — _arg_int reads from a hand-laid-out concrete stack
# ---------------------------------------------------------------------------

class TestArgIntStackReading:
    """End-to-end tests: _arg_int correctly reads stack-passed arguments.

    Corrected stack layout at summary time (BEFORE the CALL models its push):
      [sp+0]  = arg0 for cdecl (shadow=0, idx=0 → sp+0)
      [sp+4]  = arg1
      [sp+8]  = arg2

    Previously this had a phantom return-address slot at [sp+0]; that was wrong.
    """

    # -- cdecl i386 (all args on stack) -------------------------------------

    def test_cdecl_arg0_from_stack(self):
        """cdecl: arg0 lives at [sp+0]; _arg_int(state, 0) returns it."""
        st = _make_state("i386", 4, stack_pointer="esp", platform_name="linux-x86")
        sp = 0x7FFF_F000
        st.set_reg("esp", sp)
        # Stack layout at summary time (summary fires BEFORE CALL push):
        #   [sp+0]  = arg0  (shadow=0, stack_arg_addr(0,sp) = sp+0)
        #   [sp+4]  = arg1
        #   [sp+8]  = arg2
        st.store(sp + 0, st.domain.const(0xAABB_CCDD, 4), 4)
        st.store(sp + 4, st.domain.const(0x1122_3344, 4), 4)
        st.store(sp + 8, st.domain.const(0xDEAD_BEEF, 4), 4)
        assert _arg_int(st, 0) == 0xAABB_CCDD
        assert _arg_int(st, 1) == 0x1122_3344
        assert _arg_int(st, 2) == 0xDEAD_BEEF

    def test_cdecl_arg_values_distinct(self):
        """Three independent args are read from their own stack slots."""
        st = _make_state("i386", 4, stack_pointer="esp", platform_name="linux-x86")
        sp = 0x7FFF_E000
        st.set_reg("esp", sp)
        for i in range(3):
            st.store(sp + i * 4, st.domain.const(100 + i, 4), 4)
        assert _arg_int(st, 0) == 100
        assert _arg_int(st, 1) == 101
        assert _arg_int(st, 2) == 102

    # -- sysv x86_64: first 6 args in registers, 7th from stack ------------

    def test_sysv_first_six_from_registers(self):
        """Sysv x86_64: args 0-5 are register-passed; no stack access."""
        st = _make_state("x86_64", 8, stack_pointer="rsp")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        # Register args.
        for i, reg in enumerate(("rdi", "rsi", "rdx", "rcx", "r8", "r9")):
            st.set_reg(reg, 10 + i)
        # Write sentinel at [sp+0] — stack must NOT be accessed for idx 0-5.
        st.store(sp + 0, st.domain.const(0xBAD_BABE, 8), 8)
        assert _arg_int(st, 0) == 10
        assert _arg_int(st, 1) == 11
        assert _arg_int(st, 5) == 15

    def test_sysv_seventh_arg_from_stack(self):
        """Sysv x86_64 7th arg (idx=6) read from [sp+0] (shadow=0, stack_idx=0)."""
        st = _make_state("x86_64", 8, stack_pointer="rsp")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        # The 7th arg lives at sp + 0 (shadow) + 0*8 = sp+0.
        st.store(sp + 0, st.domain.const(0xCAFE_BABE_1234_5678, 8), 8)
        assert _arg_int(st, 6) == 0xCAFE_BABE_1234_5678

    def test_sysv_eighth_arg_from_stack(self):
        """Sysv x86_64 8th arg (idx=7) read from [sp+8] (shadow=0, stack_idx=1)."""
        st = _make_state("x86_64", 8, stack_pointer="rsp")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        st.store(sp + 8, st.domain.const(0x0000_DEAD_BEEF_0000, 8), 8)
        assert _arg_int(st, 7) == 0x0000_DEAD_BEEF_0000

    # -- win64: first 4 in registers, shadow space 32, overflow to stack ---

    def test_win64_first_four_from_registers(self):
        """Win64: args 0-3 are register-passed (rcx, rdx, r8, r9)."""
        st = _make_state("x86_64", 8, stack_pointer="rsp",
                         platform_name="windows-x86_64")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        for i, reg in enumerate(("rcx", "rdx", "r8", "r9")):
            st.set_reg(reg, 20 + i)
        assert _arg_int(st, 0) == 20
        assert _arg_int(st, 3) == 23

    def test_win64_fifth_arg_from_stack_with_shadow(self):
        """Win64 5th arg (idx=4) lives at sp + 32 (shadow) + 0*8 = sp+32."""
        st = _make_state("x86_64", 8, stack_pointer="rsp",
                         platform_name="windows-x86_64")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        st.store(sp + 32, st.domain.const(0xABCD_EF01_2345_6789, 8), 8)
        assert _arg_int(st, 4) == 0xABCD_EF01_2345_6789

    def test_win64_sixth_arg_at_sp_plus_40(self):
        """Win64 6th arg (idx=5, stack_idx=1): sp + 32 + 1*8 = sp+40."""
        st = _make_state("x86_64", 8, stack_pointer="rsp",
                         platform_name="windows-x86_64")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        st.store(sp + 40, st.domain.const(0x0011_2233_4455_6677, 8), 8)
        assert _arg_int(st, 5) == 0x0011_2233_4455_6677

    # -- AArch64 (link-register): shadow=0, first stack arg at sp ----------

    def test_aarch64_first_eight_from_registers(self):
        """AArch64: args 0-7 are register-passed (x0-x7)."""
        st = _make_state("aarch64", 8, stack_pointer="sp")
        for i in range(8):
            st.set_reg(f"x{i}", 30 + i)
        assert _arg_int(st, 0) == 30
        assert _arg_int(st, 7) == 37

    def test_aarch64_ninth_arg_at_sp_plus_0(self):
        """AArch64 9th arg (idx=8, stack_idx=0): shadow=0 → addr = sp+0."""
        st = _make_state("aarch64", 8, stack_pointer="sp")
        sp = 0x7FFF_F000
        st.set_reg("sp", sp)
        # No return address is pushed; the first stack arg is at sp exactly.
        st.store(sp, st.domain.const(0xFACE_CAFE_DEAD_BEEF, 8), 8)
        assert _arg_int(st, 8) == 0xFACE_CAFE_DEAD_BEEF

    def test_aarch64_tenth_arg_at_sp_plus_8(self):
        """AArch64 10th arg (idx=9, stack_idx=1): sp + 0 + 1*8 = sp+8."""
        st = _make_state("aarch64", 8, stack_pointer="sp")
        sp = 0x7FFF_F000
        st.set_reg("sp", sp)
        st.store(sp + 8, st.domain.const(0x1234_5678_9ABC_DEF0, 8), 8)
        assert _arg_int(st, 9) == 0x1234_5678_9ABC_DEF0

    def test_aarch64_no_off_by_one(self):
        """Confirm AArch64 starts at sp+0: first stack arg is at sp, not sp+8."""
        st = _make_state("aarch64", 8, stack_pointer="sp")
        sp = 0x7FFF_F000
        st.set_reg("sp", sp)
        # Place distinct sentinel values at sp and sp+8.
        st.store(sp, st.domain.const(0xAAAA, 8), 8)
        st.store(sp + 8, st.domain.const(0xBBBB, 8), 8)
        # 9th arg (stack_idx=0) must read from sp+0, not sp+8.
        assert _arg_int(st, 8) == 0xAAAA
        assert _arg_int(st, 9) == 0xBBBB

    # -- MIPS o32 (link-register + 16-byte save area) -----------------------

    def test_mips_o32_fifth_arg_at_sp_plus_16(self):
        """MIPS o32 5th arg (idx=4, stack_idx=0): shadow=16 → addr = $sp+16."""
        st = _make_state("mips32", 4, stack_pointer="$sp", platform_name="linux-mips")
        sp = 0x7FFF_F000
        st.set_reg("$sp", sp)
        # The 5th logical arg (first stack arg) lives at $sp + 16 (save area) + 0*4.
        st.store(sp + 16, st.domain.const(0xBEEF_CAFE, 4), 4)
        assert _arg_int(st, 4) == 0xBEEF_CAFE

    def test_mips_o32_sixth_arg_at_sp_plus_20(self):
        """MIPS o32 6th arg (idx=5, stack_idx=1): $sp + 16 + 1*4 = $sp+20."""
        st = _make_state("mips32", 4, stack_pointer="$sp", platform_name="linux-mips")
        sp = 0x7FFF_F000
        st.set_reg("$sp", sp)
        st.store(sp + 20, st.domain.const(0xDEAD_1234, 4), 4)
        assert _arg_int(st, 5) == 0xDEAD_1234


# ---------------------------------------------------------------------------
# Part 3 — register path is unchanged for idx < len(arg_regs)
# ---------------------------------------------------------------------------

class TestRegisterPathPreserved:
    """Register-passed args still come from registers, not the stack."""

    def test_x86_64_sysv_register_args_not_from_stack(self):
        """idx 0-5 read from rdi/rsi/rdx/rcx/r8/r9 regardless of stack."""
        st = _make_state("x86_64", 8, stack_pointer="rsp")
        sp = 0x7FFF_F000
        st.set_reg("rsp", sp)
        # Put recognizable values in registers.
        regs = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
        for i, reg in enumerate(regs):
            st.set_reg(reg, 0x1000 + i)
        # Put different values on the stack (these must not be returned for idx 0-5).
        for i in range(6):
            st.store(sp + i * 8, st.domain.const(0xDEAD_0000 + i, 8), 8)
        for idx in range(6):
            got = _arg_int(st, idx)
            assert got == 0x1000 + idx, (
                f"arg {idx}: expected register value {0x1000 + idx:#x}, "
                f"got {got:#x} (stack leaked into register arg path)"
            )

    def test_aarch64_register_args_not_from_stack(self):
        """AArch64 args 0-7 come from x0-x7, not the stack."""
        st = _make_state("aarch64", 8, stack_pointer="sp")
        sp = 0x7FFF_F000
        st.set_reg("sp", sp)
        for i in range(8):
            st.set_reg(f"x{i}", 0x2000 + i)
        # Stack sentinel.
        st.store(sp, st.domain.const(0xDEAD_BEEF, 8), 8)
        for idx in range(8):
            got = _arg_int(st, idx)
            assert got == 0x2000 + idx

    def test_cdecl_all_args_are_stack_no_registers(self):
        """cdecl with empty arg_regs: even arg0 comes from the stack."""
        st = _make_state("i386", 4, stack_pointer="esp", platform_name="linux-x86")
        sp = 0x7FFF_E000
        st.set_reg("esp", sp)
        st.store(sp + 0, st.domain.const(42, 4), 4)
        # eax holds a sentinel; _arg_int(0) must NOT return it.
        st.set_reg("eax", 99)
        assert _arg_int(st, 0) == 42

    def test_mips_o32_register_args_not_from_stack(self):
        """MIPS o32 args 0-3 come from $a0-$a3, not the stack."""
        st = _make_state("mips32", 4, stack_pointer="$sp", platform_name="linux-mips")
        sp = 0x7FFF_F000
        st.set_reg("$sp", sp)
        for i, reg in enumerate(("$a0", "$a1", "$a2", "$a3")):
            st.set_reg(reg, 0x3000 + i)
        # Stack sentinel at save area.
        st.store(sp + 16, st.domain.const(0xDEAD_BEEF, 4), 4)
        for idx in range(4):
            got = _arg_int(st, idx)
            assert got == 0x3000 + idx


# ---------------------------------------------------------------------------
# Part 4 — shadow_space values via resolve_call_abi (rung-3)
# ---------------------------------------------------------------------------

class TestShadowSpaceFromResolver:
    """resolve_call_abi assigns correct shadow_space and sp_reg per arch.

    Replaces the old TestRetaddrSlotsFromResolver — retaddr_slots is gone.
    The corrected model has shadow_space: 32 (win64), 16 (mips o32), 0 (all
    others including sysv x86_64, i386, aarch64, armv7, mips64).
    """

    def _state(self, arch_name: str, address_size: int, platform_name: str) -> State:
        return _make_state(arch_name, address_size, platform_name=platform_name)

    def test_x86_64_sysv_shadow_0(self):
        abi = resolve_call_abi(self._state("x86_64", 8, "linux-x86_64"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "rsp"

    def test_i386_shadow_0(self):
        abi = resolve_call_abi(self._state("i386", 4, "linux-x86"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "esp"

    def test_x86_shadow_0(self):
        abi = resolve_call_abi(self._state("x86", 4, "linux-x86"))
        assert abi.shadow_space == 0

    def test_aarch64_shadow_0(self):
        abi = resolve_call_abi(self._state("aarch64", 8, "linux-aarch64"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "sp"

    def test_arm64_shadow_0(self):
        abi = resolve_call_abi(self._state("arm64", 8, "linux-aarch64"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "sp"

    def test_armv7_shadow_0(self):
        abi = resolve_call_abi(self._state("armv7", 4, "linux-armv7"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "sp"

    def test_thumb2_shadow_0(self):
        abi = resolve_call_abi(self._state("thumb2", 4, "linux-armv7"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "sp"

    def test_mips32_shadow_16(self):
        """MIPS o32 has 16-byte argument save area (shadow_space=16)."""
        abi = resolve_call_abi(self._state("mips32", 4, "linux-mips"))
        assert abi.shadow_space == 16
        assert abi.sp_reg == "$sp"

    def test_mipsel32_shadow_16(self):
        """MIPS little-endian o32 also has shadow_space=16."""
        abi = resolve_call_abi(self._state("mipsel32", 4, "linux-mipsel"))
        assert abi.shadow_space == 16
        assert abi.sp_reg == "$sp"

    def test_mips64_shadow_0(self):
        """MIPS n64 has no fixed save area → shadow_space=0."""
        abi = resolve_call_abi(self._state("mips64", 8, "linux-mips64"))
        assert abi.shadow_space == 0
        assert abi.sp_reg == "$sp"

    def test_win64_shadow_32(self):
        """Win64 has 32-byte home/shadow space → shadow_space=32."""
        abi = resolve_call_abi(self._state("x86_64", 8, "windows-x86_64"))
        assert abi.shadow_space == 32
        assert abi.sp_reg == "rsp"
