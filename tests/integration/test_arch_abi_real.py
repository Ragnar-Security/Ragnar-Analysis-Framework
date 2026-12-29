"""BN-required integration tests for core.arch.resolve_call_abi.

Loads real fixture binaries and asserts that resolve_call_abi returns the
correct calling convention for each architecture/platform pair:

  - PE32+ (Windows x64)      → win64:    rcx,rdx,r8,r9 / rax / shadow=32
  - ELF x86-64 (Linux)       → sysv:     rdi,rsi,rdx,rcx,r8,r9 / rax / shadow=0
  - ELF i386 (Linux)         → cdecl:    () / eax / ptr=4  (stack-args path)
  - ELF ARMv7 (Linux)        → AAPCS:    r0-r3 / r0 / ptr=4
    (BN lifts gnueabihf ELFs as thumb2; arch.name=="thumb2")
  - ELF MIPS BE (Linux)      → o32:      $a0-$a3 / $v0 / ptr=4, endianness=big
    (the big-endian validation target; arch.name=="mips32")
  - ELF MIPSEL (Linux)       → o32:      $a0-$a3 / $v0 / ptr=4, endianness=little
    (arch.name=="mipsel32")
  - PE i386 (Windows)        → stdcall/cdecl: () / eax / ptr=4
  - ELF RISC-V 64 (Linux)    → RVG psABI: a0-a7 / a0 / ptr=8, endianness=little
    (arch.name=="rv64gc")
  - ELF PPC 32-bit BE (Linux) → SVR4 PPC: r3-r10 / r3 / ptr=4, endianness=big
    (arch.name=="ppc"; second BE family alongside MIPS)
  - ELF PPC64LE (Linux)      → SVR4:     r3-r10 / r3 / ptr=8, endianness=little
    (arch.name=="ppc64_le")
  - ELF PPC64 BE (Linux)     → SVR4:     r3-r10 / r3 / ptr=8, endianness=big
    (arch.name=="ppc64"; ELFv1 ABI; functions dot-prefixed by BN)

All cross-arch tests skip automatically when their fixture hasn't been built
or committed yet (see tests/fixtures/README.md for build instructions).
"""

from __future__ import annotations

import os

import pytest

binaryninja = pytest.importorskip("binaryninja")

from ragnar_analysis_framework.core.arch import endianness_of, resolve_call_abi  # noqa: E402
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402


_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)

# Existing x86-64 fixtures
_PE_HELLO = os.path.join(_FIXTURE_DIR, "pe-x86-64", "hello.exe")
_ELF_REGISTERS = os.path.join(_FIXTURE_DIR, "elf-x86-64", "sample_registers")

# Cross-arch fixtures (each test skips when its file is absent)
_ELF_I386_HELLO = os.path.join(_FIXTURE_DIR, "elf-i386", "hello")
_ELF_ARMV7_HELLO = os.path.join(_FIXTURE_DIR, "elf-armv7", "hello")
_ELF_MIPS_HELLO = os.path.join(_FIXTURE_DIR, "elf-mips", "hello")
_ELF_MIPSEL_HELLO = os.path.join(_FIXTURE_DIR, "elf-mipsel", "hello")
_PE_I386_HELLO = os.path.join(_FIXTURE_DIR, "pe-i386", "hello.exe")

# Big-endian ARMv7 (armeb cross-toolchain required — see
# tests/fixtures/sources/Makefile target `elf-armv7eb`).  Skips when absent.
_ELF_ARMV7EB_HELLO = os.path.join(_FIXTURE_DIR, "elf-armv7eb", "hello")

# RISC-V and PowerPC fixtures.  Each test skips when absent.
_ELF_RISCV64_HELLO = os.path.join(_FIXTURE_DIR, "elf-riscv64", "hello")
_ELF_PPC_HELLO = os.path.join(_FIXTURE_DIR, "elf-ppc", "hello")
_ELF_PPC64LE_HELLO = os.path.join(_FIXTURE_DIR, "elf-ppc64le", "hello")
_ELF_PPC64_HELLO = os.path.join(_FIXTURE_DIR, "elf-ppc64", "hello")


def _load(path: str):
    """Load `path` via `binaryninja.load`; caller is responsible for cleanup."""
    return binaryninja.load(path)


def _close(bv) -> None:
    """Best-effort bv.file.close()."""
    if bv is None:
        return
    file_obj = getattr(bv, "file", None)
    closer = getattr(file_obj, "close", None) if file_obj is not None else None
    if closer is None:
        return
    try:
        closer()
    except Exception:
        pass


def _make_state(bv) -> State:
    """Create a minimal concrete State from a BN BinaryView."""
    return State(bv=bv, domain=ConcreteDomain())


# ---------------------------------------------------------------------------
# PE x86-64 → win64
# ---------------------------------------------------------------------------

def test_pe_x86_64_win64():
    """hello.exe (Windows PE32+) resolves to win64 ABI."""
    if not os.path.exists(_PE_HELLO):
        pytest.skip(f"requires {_PE_HELLO} -- see tests/fixtures/README.md")

    bv = _load(_PE_HELLO)
    try:
        assert bv is not None, "BN failed to load hello.exe"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # win64 argument registers
        assert abi.arg_regs == ("rcx", "rdx", "r8", "r9"), (
            f"expected win64 arg regs, got {abi.arg_regs}"
        )
        # win64 return register
        assert abi.ret_reg == "rax", f"expected rax as ret_reg, got {abi.ret_reg}"
        # win64 shadow space
        assert abi.shadow_space == 32, (
            f"expected shadow_space=32 for win64, got {abi.shadow_space}"
        )
        # pointer size
        assert abi.ptr_size == 8, f"expected ptr_size=8, got {abi.ptr_size}"
        # endianness
        assert abi.endianness == "little"
    finally:
        _close(bv)


# ---------------------------------------------------------------------------
# ELF x86-64 → sysv
# ---------------------------------------------------------------------------

def test_elf_x86_64_sysv():
    """sample_registers (Linux ELF x86-64) resolves to sysv ABI."""
    if not os.path.exists(_ELF_REGISTERS):
        pytest.skip(f"requires {_ELF_REGISTERS} -- see tests/fixtures/README.md")

    bv = _load(_ELF_REGISTERS)
    try:
        assert bv is not None, "BN failed to load sample_registers"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # sysv argument registers
        assert abi.arg_regs == ("rdi", "rsi", "rdx", "rcx", "r8", "r9"), (
            f"expected sysv arg regs, got {abi.arg_regs}"
        )
        # sysv return register
        assert abi.ret_reg == "rax", f"expected rax as ret_reg, got {abi.ret_reg}"
        # no shadow space in sysv
        assert abi.shadow_space == 0, (
            f"expected shadow_space=0 for sysv, got {abi.shadow_space}"
        )
        # pointer size
        assert abi.ptr_size == 8, f"expected ptr_size=8, got {abi.ptr_size}"
        # endianness
        assert abi.endianness == "little"
    finally:
        _close(bv)


# ---------------------------------------------------------------------------
# Verify caching: two calls return the same object
# ---------------------------------------------------------------------------

def test_resolve_call_abi_caches_result():
    """Calling resolve_call_abi twice on the same state returns equal ABIs."""
    if not os.path.exists(_ELF_REGISTERS):
        pytest.skip(f"requires {_ELF_REGISTERS} -- see tests/fixtures/README.md")

    bv = _load(_ELF_REGISTERS)
    try:
        assert bv is not None
        st = _make_state(bv)
        abi1 = resolve_call_abi(st)
        abi2 = resolve_call_abi(st)
        assert abi1 == abi2
    finally:
        _close(bv)


# ---------------------------------------------------------------------------
# Cross-arch ABI assertions
# ---------------------------------------------------------------------------

def test_elf_i386_cdecl():
    """ELF i386 (Linux) resolves to cdecl: all args on the stack.

    BN reports arch.name == 'x86' for i686-linux-gnu-gcc output.
    cdecl passes no args in registers; int_arg_regs is empty.
    """
    if not os.path.exists(_ELF_I386_HELLO):
        pytest.skip(f"requires {_ELF_I386_HELLO} -- run: make -C tests/fixtures/sources elf-i386")

    bv = _load(_ELF_I386_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-i386/hello"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # cdecl: no register args (all args passed on the stack)
        assert abi.arg_regs == (), (
            f"cdecl expected empty arg_regs, got {abi.arg_regs}"
        )
        # i386 return register
        assert abi.ret_reg == "eax", f"expected eax as ret_reg, got {abi.ret_reg}"
        # stack pointer register
        assert abi.sp_reg == "esp", f"expected sp_reg='esp', got {abi.sp_reg}"
        # pointer size (32-bit)
        assert abi.ptr_size == 4, f"expected ptr_size=4 for i386, got {abi.ptr_size}"
        # little-endian
        assert abi.endianness == "little", (
            f"expected little endian for i386, got {abi.endianness}"
        )
        # no shadow space for cdecl
        assert abi.shadow_space == 0, (
            f"expected shadow_space=0 for cdecl, got {abi.shadow_space}"
        )
        # endianness_of() helper agrees
        assert endianness_of(st) == "little"
    finally:
        _close(bv)


def test_elf_armv7_aapcs():
    """ELF ARMv7 (Linux) resolves to AAPCS: r0-r3 as arg regs.

    gnueabihf binaries are lifted by BN as thumb2 (arch.name == 'thumb2').
    AAPCS passes the first four integer args in r0, r1, r2, r3.
    """
    if not os.path.exists(_ELF_ARMV7_HELLO):
        pytest.skip(
            f"requires {_ELF_ARMV7_HELLO} -- run: make -C tests/fixtures/sources elf-armv7"
        )

    bv = _load(_ELF_ARMV7_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-armv7/hello"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # AAPCS integer arg registers (BN lifts gnueabihf as thumb2)
        assert abi.arg_regs[:4] == ("r0", "r1", "r2", "r3"), (
            f"expected AAPCS r0-r3 arg regs, got {abi.arg_regs}"
        )
        # return register
        assert abi.ret_reg == "r0", f"expected r0 as ret_reg, got {abi.ret_reg}"
        # pointer size (32-bit ARM)
        assert abi.ptr_size == 4, f"expected ptr_size=4 for armv7, got {abi.ptr_size}"
        # little-endian (EABI LE)
        assert abi.endianness == "little", (
            f"expected little endian for armv7 EABI, got {abi.endianness}"
        )
        # endianness_of() helper agrees
        assert endianness_of(st) == "little"
    finally:
        _close(bv)


def test_elf_mips_be_o32():
    """ELF MIPS big-endian (Linux) resolves to o32: $a0-$a3 and endianness=big.

    This is the big-endian validation test: the real big-endian binary must cause
    endianness_of() to return 'big', confirming the endianness path through
    BN's arch.endianness is wired correctly all the way to the ABI resolver.

    BN reports arch.name == 'mips32', endianness == BigEndian.
    """
    if not os.path.exists(_ELF_MIPS_HELLO):
        pytest.skip(
            f"requires {_ELF_MIPS_HELLO} -- run: make -C tests/fixtures/sources elf-mips"
        )

    bv = _load(_ELF_MIPS_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-mips/hello"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # o32 integer arg registers
        assert abi.arg_regs == ("$a0", "$a1", "$a2", "$a3"), (
            f"expected o32 arg regs ($a0-$a3), got {abi.arg_regs}"
        )
        # o32 return register
        assert abi.ret_reg == "$v0", f"expected $v0 as ret_reg, got {abi.ret_reg}"
        # pointer size (32-bit MIPS)
        assert abi.ptr_size == 4, f"expected ptr_size=4 for mips32, got {abi.ptr_size}"
        # The key assertion: big-endian binary must yield endianness='big'
        assert abi.endianness == "big", (
            f"expected big endian for MIPS MSB ELF, got {abi.endianness}"
        )
        # endianness_of() helper must also return 'big'
        assert endianness_of(st) == "big", (
            f"endianness_of() expected 'big' for MIPS MSB ELF, "
            f"got {endianness_of(st)!r}"
        )
        # o32 reserves a 16-byte argument save area (shadow_space)
        assert abi.shadow_space == 16, (
            f"expected shadow_space=16 for MIPS o32, got {abi.shadow_space}"
        )
        # stack pointer
        assert abi.sp_reg == "$sp", f"expected sp_reg='$sp', got {abi.sp_reg}"
    finally:
        _close(bv)


def test_elf_mipsel_le_o32():
    """ELF MIPS little-endian (Linux) resolves to o32 with endianness=little.

    Confirms the complement of the big-endian assertion: mipsel32 is LE.
    BN reports arch.name == 'mipsel32'.
    """
    if not os.path.exists(_ELF_MIPSEL_HELLO):
        pytest.skip(
            f"requires {_ELF_MIPSEL_HELLO} -- run: make -C tests/fixtures/sources elf-mipsel"
        )

    bv = _load(_ELF_MIPSEL_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-mipsel/hello"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # o32 arg regs (same as BE MIPS)
        assert abi.arg_regs == ("$a0", "$a1", "$a2", "$a3"), (
            f"expected o32 arg regs ($a0-$a3), got {abi.arg_regs}"
        )
        # little-endian
        assert abi.endianness == "little", (
            f"expected little endian for mipsel32, got {abi.endianness}"
        )
        # endianness_of() helper agrees
        assert endianness_of(st) == "little"
        # pointer size
        assert abi.ptr_size == 4, f"expected ptr_size=4 for mipsel32, got {abi.ptr_size}"
    finally:
        _close(bv)


def test_elf_armv7eb_big_endian():
    """ELF ARMv7 big-endian resolves to big endianness and AAPCS arg regs.

    BN's actual ``arch.name`` and calling convention regs are read from the
    binary and asserted as-found (not forced to a specific string), because
    BN may report ``armv7eb``, ``thumb2eb``, or similar.  The critical
    invariant is that ``endianness_of(state) == 'big'``.

    This test skips automatically when the fixture hasn't been built.
    The build requires a dedicated armeb cross-toolchain; see
    ``tests/fixtures/sources/Makefile`` target ``elf-armv7eb`` for details.
    """
    if not os.path.exists(_ELF_ARMV7EB_HELLO):
        pytest.skip(
            f"requires {_ELF_ARMV7EB_HELLO} -- run: make -C tests/fixtures/sources elf-armv7eb\n"
            "  (needs a dedicated armeb cross-toolchain; Debian gcc-arm-linux-gnueabi is LE-only)"
        )

    bv = _load(_ELF_ARMV7EB_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-armv7eb/hello"
        st = _make_state(bv)

        # Read BN's actual arch name — may be 'armv7eb', 'thumb2eb', or similar.
        actual_arch_name = bv.arch.name if bv.arch else "<no arch>"

        # THE key assertion: big-endian binary must yield endianness='big'.
        assert endianness_of(st) == "big", (
            f"expected big endian for armv7eb ELF (arch={actual_arch_name!r}), "
            f"got {endianness_of(st)!r}"
        )

        abi = resolve_call_abi(st)

        # Endianness via ABI resolver agrees.
        assert abi.endianness == "big", (
            f"resolve_call_abi().endianness expected 'big', got {abi.endianness!r}"
        )

        # Pointer size: 32-bit ARM.
        assert abi.ptr_size == 4, (
            f"expected ptr_size=4 for 32-bit ARM, got {abi.ptr_size}"
        )

        # Arg regs: BN's AAPCS CC for armv7eb should expose r0-r3.
        # Assert the BN-reported values (not forced), so the test self-documents
        # what BN actually says about this architecture.
        assert len(abi.arg_regs) >= 4 or abi.arg_regs == (), (
            f"unexpected arg_regs={abi.arg_regs} for armv7eb "
            f"(arch={actual_arch_name!r})"
        )
        if abi.arg_regs:
            # When BN exposes arg regs, they should follow AAPCS (r0 first).
            assert abi.arg_regs[0] in ("r0",), (
                f"expected first arg reg to be r0 for AAPCS (armv7eb), "
                f"got {abi.arg_regs[0]!r}"
            )
    finally:
        _close(bv)


def test_pe_i386_cdecl():
    """PE i386 (Windows) resolves to cdecl/stdcall: no register args.

    BN reports arch.name == 'x86', platform contains 'windows'.
    Windows i386 C ABI passes no args in registers (cdecl/stdcall).
    """
    if not os.path.exists(_PE_I386_HELLO):
        pytest.skip(
            f"requires {_PE_I386_HELLO} -- run: make -C tests/fixtures/sources pe-i386"
        )

    bv = _load(_PE_I386_HELLO)
    try:
        assert bv is not None, "BN failed to load pe-i386/hello.exe"
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # cdecl/stdcall: no register args
        assert abi.arg_regs == (), (
            f"expected empty arg_regs for Windows i386, got {abi.arg_regs}"
        )
        # return register
        assert abi.ret_reg == "eax", f"expected eax as ret_reg, got {abi.ret_reg}"
        # stack pointer
        assert abi.sp_reg == "esp", f"expected sp_reg='esp', got {abi.sp_reg}"
        # pointer size (32-bit)
        assert abi.ptr_size == 4, f"expected ptr_size=4 for pe-i386, got {abi.ptr_size}"
        # little-endian
        assert abi.endianness == "little", (
            f"expected little endian for pe-i386, got {abi.endianness}"
        )
        # no shadow space for cdecl
        assert abi.shadow_space == 0, (
            f"expected shadow_space=0 for Windows cdecl, got {abi.shadow_space}"
        )
        # endianness_of() helper agrees
        assert endianness_of(st) == "little"
    finally:
        _close(bv)


# ---------------------------------------------------------------------------
# RISC-V and PowerPC ABI assertions (RISC-V 64, PowerPC 32 BE, PPC64LE, PPC64 BE)
# ---------------------------------------------------------------------------

def test_elf_riscv64_abi():
    """ELF RISC-V 64-bit (Linux) resolves to RVG psABI: a0-a7 arg regs.

    BN reports arch.name == 'rv64gc', endianness == LittleEndian (0).
    RISC-V psABI (riscv-non-isa/riscv-elf-psabi-doc §3): a0-a7 for integer
    args, a0 for return, sp for stack pointer, ptr_size=8.
    Verified against a live BN 5.3 load.
    """
    if not os.path.exists(_ELF_RISCV64_HELLO):
        pytest.skip(
            f"requires {_ELF_RISCV64_HELLO} -- "
            "run: make -C tests/fixtures/sources elf-riscv64"
        )

    bv = _load(_ELF_RISCV64_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-riscv64/hello"
        # Sanity-check BN arch name (fail fast with a clear message).
        actual_arch = bv.arch.name if bv.arch else "<no arch>"
        assert actual_arch == "rv64gc", (
            f"expected arch.name='rv64gc' for RISC-V 64 ELF, got {actual_arch!r}"
        )
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # RVG psABI integer arg registers (BN: a0-a7 for rv64gc).
        assert abi.arg_regs[:4] == ("a0", "a1", "a2", "a3"), (
            f"expected RISC-V a0-a3 as first four arg regs, got {abi.arg_regs}"
        )
        # Return register: a0.
        assert abi.ret_reg == "a0", f"expected a0 as ret_reg, got {abi.ret_reg}"
        # Stack pointer: sp.
        assert abi.sp_reg == "sp", f"expected sp_reg='sp', got {abi.sp_reg}"
        # Pointer size: 64-bit.
        assert abi.ptr_size == 8, f"expected ptr_size=8 for rv64gc, got {abi.ptr_size}"
        # RISC-V is always little-endian.
        assert abi.endianness == "little", (
            f"expected little endian for rv64gc, got {abi.endianness}"
        )
        # endianness_of() helper agrees.
        assert endianness_of(st) == "little"
        # No shadow space for RISC-V psABI.
        assert abi.shadow_space == 0, (
            f"expected shadow_space=0 for rv64gc psABI, got {abi.shadow_space}"
        )
    finally:
        _close(bv)


def test_elf_ppc_be_svr4():
    """ELF PowerPC 32-bit big-endian (Linux) resolves to SVR4 PPC ABI.

    BN reports arch.name == 'ppc', endianness == BigEndian (1).
    PPC 32-bit EABI (SVR4 supplement): r3-r10 for integer args, r3 for
    return, r1 for stack pointer, ptr_size=4.

    This is the **second big-endian family** (alongside elf-mips) for
    endianness-path validation: a real 32-bit MSB PowerPC ELF must cause
    endianness_of() to return 'big', proving the BE path is wired correctly
    for a non-MIPS ISA.
    Verified against a live BN 5.3 load.
    """
    if not os.path.exists(_ELF_PPC_HELLO):
        pytest.skip(
            f"requires {_ELF_PPC_HELLO} -- "
            "run: make -C tests/fixtures/sources elf-ppc"
        )

    bv = _load(_ELF_PPC_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-ppc/hello"
        actual_arch = bv.arch.name if bv.arch else "<no arch>"
        assert actual_arch == "ppc", (
            f"expected arch.name='ppc' for PowerPC 32-bit ELF, got {actual_arch!r}"
        )
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # SVR4 PPC 32-bit integer arg registers: r3-r10.
        assert abi.arg_regs[:4] == ("r3", "r4", "r5", "r6"), (
            f"expected SVR4 PPC r3-r6 as first four arg regs, got {abi.arg_regs}"
        )
        # Return register: r3.
        assert abi.ret_reg == "r3", f"expected r3 as ret_reg, got {abi.ret_reg}"
        # Pointer size: 32-bit.
        assert abi.ptr_size == 4, f"expected ptr_size=4 for ppc, got {abi.ptr_size}"
        # Big-endian PowerPC binary must yield endianness='big'.
        assert abi.endianness == "big", (
            f"expected big endian for PowerPC 32 MSB ELF, "
            f"got {abi.endianness}"
        )
        # endianness_of() helper must also return 'big'.
        assert endianness_of(st) == "big", (
            f"endianness_of() expected 'big' for PowerPC 32 MSB ELF, "
            f"got {endianness_of(st)!r}"
        )
    finally:
        _close(bv)


def test_elf_ppc64le_svr4():
    """ELF PowerPC 64-bit little-endian (Linux) resolves to SVR4 ELFv2 ABI.

    BN reports arch.name == 'ppc64_le', endianness == LittleEndian (0).
    OpenPOWER ELFv2 ABI: r3-r10 for integer args, r3 for return, r1 for SP,
    ptr_size=8, little-endian.
    Verified against a live BN 5.3 load.
    """
    if not os.path.exists(_ELF_PPC64LE_HELLO):
        pytest.skip(
            f"requires {_ELF_PPC64LE_HELLO} -- "
            "run: make -C tests/fixtures/sources elf-ppc64le"
        )

    bv = _load(_ELF_PPC64LE_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-ppc64le/hello"
        actual_arch = bv.arch.name if bv.arch else "<no arch>"
        assert actual_arch == "ppc64_le", (
            f"expected arch.name='ppc64_le' for PPC64LE ELF, got {actual_arch!r}"
        )
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # SVR4 ELFv2 integer arg registers: r3-r10.
        assert abi.arg_regs[:4] == ("r3", "r4", "r5", "r6"), (
            f"expected SVR4 ELFv2 r3-r6 as first four arg regs, got {abi.arg_regs}"
        )
        # Return register: r3.
        assert abi.ret_reg == "r3", f"expected r3 as ret_reg, got {abi.ret_reg}"
        # Pointer size: 64-bit.
        assert abi.ptr_size == 8, f"expected ptr_size=8 for ppc64_le, got {abi.ptr_size}"
        # Little-endian.
        assert abi.endianness == "little", (
            f"expected little endian for ppc64_le, got {abi.endianness}"
        )
        # endianness_of() helper agrees.
        assert endianness_of(st) == "little"
    finally:
        _close(bv)


def test_elf_ppc64_be_svr4():
    """ELF PowerPC 64-bit big-endian (Linux, ELFv1) resolves to SVR4 PPC64 ABI.

    BN reports arch.name == 'ppc64', endianness == BigEndian (1).
    ELFv1 ABI: BN names entry-point functions with a leading dot (.main,
    .frame_dummy, etc.); the platform CC is still SVR4 with r3-r10/r3.
    ptr_size=8, big-endian.
    Verified against a live BN 5.3 load.
    """
    if not os.path.exists(_ELF_PPC64_HELLO):
        pytest.skip(
            f"requires {_ELF_PPC64_HELLO} -- "
            "run: make -C tests/fixtures/sources elf-ppc64"
        )

    bv = _load(_ELF_PPC64_HELLO)
    try:
        assert bv is not None, "BN failed to load elf-ppc64/hello"
        actual_arch = bv.arch.name if bv.arch else "<no arch>"
        assert actual_arch == "ppc64", (
            f"expected arch.name='ppc64' for PPC64 BE ELF, got {actual_arch!r}"
        )
        st = _make_state(bv)
        abi = resolve_call_abi(st)

        # SVR4 ELFv1 integer arg registers: r3-r10 (same as LE and 32-bit).
        assert abi.arg_regs[:4] == ("r3", "r4", "r5", "r6"), (
            f"expected SVR4 ELFv1 r3-r6 as first four arg regs, got {abi.arg_regs}"
        )
        # Return register: r3.
        assert abi.ret_reg == "r3", f"expected r3 as ret_reg, got {abi.ret_reg}"
        # Pointer size: 64-bit.
        assert abi.ptr_size == 8, f"expected ptr_size=8 for ppc64, got {abi.ptr_size}"
        # Big-endian.
        assert abi.endianness == "big", (
            f"expected big endian for ppc64 BE ELF, got {abi.endianness}"
        )
        # endianness_of() helper agrees.
        assert endianness_of(st) == "big"
    finally:
        _close(bv)
