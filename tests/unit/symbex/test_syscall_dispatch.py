"""BN-less unit tests for raw syscall dispatch (Item 1) and copy_cell (Item 2).

Item 1 — LLIL_SYSCALL / MLIL_SYSCALL dispatch:
- visit_llil_syscall routes a fake SYSCALL instruction through dispatch_syscall.
- read syscall (nr=0 on x86-64) routes to SimReadPosix (posix-seeded path).
- write syscall (nr=1 on x86-64) routes to SimWritePosix.
- exit syscall (nr=60 on x86-64) sets state.globals["_exited"] and returns
  StepResult(is_return=True).
- Unknown syscall number → StepResult() (fall through, no crash).
- Symbolic syscall number → StepResult() (fall through, no crash).
- aarch64 read syscall (nr=63) dispatched correctly.
- MLIL: same set as LLIL (visit_mlil_syscall delegates to dispatch_syscall).

Item 2 — PagedSymbolicMemory.copy_cell / double-Extract avoidance:
- copy_cell moves a concrete int byte unchanged.
- copy_cell moves a symbolic 1-byte cell WITHOUT re-wrapping in Extract.
- The copied symbolic cell is constraint-equivalent to the original (UNSAT on !=).
- Verifies the copied cell is NOT a nested Extract — i.e. it's the raw slice,
  not Extract(7,0, Extract(7,0, bvs)).
- SimReadPosix._fill_from_posix_or_mem uses copy_cell: the cells placed at the
  buf address have the same expr as the original stdin cells (no double-Extract).

No ``binaryninja`` import anywhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
from ragnar_analysis_framework.symbex.simos import (
    CallingConvention,
    SimReadPosix,
    build_registry,
    dispatch_syscall,
    seed_symbolic_stdin,
)
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------

def _bv(arch_name: str = "x86_64") -> SimpleNamespace:
    """Minimal fake BinaryView."""
    return SimpleNamespace(arch=SimpleNamespace(name=arch_name, regs={}))


def _concrete_state(arch_name: str = "x86_64") -> State:
    return State(bv=_bv(arch_name), domain=ConcreteDomain())


def _op(name: str) -> SimpleNamespace:
    """Fake IL operation object."""
    return SimpleNamespace(name=name)


def _make_syscall_inst(op_name: str) -> SimpleNamespace:
    """Fake LLIL_SYSCALL / MLIL_SYSCALL instruction (no fields needed)."""
    return SimpleNamespace(operation=_op(op_name))


def _fake_callee(name: str) -> SimpleNamespace:
    symbol = SimpleNamespace(short_name=name)
    return SimpleNamespace(name=name, symbol=symbol)


# ---------------------------------------------------------------------------
# CallingConvention — syscall-specific attributes
# ---------------------------------------------------------------------------

class TestCallingConventionSyscall:
    """Verify syscall ABI attributes are populated on CallingConvention."""

    def test_x86_64_syscall_nr_reg(self):
        cc = CallingConvention("x86_64")
        assert cc.syscall_nr_reg == "rax"

    def test_x86_64_syscall_arg_regs(self):
        cc = CallingConvention("x86_64")
        # Linux x86-64 syscall ABI: rdi, rsi, rdx, r10, r8, r9
        assert cc.syscall_arg_regs[0] == "rdi"
        assert cc.syscall_arg_regs[1] == "rsi"
        assert cc.syscall_arg_regs[2] == "rdx"

    def test_x86_64_syscall_ret_reg(self):
        cc = CallingConvention("x86_64")
        assert cc.syscall_ret_reg == "rax"

    def test_aarch64_syscall_nr_reg(self):
        cc = CallingConvention("aarch64")
        assert cc.syscall_nr_reg == "x8"

    def test_aarch64_syscall_arg_regs(self):
        cc = CallingConvention("aarch64")
        assert cc.syscall_arg_regs[:3] == ("x0", "x1", "x2")

    def test_aarch64_syscall_ret_reg(self):
        cc = CallingConvention("aarch64")
        assert cc.syscall_ret_reg == "x0"

    def test_unknown_arch_no_syscall_nr_reg(self):
        # Use a genuinely-unknown arch name (not one in any of our tables).
        # Previously used "mips" which is now a known arch (o32 table).
        cc = CallingConvention("powerpc")  # not in any table — remains unknown
        assert cc.syscall_nr_reg is None
        assert cc.syscall_arg_regs == ()
        assert cc.syscall_ret_reg is None


# ---------------------------------------------------------------------------
# dispatch_syscall — direct unit tests
# ---------------------------------------------------------------------------

class TestDispatchSyscall:
    """Tests for dispatch_syscall() with a build_registry() registry."""

    def _setup_x86_read(self, buf_addr: int = 0x5000, count: int = 4):
        """Return state + registry wired for a read(0, buf, count) syscall."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        # nr = 0 (read) in rax
        state.set_reg("rax", 0)
        # fd=0 in rdi, buf in rsi, count in rdx
        state.set_reg("rdi", 0)
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", count)
        return state, reg

    def test_read_syscall_routes_to_simread_posix(self):
        """nr=0 on x86-64 dispatches via SimReadPosix (posix-seeded path)."""
        state, reg = self._setup_x86_read(buf_addr=0x5000, count=4)
        state.posix.feed(0, b"WXYZ")
        handled = dispatch_syscall(state, reg)
        assert handled
        # SimReadPosix should have written WXYZ into buf.
        assert state.memory.get(0x5000) == ord("W")
        assert state.memory.get(0x5001) == ord("X")
        assert state.memory.get(0x5002) == ord("Y")
        assert state.memory.get(0x5003) == ord("Z")

    def test_read_syscall_return_value_in_rax(self):
        """SimReadPosix writes the count into rax (syscall return reg)."""
        state, reg = self._setup_x86_read(buf_addr=0x6000, count=3)
        state.posix.feed(0, b"ABC")
        dispatch_syscall(state, reg)
        # After dispatch, rax should be 3 (bytes read).
        rax = state.regs.get("rax")
        assert rax == 3

    def test_write_syscall_routes_to_simwrite_posix(self):
        """nr=1 on x86-64 dispatches via SimWritePosix."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        buf_addr = 0x7000
        data = b"hello"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("rax", 1)   # write
        state.set_reg("rdi", 1)   # fd=1 (stdout)
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", len(data))
        handled = dispatch_syscall(state, reg)
        assert handled
        assert state.posix.dumps(1) == b"hello"

    def test_exit_syscall_sets_exited_flag(self):
        """nr=60 on x86-64 sets state.globals['_exited']=True."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        state.set_reg("rax", 60)  # exit
        state.set_reg("rdi", 0)   # status=0
        handled = dispatch_syscall(state, reg)
        assert handled
        assert state.globals.get("_exited") is True

    def test_exit_group_syscall_sets_exited_flag(self):
        """nr=231 on x86-64 (exit_group) also sets exited."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        state.set_reg("rax", 231)  # exit_group
        state.set_reg("rdi", 42)   # status=42
        handled = dispatch_syscall(state, reg)
        assert handled
        assert state.globals.get("_exited") is True
        assert state.globals.get("_exit_status") == 42

    def test_unknown_syscall_nr_returns_false(self):
        """Unknown syscall number → dispatch_syscall returns False (no crash)."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        state.set_reg("rax", 9999)  # not in table
        handled = dispatch_syscall(state, reg)
        assert not handled

    def test_unknown_arch_returns_false(self):
        """Unrecognised arch (powerpc) → dispatch_syscall returns False (no crash)."""
        state = _concrete_state("powerpc")  # not in any table — no syscall_nr_reg
        reg = build_registry()
        handled = dispatch_syscall(state, reg)
        assert not handled

    def test_aarch64_read_syscall(self):
        """nr=63 on aarch64 dispatches to read (Linux aarch64 ABI)."""
        state = _concrete_state("aarch64")
        reg = build_registry()
        buf_addr = 0x8000
        state.set_reg("x8", 63)    # syscall nr (read)
        state.set_reg("x0", 0)     # fd=0
        state.set_reg("x1", buf_addr)
        state.set_reg("x2", 3)     # count=3
        state.posix.feed(0, b"aaa")
        handled = dispatch_syscall(state, reg)
        assert handled
        # Return value in x0 (syscall ret reg for aarch64).
        assert state.regs.get("x0") == 3

    def test_symbolic_syscall_nr_returns_false(self):
        """Symbolic rax (try_concretize returns None) → returns False, no crash."""
        # Use SymbolicDomain if z3 is available, else skip.
        z3_mod = pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain, SymbolicValue
        state = State(bv=_bv("x86_64"), domain=SymbolicDomain())
        reg = build_registry()
        # Store a genuinely-symbolic value in rax.
        sym_nr = SymbolicValue(expr=z3_mod.BitVec("syscall_nr", 64), size=8)
        state.set_reg("rax", sym_nr)
        handled = dispatch_syscall(state, reg)
        assert not handled

    # ------------------------------------------------------------------
    # i386 (int 0x80 ABI) dispatch
    # ------------------------------------------------------------------

    def test_i386_write_syscall_routes_to_simwrite_posix(self):
        """i386 write syscall (nr=4 in eax, int 0x80 ABI) routes via SimWritePosix.

        i386 Linux syscall ABI:
          - nr in eax  (write = 4 on int 0x80 — NOT 1 as on x86-64)
          - fd  in ebx (arg0)
          - buf in ecx (arg1)
          - len in edx (arg2)
          - ret in eax

        Source: arch/x86/entry/syscalls/syscall_32.tbl
        """
        state = _concrete_state("x86")   # BN arch name for i386 Linux
        reg = build_registry()
        buf_addr = 0x8000
        data = b"i386"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("eax", 4)           # write = 4 on i386 (NOT 1)
        state.set_reg("ebx", 1)           # fd=1 (stdout)
        state.set_reg("ecx", buf_addr)    # buf
        state.set_reg("edx", len(data))   # count
        handled = dispatch_syscall(state, reg)
        assert handled, "i386 write syscall (nr=4) should be handled"
        assert state.posix.dumps(1) == b"i386"

    def test_i386_dispatch_is_pure_no_scratch_left_on_stack(self):
        """The i386 stack-ABI arg bridge must leave NO scratch bytes behind.

        dispatch_syscall stages the syscall args onto a fake stack frame so the
        cdecl SimProcedure can read them; that staging runs mid-path, so it must
        fully restore the stack cells (and SP) afterwards. Snapshot memory + esp
        before and after and assert byte-for-byte equality.
        """
        state = _concrete_state("x86")
        reg = build_registry()
        buf_addr = 0x8000
        for i, b in enumerate(b"pure"):
            state.memory[buf_addr + i] = b
        state.set_reg("esp", 0x7FFF_0000)  # a concrete live SP
        state.set_reg("eax", 4)            # write
        state.set_reg("ebx", 1)
        state.set_reg("ecx", buf_addr)
        state.set_reg("edx", 4)
        mem_before = dict(state.memory.items())
        esp_before = state.get_reg("esp")
        assert dispatch_syscall(state, reg)
        assert state.get_reg("esp") == esp_before, "esp must be restored"
        assert dict(state.memory.items()) == mem_before, (
            "stack staging must be fully rolled back — no scratch cells left"
        )

    def test_i386_exit_syscall_sets_exited_flag(self):
        """i386 exit syscall (nr=1 in eax, status in ebx) sets _exited=True.

        i386 Linux: exit=1 (not 60 as on x86-64), status in ebx.
        """
        state = _concrete_state("x86")
        reg = build_registry()
        state.set_reg("eax", 1)   # exit = 1 on i386 (NOT 60)
        state.set_reg("ebx", 0)   # status=0
        handled = dispatch_syscall(state, reg)
        assert handled, "i386 exit syscall (nr=1) should be handled"
        assert state.globals.get("_exited") is True

    def test_i386_nr1_is_not_write_regression(self):
        """Regression: i386 nr=1 is exit, NOT write (the x86-64 ABI confusion).

        This is the canonical ABI-divergence test: i386 nr=1 → exit, but
        x86-64 nr=1 → write.  If the i386 table were accidentally aliased
        to the x86-64 table, this test would fire.
        """
        state = _concrete_state("x86")
        reg = build_registry()
        state.set_reg("eax", 1)   # nr=1: exit on i386, write on x86-64
        state.set_reg("ebx", 0)   # status arg
        handled = dispatch_syscall(state, reg)
        assert handled
        # Must have set _exited (exit semantics), NOT written to posix (write semantics).
        assert state.globals.get("_exited") is True
        # No bytes should have been written to posix fd 1.
        assert state.posix.dumps(1) == b""

    def test_i386_read_syscall_routes(self):
        """i386 read syscall (nr=3) routes to SimReadPosix."""
        state = _concrete_state("x86")
        reg = build_registry()
        buf_addr = 0x9000
        state.posix.feed(0, b"ABCD")
        state.set_reg("eax", 3)           # read = 3 on i386
        state.set_reg("ebx", 0)           # fd=0
        state.set_reg("ecx", buf_addr)    # buf
        state.set_reg("edx", 4)           # count
        handled = dispatch_syscall(state, reg)
        assert handled, "i386 read syscall (nr=3) should be handled"
        assert state.memory.get(buf_addr) == ord("A")
        assert state.memory.get(buf_addr + 1) == ord("B")

    # ------------------------------------------------------------------
    # MIPS32 (o32 ABI) dispatch
    # ------------------------------------------------------------------

    def test_mips32_write_syscall_routes_to_simwrite_posix(self):
        """MIPS32 write syscall (nr=4004 in $v0, o32 ABI) routes via SimWritePosix.

        MIPS o32 Linux syscall ABI:
          - nr in $v0  (write = 4004; __NR_Linux=4000 base)
          - fd  in $a0 (arg0)
          - buf in $a1 (arg1)
          - len in $a2 (arg2)
          - ret in $v0

        Source: arch/mips/kernel/syscalls/syscall_o32.tbl
        """
        state = _concrete_state("mips32")   # BN arch name for MIPS big-endian 32-bit
        reg = build_registry()
        buf_addr = 0xA000
        data = b"mips"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("$v0", 4004)        # write = 4004 on MIPS o32
        state.set_reg("$a0", 1)           # fd=1 (stdout)
        state.set_reg("$a1", buf_addr)    # buf
        state.set_reg("$a2", len(data))   # count
        handled = dispatch_syscall(state, reg)
        assert handled, "MIPS32 write syscall (nr=4004) should be handled"
        assert state.posix.dumps(1) == b"mips"

    def test_mips32_exit_syscall_sets_exited_flag(self):
        """MIPS32 exit syscall (nr=4001 in $v0, status in $a0)."""
        state = _concrete_state("mips32")
        reg = build_registry()
        state.set_reg("$v0", 4001)   # exit = 4001 on MIPS o32
        state.set_reg("$a0", 0)      # status=0
        handled = dispatch_syscall(state, reg)
        assert handled, "MIPS32 exit syscall (nr=4001) should be handled"
        assert state.globals.get("_exited") is True

    def test_mips32_read_syscall_routes(self):
        """MIPS32 read syscall (nr=4003) routes to SimReadPosix."""
        state = _concrete_state("mips32")
        reg = build_registry()
        buf_addr = 0xB000
        state.posix.feed(0, b"MIPS")
        state.set_reg("$v0", 4003)        # read = 4003 on MIPS o32
        state.set_reg("$a0", 0)           # fd=0
        state.set_reg("$a1", buf_addr)    # buf
        state.set_reg("$a2", 4)           # count
        handled = dispatch_syscall(state, reg)
        assert handled, "MIPS32 read syscall (nr=4003) should be handled"
        assert state.memory.get(buf_addr) == ord("M")
        assert state.memory.get(buf_addr + 1) == ord("I")

    def test_mips32_o32_nr_not_confused_with_n64(self):
        """MIPS32 o32 nr=5000 is not in the o32 table (that's n64 read).

        Regression: the MIPS32 (o32) arch MUST use the 4000-based o32 table,
        NOT the n64 5000-based table.  If mips32 were wired to the n64 table,
        nr=4003 (o32 read) would be unrecognized and nr=5000 (n64 read) would
        incorrectly route on a 32-bit MIPS binary.
        """
        state = _concrete_state("mips32")
        reg = build_registry()
        # nr=5000 is n64 read — should NOT be recognized on mips32 (o32).
        state.set_reg("$v0", 5000)
        state.set_reg("$a0", 0)
        state.set_reg("$a1", 0xC000)
        state.set_reg("$a2", 4)
        handled = dispatch_syscall(state, reg)
        assert not handled, (
            "mips32 (o32) should NOT recognize nr=5000 (that's n64 read); "
            "o32 read is 4003"
        )

    # ------------------------------------------------------------------
    # MIPS n64 dispatch (mipsel64 / cavium-mips64)
    # ------------------------------------------------------------------

    def test_n64_mipsel64_read_routes(self):
        """mipsel64 read syscall (nr=5000 in $v0, n64 ABI) routes to SimReadPosix."""
        state = _concrete_state("mipsel64")
        reg = build_registry()
        buf_addr = 0xD000
        state.posix.feed(0, b"N64R")
        state.set_reg("$v0", 5000)        # read = 5000 on MIPS n64
        state.set_reg("$a0", 0)           # fd=0
        state.set_reg("$a1", buf_addr)    # buf
        state.set_reg("$a2", 4)           # count
        handled = dispatch_syscall(state, reg)
        assert handled, "mipsel64 read syscall (nr=5000) should be handled"
        assert state.memory.get(buf_addr) == ord("N")

    def test_n64_cavium_mips64_write_routes(self):
        """cavium-mips64 write syscall (nr=5001 in $v0) routes via SimWritePosix."""
        state = _concrete_state("cavium-mips64")
        reg = build_registry()
        buf_addr = 0xE000
        for i, b in enumerate(b"oct8"):
            state.memory[buf_addr + i] = b
        state.set_reg("$v0", 5001)        # write = 5001 on MIPS n64
        state.set_reg("$a0", 1)           # fd=1
        state.set_reg("$a1", buf_addr)
        state.set_reg("$a2", 4)
        handled = dispatch_syscall(state, reg)
        assert handled, "cavium-mips64 write syscall (nr=5001) should be handled"
        assert state.posix.dumps(1) == b"oct8"

    def test_n64_nr4003_is_not_o32_read_regression(self):
        """n64 nr=4003 (o32 read) must NOT route on a 64-bit MIPS target."""
        state = _concrete_state("mips64")
        reg = build_registry()
        state.set_reg("$v0", 4003)   # o32 read number — not valid on n64
        state.set_reg("$a0", 0)
        state.set_reg("$a1", 0xF000)
        state.set_reg("$a2", 4)
        assert not dispatch_syscall(state, reg), (
            "mips64 (n64) must not recognize the o32 number 4003"
        )

    # ------------------------------------------------------------------
    # RISC-V 64 (rv64gc) dispatch
    # ------------------------------------------------------------------

    def test_riscv64_write_syscall_routes_to_simwrite_posix(self):
        """rv64gc write syscall (nr=64 in a7, asm-generic ABI) routes via SimWritePosix.

        RISC-V Linux syscall ABI:
          - nr  in a7  (write = 64 — asm-generic ABI, same as aarch64)
          - fd  in a0  (arg0)
          - buf in a1  (arg1)
          - len in a2  (arg2)
          - ret in a0

        Source: include/uapi/asm-generic/unistd.h
        """
        state = _concrete_state("rv64gc")
        reg = build_registry()
        buf_addr = 0xC000
        data = b"riscv"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("a7", 64)           # write = 64 on RISC-V (asm-generic)
        state.set_reg("a0", 1)            # fd=1 (stdout)
        state.set_reg("a1", buf_addr)     # buf
        state.set_reg("a2", len(data))    # count
        handled = dispatch_syscall(state, reg)
        assert handled, "rv64gc write syscall (nr=64) should be handled"
        assert state.posix.dumps(1) == b"riscv"

    def test_riscv64_read_syscall_routes(self):
        """rv64gc read syscall (nr=63 in a7) routes to SimReadPosix."""
        state = _concrete_state("rv64gc")
        reg = build_registry()
        buf_addr = 0xD000
        state.posix.feed(0, b"RVRD")
        state.set_reg("a7", 63)           # read = 63 on RISC-V
        state.set_reg("a0", 0)            # fd=0
        state.set_reg("a1", buf_addr)     # buf
        state.set_reg("a2", 4)            # count
        handled = dispatch_syscall(state, reg)
        assert handled, "rv64gc read syscall (nr=63) should be handled"
        assert state.memory.get(buf_addr) == ord("R")
        assert state.memory.get(buf_addr + 1) == ord("V")

    def test_riscv64_exit_syscall_sets_exited_flag(self):
        """rv64gc exit syscall (nr=93 in a7) sets _exited=True."""
        state = _concrete_state("rv64gc")
        reg = build_registry()
        state.set_reg("a7", 93)   # exit = 93 on RISC-V (asm-generic)
        state.set_reg("a0", 0)    # status=0
        handled = dispatch_syscall(state, reg)
        assert handled, "rv64gc exit syscall (nr=93) should be handled"
        assert state.globals.get("_exited") is True

    def test_riscv64_write_nr_not_x86_64_write_nr(self):
        """Regression: rv64gc write=64 is NOT 1 (the x86-64 number).

        A rv64gc binary dispatching write=64 must route correctly; if the
        table were aliased to x86-64 numbers, nr=64 would be unrecognized.
        """
        state = _concrete_state("rv64gc")
        reg = build_registry()
        buf_addr = 0xE000
        state.memory[buf_addr] = ord("X")
        state.set_reg("a7", 1)     # nr=1: write on x86-64, NOT on riscv
        state.set_reg("a0", 1)
        state.set_reg("a1", buf_addr)
        state.set_reg("a2", 1)
        # nr=1 is not in the RISC-V asm-generic table → should NOT be handled.
        handled = dispatch_syscall(state, reg)
        assert not handled, (
            "rv64gc nr=1 should NOT be recognized (write on rv64gc is 64, not 1)"
        )

    # ------------------------------------------------------------------
    # PowerPC (ppc) dispatch
    # ------------------------------------------------------------------

    def test_ppc_write_syscall_routes_to_simwrite_posix(self):
        """ppc write syscall (nr=4 in r0, Linux PowerPC ABI) routes via SimWritePosix.

        PowerPC Linux syscall ABI:
          - nr  in r0  (write = 4)
          - fd  in r3  (arg0)
          - buf in r4  (arg1)
          - len in r5  (arg2)
          - ret in r3

        Source: arch/powerpc/kernel/syscalls/syscall.tbl
        """
        state = _concrete_state("ppc")
        reg = build_registry()
        buf_addr = 0xF000
        data = b"ppc!"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("r0", 4)            # write = 4 on PPC
        state.set_reg("r3", 1)            # fd=1 (stdout)
        state.set_reg("r4", buf_addr)     # buf
        state.set_reg("r5", len(data))    # count
        handled = dispatch_syscall(state, reg)
        assert handled, "ppc write syscall (nr=4) should be handled"
        assert state.posix.dumps(1) == b"ppc!"

    def test_ppc_read_syscall_routes(self):
        """ppc read syscall (nr=3 in r0) routes to SimReadPosix."""
        state = _concrete_state("ppc")
        reg = build_registry()
        buf_addr = 0x10000
        state.posix.feed(0, b"PPCI")
        state.set_reg("r0", 3)            # read = 3 on PPC
        state.set_reg("r3", 0)            # fd=0
        state.set_reg("r4", buf_addr)     # buf
        state.set_reg("r5", 4)            # count
        handled = dispatch_syscall(state, reg)
        assert handled, "ppc read syscall (nr=3) should be handled"
        assert state.memory.get(buf_addr) == ord("P")
        assert state.memory.get(buf_addr + 1) == ord("P")

    def test_ppc_exit_syscall_sets_exited_flag(self):
        """ppc exit syscall (nr=1 in r0) sets _exited=True."""
        state = _concrete_state("ppc")
        reg = build_registry()
        state.set_reg("r0", 1)   # exit = 1 on PPC
        state.set_reg("r3", 0)   # status=0
        handled = dispatch_syscall(state, reg)
        assert handled, "ppc exit syscall (nr=1) should be handled"
        assert state.globals.get("_exited") is True

    def test_ppc_write_4_is_exit_on_i386_not_ppc(self):
        """Cross-ABI regression: PPC write=4 vs i386 write=4 (same number, same meaning here).

        PPC write=4 and i386 write=4 happen to share the number, but PPC exit=1
        and i386 exit=1 also happen to share their number.  The important
        regression guard is that PPC does NOT use the x86-64 table (where
        write=1 and exit=60).  Verify the PPC nr-reg is r0, not rax.
        """
        cc = CallingConvention("ppc")
        assert cc.syscall_nr_reg == "r0", "PPC syscall nr must be in r0, not rax"

    def test_ppc64_write_routes(self):
        """ppc64 write syscall (nr=4 in r0) routes via SimWritePosix."""
        state = _concrete_state("ppc64")
        reg = build_registry()
        buf_addr = 0x11000
        data = b"p64w"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("r0", 4)            # write = 4 on PPC64
        state.set_reg("r3", 1)
        state.set_reg("r4", buf_addr)
        state.set_reg("r5", len(data))
        handled = dispatch_syscall(state, reg)
        assert handled, "ppc64 write syscall (nr=4) should be handled"
        assert state.posix.dumps(1) == b"p64w"

    def test_ppc_spe_write_syscall_routes_to_simwrite_posix(self):
        """Embedded PPC (ppc_spe) write syscall (nr=4 in r0) routes via SimWritePosix.

        ppc_spe (e500 / automotive SPE) shares the Linux PowerPC syscall ABI:
          - nr  in r0  (write = 4, arch/powerpc/kernel/syscalls/syscall.tbl)
          - fd  in r3, buf in r4, len in r5; ret in r3
        Maps to the same _LINUX_PPC_SYSCALL_TABLE as base ppc.
        """
        state = _concrete_state("ppc_spe")
        reg = build_registry()
        buf_addr = 0x12000
        data = b"spe!"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("r0", 4)            # write = 4 on PPC family
        state.set_reg("r3", 1)            # fd=1 (stdout)
        state.set_reg("r4", buf_addr)     # buf
        state.set_reg("r5", len(data))    # count
        handled = dispatch_syscall(state, reg)
        assert handled, "ppc_spe write syscall (nr=4) should be handled"
        assert state.posix.dumps(1) == b"spe!"

    def test_mips3_write_syscall_routes_to_simwrite_posix(self):
        """MIPS-III (mips3) write syscall (nr=4004 in $v0, o32 ABI) routes via SimWritePosix.

        BN's default CC for mips3 is o32, so the o32 syscall ABI applies:
          - nr in $v0 (write = 4004; __NR_Linux=4000 base)
          - fd in $a0, buf in $a1, len in $a2; ret in $v0
        Maps to the same _LINUX_MIPS_O32_SYSCALL_TABLE as mips32.
        """
        state = _concrete_state("mips3")
        reg = build_registry()
        buf_addr = 0x13000
        data = b"m3!!"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        state.set_reg("$v0", 4004)        # write = 4004 on MIPS o32
        state.set_reg("$a0", 1)           # fd=1 (stdout)
        state.set_reg("$a1", buf_addr)    # buf
        state.set_reg("$a2", len(data))   # count
        handled = dispatch_syscall(state, reg)
        assert handled, "mips3 write syscall (nr=4004) should be handled"
        assert state.posix.dumps(1) == b"m3!!"

    def test_syscall_args_override_preserves_symbolic_args(self):
        """Soundness: _arg returns the syscall-arg override verbatim.

        The override hands ``_arg`` the already-collected syscall arg DOMAIN
        values directly — so a non-concrete (symbolic) arg is preserved as-is,
        never silently concretized to 0 (the old memory-staging bug). We use a
        sentinel object that is NOT an int to stand in for an opaque/symbolic
        domain value and assert it survives the round trip unchanged.
        """
        from ragnar_analysis_framework.core.procedures import _arg

        state = _concrete_state("x86")
        sentinel = object()  # an opaque, definitely-not-concretizable value
        state.globals["_syscall_args"] = [0xAA, sentinel, 0xCC]
        try:
            assert _arg(state, 0) == 0xAA
            assert _arg(state, 1) is sentinel  # symbolic-like value preserved
            assert _arg(state, 2) == 0xCC
        finally:
            state.globals["_syscall_args"] = None


# ---------------------------------------------------------------------------
# visit_llil_syscall — adapter integration
# ---------------------------------------------------------------------------

class TestLLILSyscallVisitor:
    """Exercise visit_llil_syscall via LLILAdapter.step()."""

    def _run_syscall(
        self,
        arch: str = "x86_64",
        nr_reg: str = "rax",
        nr: int = 0,
        extra_regs: dict | None = None,
        registry=None,
    ) -> StepResult:
        """Build a fake LLIL_SYSCALL instruction and step through it."""
        state = _concrete_state(arch)
        state.set_reg(nr_reg, nr)
        if extra_regs:
            for k, v in extra_regs.items():
                state.set_reg(k, v)
        adapter = LLILAdapter(registry=registry or build_registry())
        inst = _make_syscall_inst("LLIL_SYSCALL")
        fn = [inst]  # fake function: a list with one instruction
        return adapter.step(state, fn, 0), state

    def test_read_syscall_handled(self):
        """nr=0 (read) on x86-64 is handled (StepResult with no call_target)."""
        result, state = self._run_syscall(
            nr=0,
            extra_regs={"rdi": 0, "rsi": 0x1000, "rdx": 4},
        )
        assert isinstance(result, StepResult)
        assert result.call_target is None
        assert not result.is_return

    def test_exit_syscall_signals_return(self):
        """nr=60 (exit) causes visit_llil_syscall to return is_return=True."""
        result, state = self._run_syscall(nr=60, extra_regs={"rdi": 0})
        assert result.is_return
        assert state.globals.get("_exited") is True

    def test_unknown_syscall_falls_through(self):
        """Unknown nr falls through without crashing; StepResult() returned."""
        result, state = self._run_syscall(nr=9999)
        assert isinstance(result, StepResult)
        assert not result.is_return

    def test_read_posix_bytes_written_to_buf(self):
        """Full end-to-end: read syscall copies posix data into state.memory."""
        state = _concrete_state("x86_64")
        reg = build_registry()
        buf_addr = 0x2000
        state.posix.feed(0, b"LLIL")
        state.set_reg("rax", 0)       # read
        state.set_reg("rdi", 0)       # fd=0
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", 4)       # count=4
        adapter = LLILAdapter(registry=reg)
        inst = _make_syscall_inst("LLIL_SYSCALL")
        adapter.step(state, [inst], 0)
        assert state.memory.get(buf_addr + 0) == ord("L")
        assert state.memory.get(buf_addr + 1) == ord("L")
        assert state.memory.get(buf_addr + 2) == ord("I")
        assert state.memory.get(buf_addr + 3) == ord("L")


# ---------------------------------------------------------------------------
# visit_mlil_syscall — adapter integration
# ---------------------------------------------------------------------------

class TestMLILSyscallVisitor:
    """Exercise visit_mlil_syscall via MLILAdapter.step()."""

    def test_read_syscall_handled(self):
        state = _concrete_state("x86_64")
        reg = build_registry()
        buf_addr = 0x3000
        state.posix.feed(0, b"MLIL")
        state.set_reg("rax", 0)
        state.set_reg("rdi", 0)
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", 4)
        adapter = MLILAdapter(registry=reg)
        inst = _make_syscall_inst("MLIL_SYSCALL")
        result = adapter.step(state, [inst], 0)
        assert isinstance(result, StepResult)
        assert not result.is_return
        assert state.memory.get(buf_addr + 0) == ord("M")
        assert state.memory.get(buf_addr + 1) == ord("L")
        assert state.memory.get(buf_addr + 2) == ord("I")
        assert state.memory.get(buf_addr + 3) == ord("L")

    def test_exit_syscall_signals_return(self):
        state = _concrete_state("x86_64")
        reg = build_registry()
        state.set_reg("rax", 60)
        state.set_reg("rdi", 1)
        adapter = MLILAdapter(registry=reg)
        inst = _make_syscall_inst("MLIL_SYSCALL")
        result = adapter.step(state, [inst], 0)
        assert result.is_return
        assert state.globals.get("_exited") is True
        assert state.globals.get("_exit_status") == 1

    def test_unknown_syscall_falls_through(self):
        state = _concrete_state("x86_64")
        state.set_reg("rax", 7777)
        adapter = MLILAdapter()
        inst = _make_syscall_inst("MLIL_SYSCALL")
        result = adapter.step(state, [inst], 0)
        assert isinstance(result, StepResult)
        assert not result.is_return


# ---------------------------------------------------------------------------
# Item 2 — PagedSymbolicMemory.copy_cell + double-Extract avoidance
# ---------------------------------------------------------------------------

class TestCopyCell:
    """Tests for PagedSymbolicMemory.copy_cell."""

    @pytest.fixture(autouse=True)
    def require_z3(self):
        pytest.importorskip("z3")

    def _mem(self):
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
        return PagedSymbolicMemory()

    def test_copy_cell_concrete_byte(self):
        """copy_cell copies a concrete int byte verbatim."""
        mem = self._mem()
        mem._set_cell(0x1000, 0x42)
        mem.copy_cell(0x2000, 0x1000)
        assert mem._get_cell(0x2000) == 0x42

    def test_copy_cell_symbolic_not_re_extracted(self):
        """copy_cell moves a 1-byte symbolic slice WITHOUT adding another Extract.

        The canonical double-Extract anti-pattern:
          load_value(cell_addr, 1, ...) → Extract(7,0, bvs)     (already 8-bit)
          store(buf+i, loaded, 1)       → Extract(7,0, Extract(7,0, bvs))

        copy_cell avoids this: the cell at dst must be exactly the same object
        (or an equivalent) as the cell at src — NOT a new Extract wrapping it.
        """
        import z3
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        bvs = z3.BitVec("stdin_0", 8)  # already 8-bit BVS

        # Place the raw 8-bit BVS directly as a cell (as seed_symbolic_stdin does).
        mem._set_cell(0x1000, bvs)

        # copy_cell to a new address.
        mem.copy_cell(0x2000, 0x1000)

        dst_cell = mem._get_cell(0x2000)
        assert dst_cell is not None

        # The destination cell must NOT be an Extract wrapping the BVS.
        # z3.Extract returns a BitVecRef; its decl().name() is "extract".
        # If copy_cell erroneously re-extracted, dst_cell.decl().name() == "extract".
        is_extract = (
            hasattr(dst_cell, "decl") and
            callable(dst_cell.decl) and
            dst_cell.decl().name() == "extract"
        )
        assert not is_extract, (
            f"copy_cell produced a nested Extract: {dst_cell}. "
            "The cell should be the raw BVS, not Extract(7,0, bvs)."
        )

        # Also verify constraint equivalence: dst_cell == bvs (should be UNSAT on !=).
        solver = z3.Solver()
        solver.add(dst_cell != bvs)
        assert solver.check() == z3.unsat, "Copied cell is not equivalent to the original BVS"

    def test_copy_cell_unmapped_src_is_noop(self):
        """copy_cell with unmapped src leaves dst unchanged."""
        mem = self._mem()
        mem._set_cell(0x3000, 0xFF)
        # src is unmapped
        mem.copy_cell(0x3000, 0x9999)
        # dst should still be 0xFF (unchanged)
        assert mem._get_cell(0x3000) == 0xFF

    def test_copy_cell_with_pre_extracted_slice(self):
        """copy_cell of an already-extracted 8-bit slice doesn't double-wrap.

        This is the exact pattern produced by store_value on a multi-byte symbolic:
          store_value writes Extract(7,0, bvs32), Extract(15,8, bvs32), ...
        copy_cell of such a slice must NOT produce Extract(7,0, Extract(7,0, bvs32)).
        """
        import z3
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        mem = PagedSymbolicMemory()
        bvs32 = z3.BitVec("x", 32)
        # Simulate what store_value does: extract the low byte.
        byte_slice = z3.Extract(7, 0, bvs32)  # This is Extract(7,0,x) — one level deep.

        mem._set_cell(0x4000, byte_slice)
        mem.copy_cell(0x5000, 0x4000)

        dst_cell = mem._get_cell(0x5000)
        # dst_cell should be byte_slice itself, not Extract(7,0, byte_slice).
        # If it were double-wrapped: dst_cell.decl().name()=="extract" AND
        # its argument would be byte_slice (which is also an Extract).
        # We verify it's NOT an Extract of an Extract by checking depth.
        # A single Extract has args()[0] which is NOT itself an Extract.
        #
        # The simplest check: dst_cell IS byte_slice (same z3 object or .eq).
        assert dst_cell is byte_slice or dst_cell.eq(byte_slice), (
            "copy_cell returned a different object — possible double-Extract"
        )


# ---------------------------------------------------------------------------
# SimReadPosix._fill_from_posix_or_mem uses copy_cell — no double-Extract
# ---------------------------------------------------------------------------

class TestSimReadPosixCopyCellNested:
    """Verify SimReadPosix._fill_from_posix_or_mem avoids the double-Extract.

    Seed symbolic stdin into a PagedSymbolicMemory.  After SimReadPosix runs
    (via the registry), check that the cells at buf are the same as the original
    stdin cells — not re-extracted.
    """

    @pytest.fixture(autouse=True)
    def require_z3(self):
        pytest.importorskip("z3")

    def _sym_state(self, arch_name: str = "x86_64") -> State:
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
        state = State(bv=_bv(arch_name), domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        return state

    def test_copied_cells_not_double_extracted(self):
        """After SimReadPosix routes symbolic stdin, buf cells are NOT nested Extracts.

        The stdin region has cells that are 8-bit BVS (store via SymbolicValue →
        store_value → Extract(7,0, bvs)).  After copy_cell, the buf cells must
        be the SAME 8-bit slices, not Extract(7,0, Extract(7,0, bvs)).
        """

        state = self._sym_state()
        # Seed symbolic stdin (4 bytes).
        syms = seed_symbolic_stdin(state, 4, name_prefix="test_stdin")
        assert len(syms) == 4

        # Get the stdin pointer so we know what cells were written.
        stdin_ptr = state.globals.get("_stdin_ptr")
        assert stdin_ptr is not None

        # Collect the raw cells at stdin_ptr before the read.
        src_cells = [state.mem._get_cell(stdin_ptr + i) for i in range(4)]
        for cell in src_cells:
            assert cell is not None, "stdin cells should be populated"

        # Invoke SimReadPosix (via build_registry) to copy stdin to buf.
        buf_addr = 0xA000
        _reg = build_registry()
        proc = SimReadPosix()
        state.set_reg("rdi", 0)          # fd=0
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", 4)          # count=4
        summary = proc.as_summary()
        summary.apply(state, state.bv, _fake_callee("read"))

        # Inspect the cells at buf_addr: they must NOT be nested Extracts.
        for i in range(4):
            dst_cell = state.mem._get_cell(buf_addr + i)
            assert dst_cell is not None, f"buf cell {i} is unmapped after SimReadPosix"

            # Check: the dst_cell must be the same as (or .eq to) the src_cell.
            # If copy_cell was used, it's a verbatim move.
            src_cell = src_cells[i]
            cells_equal = (dst_cell is src_cell) or (
                hasattr(dst_cell, "eq") and dst_cell.eq(src_cell)
            )
            assert cells_equal, (
                f"buf cell {i}: expected verbatim copy of src cell {src_cell}, "
                f"got {dst_cell}.  Possible double-Extract."
            )

    def test_constraint_equivalence_after_copy(self):
        """Copied symbolic stdin cells are constraint-equivalent to originals.

        Even if the cell AST differs (e.g. size normalization), adding
        ``dst != src`` should be UNSAT under an empty solver — same value space.
        """
        import z3

        state = self._sym_state()
        _syms = seed_symbolic_stdin(state, 2, name_prefix="cmp_stdin")
        stdin_ptr = state.globals.get("_stdin_ptr")
        assert stdin_ptr is not None

        buf_addr = 0xB000
        _reg = build_registry()
        proc = SimReadPosix()
        state.set_reg("rdi", 0)
        state.set_reg("rsi", buf_addr)
        state.set_reg("rdx", 2)
        summary = proc.as_summary()
        summary.apply(state, state.bv, _fake_callee("read"))


        for i in range(2):
            src_cell = state.mem._get_cell(stdin_ptr + i)
            dst_cell = state.mem._get_cell(buf_addr + i)
            assert src_cell is not None and dst_cell is not None

            # Prove equivalence: dst != src must be UNSAT.
            solver = z3.Solver()
            solver.add(dst_cell != src_cell)
            assert solver.check() == z3.unsat, (
                f"Stdin byte {i}: copied cell is NOT constraint-equivalent to source. "
                f"src={src_cell}, dst={dst_cell}"
            )
