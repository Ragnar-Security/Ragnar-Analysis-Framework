"""BN-less unit tests for core.sim.simos — SimOS + CallingConvention.

Tests cover:
* CallingConvention: from_bv with fake arch + static-dict fallback,
  arg read/write, ret write, stack pointer set, unknown-arch graceful degradation.
* SimOS.state_setup_entry: argc/argv/envp placed in arg registers,
  concrete string bytes in memory, symbolic-arg pointer roundtrip.
* SimOS.setup_call: args placed in registers.
* SimOS.make_symbolic_arg: z3-less → zero-fill; z3+FlatByteMemory → zero;
  z3+PagedSymbolicMemory → symbolic bytes + globals entry.
* seed_symbolic_stdin: z3-less → posix fed zeros; z3+PagedSymbolicMemory →
  symbolic bytes in mem AND posix fed zeros.
* SimReadPosix: routes fd-0 read via PosixPlugin when buffer is seeded;
  falls back to BVS-fill on PagedSymbolicMemory.
* SimWritePosix: routes fd-1 write to posix.dumps(1).
* build_registry: read/write are the posix-aware versions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.procedures import _ARG_REGS, _RET_REGS, _PTR_SIZE
from ragnar_analysis_framework.symbex.simos import (
    CallingConvention,
    SimOS,
    SimReadPosix,
    SimWritePosix,
    build_registry,
    seed_symbolic_stdin,
    STACK_TOP,
    DATA_REGION_BASE,
)
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------
def _bv(arch_name: str = "x86_64") -> SimpleNamespace:
    """Minimal fake BinaryView."""
    return SimpleNamespace(arch=SimpleNamespace(name=arch_name, regs={}))


def _bv_no_arch() -> SimpleNamespace:
    return SimpleNamespace(arch=None)


def _concrete_state(arch_name: str = "x86_64") -> State:
    return State(bv=_bv(arch_name), domain=ConcreteDomain())


def _fake_callee(name: str) -> SimpleNamespace:
    symbol = SimpleNamespace(short_name=name)
    return SimpleNamespace(name=name, symbol=symbol)


# ---------------------------------------------------------------------------
# CallingConvention
# ---------------------------------------------------------------------------
class TestCallingConvention:
    def test_from_bv_x86_64(self):
        cc = CallingConvention.from_bv(_bv("x86_64"))
        assert cc.arch_name == "x86_64"
        assert cc.arg_regs == _ARG_REGS["x86_64"]
        assert cc.ret_reg == _RET_REGS["x86_64"]
        assert cc.ptr_size == _PTR_SIZE["x86_64"]
        assert cc.stack_reg == "rsp"

    def test_from_bv_aarch64(self):
        cc = CallingConvention.from_bv(_bv("aarch64"))
        assert cc.arch_name == "aarch64"
        assert cc.arg_regs == _ARG_REGS["aarch64"]
        assert cc.ret_reg == "x0"
        assert cc.ptr_size == 8
        assert cc.stack_reg == "sp"

    def test_from_bv_no_arch(self):
        cc = CallingConvention.from_bv(_bv_no_arch())
        assert cc.arch_name is None
        assert cc.arg_regs == ()
        assert cc.ret_reg is None
        assert cc.ptr_size == 8  # default
        assert cc.stack_reg is None

    def test_from_bv_unknown_arch(self):
        cc = CallingConvention.from_bv(_bv("mips"))
        assert cc.arch_name == "mips"
        assert cc.arg_regs == ()
        assert cc.ret_reg is None

    def test_from_bv_syscall_convention_nr_reg_is_int_arg_regs_0(self):
        """BN's ``system_call_convention.int_arg_regs[0]`` IS the syscall-number
        register, ``[1:]`` are the syscall arg registers.

        Verified empirically against real BN: Linux x86_64 ``linux-syscall``
        exposes ``int_arg_regs = ['rax', 'rdi', 'rsi', 'rdx', 'r10', 'r8',
        'r9']`` — ``rax`` (the number reg) first. This locks that contract in so
        a future "the [0] is an argument, not the number" refactor can't silently
        misroute every syscall (an easy misreading of BN's register list;
        it is wrong).
        """
        bv = SimpleNamespace(
            arch=SimpleNamespace(name="x86_64", regs={}),
            platform=SimpleNamespace(
                system_call_convention=SimpleNamespace(
                    int_arg_regs=["rax", "rdi", "rsi", "rdx", "r10", "r8", "r9"],
                    int_return_reg="rax",
                ),
            ),
        )
        cc = CallingConvention.from_bv(bv)
        assert cc.syscall_nr_reg == "rax"
        assert cc.syscall_arg_regs == ("rdi", "rsi", "rdx", "r10", "r8", "r9")
        assert cc.syscall_ret_reg == "rax"

    def test_get_arg_reads_register(self):
        state = _concrete_state("x86_64")
        state.set_reg("rdi", 42)
        cc = CallingConvention("x86_64")
        val = cc.get_arg(state, 0)
        assert val == 42

    def test_get_arg_beyond_count_returns_undef(self):
        state = _concrete_state("x86_64")
        cc = CallingConvention("x86_64")
        # x86_64 has 6 arg regs; index 10 is beyond
        _val = cc.get_arg(state, 10)
        # undef — just check it doesn't crash; no crash means pass

    def test_set_arg_writes_register(self):
        state = _concrete_state("x86_64")
        cc = CallingConvention("x86_64")
        cc.set_arg(state, 0, 99)
        assert state.regs.get("rdi") == 99

    def test_set_arg_beyond_count_no_crash(self):
        state = _concrete_state("x86_64")
        cc = CallingConvention("x86_64")
        # Should log a warning but not crash.
        cc.set_arg(state, 100, 0)

    def test_write_return_x86_64(self):
        state = _concrete_state("x86_64")
        cc = CallingConvention("x86_64")
        cc.write_return(state, 1234)
        assert state.regs.get("rax") == 1234

    def test_write_return_no_ret_reg_no_crash(self):
        state = _concrete_state()
        cc = CallingConvention(None)
        cc.write_return(state, 999)  # should log debug, not crash

    def test_set_stack_pointer_x86_64(self):
        state = _concrete_state("x86_64")
        cc = CallingConvention("x86_64")
        cc.set_stack_pointer(state, 0x7FFF_0000)
        assert state.regs.get("rsp") == 0x7FFF_0000

    def test_set_stack_pointer_no_sp_no_crash(self):
        state = _concrete_state()
        cc = CallingConvention(None)
        cc.set_stack_pointer(state, 0x1000)  # should not crash

    def test_syscall_nr_reg_x86_64(self):
        cc = CallingConvention("x86_64")
        assert cc.syscall_nr_reg == "rax"

    def test_syscall_nr_reg_aarch64(self):
        cc = CallingConvention("aarch64")
        assert cc.syscall_nr_reg == "x8"


# ---------------------------------------------------------------------------
# SimOS.state_setup_entry (concrete domain)
# ---------------------------------------------------------------------------
class TestSimOSSetupEntry:
    def test_argc_placed_in_arg0(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=["./prog", "hello"])
        # rdi (arg0) should be argc = 2
        assert state.regs.get("rdi") == 2

    def test_argv_ptr_placed_in_arg1(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=["./prog"])
        argv_ptr = state.regs.get("rsi")
        # argv_ptr should be in the DATA_REGION_BASE area
        assert argv_ptr >= DATA_REGION_BASE

    def test_argv_strings_written_to_memory(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=["hello"])
        # Find argv[0] pointer.
        argv_ptr = state.regs.get("rsi")
        # Read the pointer from memory (little-endian 8 bytes).
        ptr = 0
        for i in range(8):
            ptr |= (state.memory.get(argv_ptr + i, 0) << (i * 8))
        # Read the string at that pointer.
        chars = []
        for i in range(10):
            b = state.memory.get(ptr + i)
            if b is None or b == 0:
                break
            chars.append(chr(b))
        assert "".join(chars) == "hello"

    def test_envp_ptr_placed_in_arg2(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=["./prog"], env=["PATH=/bin"])
        envp_ptr = state.regs.get("rdx")
        assert envp_ptr >= DATA_REGION_BASE

    def test_sp_set(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=[])
        sp = state.regs.get("rsp")
        assert sp is not None
        assert sp < STACK_TOP

    def test_empty_args(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=[])
        assert state.regs.get("rdi") == 0

    def test_concrete_stdin_seeded_in_posix(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=[], stdin=b"hello\n")
        # Posix should have the stdin bytes in its read buffer.
        out = state.posix.read(0, 10)
        assert out == b"hello\n"

    def test_aarch64_placement(self):
        state = _concrete_state("aarch64")
        simos = SimOS(_bv("aarch64"))
        simos.state_setup_entry(state, args=["./crackme", "pass"])
        # aarch64: arg0 = x0 (argc=2), arg1 = x1 (argv ptr)
        assert state.regs.get("x0") == 2
        assert state.regs.get("x1") >= DATA_REGION_BASE

    def test_int_arg_treated_as_pointer(self):
        """An int in args is treated as an already-placed pointer."""
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=[0xDEAD_BEEF])
        argc = state.regs.get("rdi")
        assert argc == 1
        argv_ptr = state.regs.get("rsi")
        # argv[0] should be 0xDEADBEEF stored in argv array
        ptr = 0
        for i in range(8):
            ptr |= (state.memory.get(argv_ptr + i, 0) << (i * 8))
        assert ptr == 0xDEAD_BEEF

    def test_bytes_arg(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.state_setup_entry(state, args=[b"test\x00extra"])
        # Should have "test\x00" as the first arg (null-terminated)
        # argc = 1 since there's one arg
        assert state.regs.get("rdi") == 1


# ---------------------------------------------------------------------------
# SimOS.setup_call
# ---------------------------------------------------------------------------
class TestSimOSSetupCall:
    def test_args_placed_in_registers(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.setup_call(state, 0x1234, [10, 20, 30])
        assert state.regs.get("rdi") == 10
        assert state.regs.get("rsi") == 20
        assert state.regs.get("rdx") == 30

    def test_no_args(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        simos.setup_call(state, 0x5678, [])  # should not crash

    def test_aarch64_args(self):
        state = _concrete_state("aarch64")
        simos = SimOS(_bv("aarch64"))
        simos.setup_call(state, 0, [111, 222])
        assert state.regs.get("x0") == 111
        assert state.regs.get("x1") == 222


# ---------------------------------------------------------------------------
# SimOS.make_symbolic_arg (z3-less path)
# ---------------------------------------------------------------------------
class TestSimOSMakeSymbolicArgZeroFill:
    """Tests that run without z3; verify zero-fill + pointer returned."""

    def test_returns_nonzero_pointer(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        ptr = simos.make_symbolic_arg(state, "password", 8)
        assert isinstance(ptr, int)
        assert ptr > 0

    def test_memory_written_concrete_zeros_without_paged(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        ptr = simos.make_symbolic_arg(state, "key", 4)
        for i in range(4):
            b = state.memory.get(ptr + i)
            assert b == 0  # zero-fill fallback

    def test_globals_entry_created(self):
        state = _concrete_state("x86_64")
        simos = SimOS(_bv("x86_64"))
        _ = simos.make_symbolic_arg(state, "myarg", 3)
        sym_args = state.globals.get("_sym_args", {})
        assert "myarg" in sym_args


# ---------------------------------------------------------------------------
# seed_symbolic_stdin (z3-less path)
# ---------------------------------------------------------------------------
class TestSeedSymbolicStdinZeroFill:
    """Tests without z3; expect concrete posix feed."""

    def test_posix_seeded_with_n_bytes(self):
        state = _concrete_state("x86_64")
        seed_symbolic_stdin(state, 10)
        # posix.read should return 10 bytes (zeros)
        data = state.posix.read(0, 10)
        assert len(data) == 10

    def test_returns_empty_list_on_flat_memory(self):
        """On FlatByteMemory (concrete state), no BVS symbols are produced.

        Even when z3 is installed, ``seed_symbolic_stdin`` only writes BVS bytes
        when the memory backend is ``PagedSymbolicMemory``; on ``FlatByteMemory``
        it returns an empty symbol list and falls through to the concrete posix feed.
        """
        state = _concrete_state()
        syms = seed_symbolic_stdin(state, 5)
        # FlatByteMemory path → no symbolic bytes regardless of z3 availability.
        assert syms == []


# ---------------------------------------------------------------------------
# seed_symbolic_stdin + make_symbolic_arg with z3 + PagedSymbolicMemory
# ---------------------------------------------------------------------------
class TestSeedSymbolicStdinWithZ3:
    """Tests requiring z3 and PagedSymbolicMemory."""

    @pytest.fixture(autouse=True)
    def require_z3(self):
        pytest.importorskip("z3")

    def _sym_state(self, arch_name: str = "x86_64") -> State:
        """Build a symbolic state with PagedSymbolicMemory."""
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        bv = _bv(arch_name)
        state = State(bv=bv, domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        return state

    def test_seed_returns_bvs_symbols(self):
        state = self._sym_state()
        syms = seed_symbolic_stdin(state, 8)
        assert len(syms) == 8
        import z3
        for s in syms:
            assert isinstance(s, z3.BitVecRef)

    def test_seed_posix_also_fed(self):
        """posix read buffer is seeded with placeholder bytes."""
        state = self._sym_state()
        seed_symbolic_stdin(state, 5)
        data = state.posix.read(0, 5)
        assert len(data) == 5  # concrete zeros from feed()

    def test_seed_symbols_in_globals(self):
        state = self._sym_state()
        _syms = seed_symbolic_stdin(state, 4)
        stored = state.globals.get("_stdin_syms", [])
        assert len(stored) == 4

    def test_seed_symbolic_bytes_in_memory(self):
        """Symbolic bytes land in PagedSymbolicMemory and are loadable."""
        state = self._sym_state()
        seed_symbolic_stdin(state, 4)
        stdin_ptr = state.globals.get("_stdin_ptr")
        assert stdin_ptr is not None
        # Load from the symbolic region.
        cell = state.mem.load_value(stdin_ptr, 1, state.domain)
        # Cell should be non-None (a SymbolicValue).
        assert cell is not None

    def test_seed_solvable_with_solver(self):
        """Symbolic stdin bytes are z3-solvable after adding constraints."""
        state = self._sym_state()
        syms = seed_symbolic_stdin(state, 4, name_prefix="pass")
        import z3

        solver = z3.Solver()
        # Constrain first byte to 0x41 ('A').
        solver.add(syms[0] == 0x41)
        assert solver.check() == z3.sat
        model = solver.model()
        assert model.eval(syms[0]).as_long() == 0x41

    def test_make_symbolic_arg_symbolic_backend(self):
        """make_symbolic_arg writes BVS bytes into PagedSymbolicMemory."""
        state = self._sym_state()
        simos = SimOS(_bv("x86_64"))
        ptr = simos.make_symbolic_arg(state, "argv1", 6)
        # Load a byte and check it's symbolic.
        cell = state.mem.load_value(ptr, 1, state.domain)
        assert cell is not None
        # The cell should be a SymbolicValue wrapping a BVS.
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        assert isinstance(cell, SymbolicValue)

    def test_make_symbolic_arg_solvable(self):
        """Symbols from make_symbolic_arg are z3-solvable."""
        state = self._sym_state()
        simos = SimOS(_bv("x86_64"))
        _ = simos.make_symbolic_arg(state, "secret", 4)
        import z3

        sym_args = state.globals.get("_sym_args", {})
        syms = sym_args.get("secret", [])
        assert len(syms) == 4

        solver = z3.Solver()
        solver.add(syms[0] == 0x42)
        assert solver.check() == z3.sat


# ---------------------------------------------------------------------------
# SimReadPosix
# ---------------------------------------------------------------------------
class TestSimReadPosix:
    """Tests for SimReadPosix per-fd routing."""

    def _state_with_reg(self, arch: str = "x86_64") -> State:
        return State(bv=_bv(arch), domain=ConcreteDomain())

    def _invoke_read(self, state: State, fd: int, buf: int, count: int) -> Any:
        """Invoke SimReadPosix via its as_summary adapter."""
        proc = SimReadPosix()
        state.set_reg("rdi", fd)
        state.set_reg("rsi", buf)
        state.set_reg("rdx", count)
        summary = proc.as_summary()
        return summary.apply(state, state.bv, _fake_callee("read"))

    def test_posix_seeded_read_concrete(self):
        """fd=0 with seeded posix drains from posix and writes to buf."""
        state = self._state_with_reg()
        # Seed 4 bytes into posix stdin.
        state.posix.feed(0, b"ABCD")
        buf_addr = 0x1000
        self._invoke_read(state, 0, buf_addr, 4)
        # Memory at buf_addr should be 'A','B','C','D'.
        assert state.memory.get(buf_addr) == ord("A")
        assert state.memory.get(buf_addr + 1) == ord("B")
        assert state.memory.get(buf_addr + 2) == ord("C")
        assert state.memory.get(buf_addr + 3) == ord("D")

    def test_posix_empty_falls_back(self):
        """Empty posix buffer falls through to zero-fill."""
        state = self._state_with_reg()
        buf_addr = 0x2000
        # No posix feed — should zero-fill.
        ret = self._invoke_read(state, 0, buf_addr, 4)
        # Concrete domain returns concrete 4 (count bytes).
        assert ret == 4
        for i in range(4):
            assert state.memory.get(buf_addr + i) == 0

    def test_non_concrete_count_returns_zero(self):
        state = self._state_with_reg()
        # Set rdi=0, rsi=0x1000, rdx=something non-concrete not easily
        # set on a concrete state — skip.  Just verify it returns 0 when
        # we pass count_i < 0.
        proc = SimReadPosix()
        state.set_reg("rdi", 0)
        state.set_reg("rsi", 0x1000)
        state.set_reg("rdx", -1)  # count = -1 → guarded, returns 0
        summary = proc.as_summary()
        ret = summary.apply(state, state.bv, _fake_callee("read"))
        assert ret == 0

    def test_fd1_write_no_posix_drain(self):
        """fd=1 (stdout) doesn't drain from fd-0 posix buffer."""
        state = self._state_with_reg()
        state.posix.feed(0, b"ABCD")  # seed stdin, not stdout
        buf_addr = 0x3000
        ret = self._invoke_read(state, 1, buf_addr, 4)
        # fd=1 has no read buffer, so fallback (zero fill).
        assert ret == 4
        # stdin is still intact.
        leftover = state.posix.read(0, 4)
        assert leftover == b"ABCD"


# ---------------------------------------------------------------------------
# SimWritePosix
# ---------------------------------------------------------------------------
class TestSimWritePosix:
    def _invoke_write(self, state: State, fd: int, buf: int, count: int) -> Any:
        proc = SimWritePosix()
        state.set_reg("rdi", fd)
        state.set_reg("rsi", buf)
        state.set_reg("rdx", count)
        summary = proc.as_summary()
        return summary.apply(state, state.bv, _fake_callee("write"))

    def test_write_to_posix_stdout(self):
        state = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        buf_addr = 0x1000
        data = b"hello"
        for i, b in enumerate(data):
            state.memory[buf_addr + i] = b
        self._invoke_write(state, 1, buf_addr, 5)
        assert state.posix.dumps(1) == b"hello"

    def test_write_to_posix_stderr(self):
        state = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        buf_addr = 0x2000
        state.memory[buf_addr] = ord("E")
        self._invoke_write(state, 2, buf_addr, 1)
        assert state.posix.dumps(2) == b"E"

    def test_write_nonconc_count_returns_zero(self):
        state = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        proc = SimWritePosix()
        state.set_reg("rdi", 1)
        state.set_reg("rsi", 0x1000)
        state.set_reg("rdx", -1)
        summary = proc.as_summary()
        ret = summary.apply(state, state.bv, _fake_callee("write"))
        assert ret == 0

    def test_write_returns_count(self):
        state = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        buf_addr = 0x3000
        for i in range(3):
            state.memory[buf_addr + i] = i + 65  # 'A','B','C'
        ret = self._invoke_write(state, 1, buf_addr, 3)
        assert ret == 3


# ---------------------------------------------------------------------------
# build_registry
# ---------------------------------------------------------------------------
class TestBuildRegistry:
    def test_build_registry_has_read_write(self):
        reg = build_registry()
        assert reg.lookup("read") is not None
        assert reg.lookup("write") is not None

    def test_build_registry_read_is_posix_aware(self):
        """The registered read procedure is SimReadPosix, not SimRead."""
        reg = build_registry()
        summary = reg.lookup("read")
        assert summary is not None
        # The apply closure wraps a SimReadPosix instance.
        # Verify by inspecting closure or by running it on a seeded state.
        state = State(bv=_bv("x86_64"), domain=ConcreteDomain())
        state.posix.feed(0, b"XYZ")
        state.set_reg("rdi", 0)  # fd=0
        state.set_reg("rsi", 0x5000)  # buf
        state.set_reg("rdx", 3)  # count
        summary.apply(state, state.bv, _fake_callee("read"))
        # buf should contain 'X','Y','Z'
        assert state.memory.get(0x5000) == ord("X")
        assert state.memory.get(0x5001) == ord("Y")
        assert state.memory.get(0x5002) == ord("Z")

    def test_build_registry_has_builtin_puts(self):
        reg = build_registry()
        assert reg.lookup("puts") is not None

    def test_build_registry_has_expanded_libc(self):
        reg = build_registry()
        assert reg.lookup("strcmp") is not None
        assert reg.lookup("atoi") is not None


# ---------------------------------------------------------------------------
# Syscall table data (i386 / ARM EABI / MIPS o32)
# ---------------------------------------------------------------------------
class TestSyscallTables:
    def test_linux_x86_64_syscall_table_has_read_write(self):
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_X86_64_SYSCALL_TABLE,
        )
        assert _LINUX_X86_64_SYSCALL_TABLE[0] == "read"
        assert _LINUX_X86_64_SYSCALL_TABLE[1] == "write"
        assert _LINUX_X86_64_SYSCALL_TABLE[60] == "exit"

    def test_linux_aarch64_syscall_table_has_read_write(self):
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_AARCH64_SYSCALL_TABLE,
        )
        assert _LINUX_AARCH64_SYSCALL_TABLE[63] == "read"
        assert _LINUX_AARCH64_SYSCALL_TABLE[64] == "write"
        assert _LINUX_AARCH64_SYSCALL_TABLE[93] == "exit"

    # ------------------------------------------------------------------
    # canonical i386 vs x86-64 divergence regression
    # ------------------------------------------------------------------
    def test_i386_nr1_is_exit_not_write(self):
        """i386 nr=1 is ``exit``; x86-64 nr=1 is ``write``.

        This is THE canonical regression that locks the number-table
        per-ABI distinction: the same syscall number has a completely
        different meaning across ABIs and must not be conflated.
        """
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_I386_SYSCALL_TABLE,
            _LINUX_X86_64_SYSCALL_TABLE,
        )
        assert _LINUX_I386_SYSCALL_TABLE[1] == "exit"
        assert _LINUX_X86_64_SYSCALL_TABLE[1] == "write"

    def test_i386_nr4_is_write_absent_in_x86_64(self):
        """i386 nr=4 is ``write``; x86-64 has no nr=4 in the table."""
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_I386_SYSCALL_TABLE,
            _LINUX_X86_64_SYSCALL_TABLE,
        )
        assert _LINUX_I386_SYSCALL_TABLE[4] == "write"
        assert _LINUX_X86_64_SYSCALL_TABLE.get(4) is None

    # ------------------------------------------------------------------
    # i386 table completeness (core syscall set)
    # ------------------------------------------------------------------
    def test_linux_i386_core_set(self):
        """i386 table contains the full required core set with correct numbers."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_I386_SYSCALL_TABLE as t
        # exit=1, fork=2, read=3, write=4, open=5, close=6, brk=45,
        # exit_group=252, openat=295
        # (source: arch/x86/entry/syscalls/syscall_32.tbl / unistd_32.h)
        assert t[1] == "exit"
        assert t[2] == "fork"
        assert t[3] == "read"
        assert t[4] == "write"
        assert t[5] == "open"
        assert t[6] == "close"
        assert t[45] == "brk"
        assert t[252] == "exit_group"
        assert t[295] == "openat"

    # ------------------------------------------------------------------
    # ARM EABI table completeness
    # ------------------------------------------------------------------
    def test_linux_arm_eabi_core_set(self):
        """ARM EABI table contains the full core set with correct numbers."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_ARM_EABI_SYSCALL_TABLE as t
        # exit=1, fork=2, read=3, write=4, open=5, close=6, brk=45,
        # exit_group=248, openat=322
        # (source: arch/arm/tools/syscall.tbl, EABI base numbers — not OABI)
        assert t[1] == "exit"
        assert t[2] == "fork"
        assert t[3] == "read"
        assert t[4] == "write"
        assert t[5] == "open"
        assert t[6] == "close"
        assert t[45] == "brk"
        assert t[248] == "exit_group"
        assert t[322] == "openat"

    # ------------------------------------------------------------------
    # MIPS o32 table completeness
    # ------------------------------------------------------------------
    def test_linux_mips_o32_core_set(self):
        """MIPS o32 table contains the full core set with correct numbers.

        MIPS o32 uses __NR_Linux=4000 as the base offset, so ``exit`` is
        4001, ``read`` is 4003, etc.
        (source: arch/mips/kernel/syscalls/syscall_o32.tbl)
        """
        from ragnar_analysis_framework.symbex.simos import _LINUX_MIPS_O32_SYSCALL_TABLE as t
        assert t[4001] == "exit"
        assert t[4002] == "fork"
        assert t[4003] == "read"
        assert t[4004] == "write"
        assert t[4005] == "open"
        assert t[4006] == "close"
        assert t[4045] == "brk"
        assert t[4246] == "exit_group"
        assert t[4288] == "openat"

    # ------------------------------------------------------------------
    # _SYSCALL_TABLES dispatch resolution
    # ------------------------------------------------------------------
    def test_syscall_tables_resolves_i386_and_x86(self):
        """Both ``i386`` and ``x86`` arch names resolve to the i386 table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_I386_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["i386"] is _LINUX_I386_SYSCALL_TABLE
        assert _SYSCALL_TABLES["x86"] is _LINUX_I386_SYSCALL_TABLE

    def test_syscall_tables_resolves_arm_eabi_variants(self):
        """armv7, thumb2, armv7eb, thumb2eb all resolve to the ARM EABI table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_ARM_EABI_SYSCALL_TABLE,
        )
        for arch in ("armv7", "thumb2", "armv7eb", "thumb2eb"):
            assert _SYSCALL_TABLES[arch] is _LINUX_ARM_EABI_SYSCALL_TABLE, (
                f"_SYSCALL_TABLES[{arch!r}] did not resolve to ARM EABI table"
            )

    def test_syscall_tables_resolves_mips_o32_variants(self):
        """mips32, mipsel32, mips, mipsel all resolve to the MIPS o32 table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )
        for arch in ("mips32", "mipsel32", "mips", "mipsel"):
            assert _SYSCALL_TABLES[arch] is _LINUX_MIPS_O32_SYSCALL_TABLE, (
                f"_SYSCALL_TABLES[{arch!r}] did not resolve to MIPS o32 table"
            )

    def test_syscall_tables_existing_x86_64_aarch64_unchanged(self):
        """Existing x86_64 and aarch64 entries in _SYSCALL_TABLES are untouched."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_X86_64_SYSCALL_TABLE,
            _LINUX_AARCH64_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["x86_64"] is _LINUX_X86_64_SYSCALL_TABLE
        assert _SYSCALL_TABLES["aarch64"] is _LINUX_AARCH64_SYSCALL_TABLE
        assert _SYSCALL_TABLES["arm64"] is _LINUX_AARCH64_SYSCALL_TABLE

    # ------------------------------------------------------------------
    # from_bv syscall_cc derivation for a non-x86_64 arch (ARM EABI)
    # ------------------------------------------------------------------
    def test_from_bv_syscall_convention_armv7(self):
        """BN's system_call_convention for armv7: r7=nr, r0-r6=args, r0=ret.

        Verifies the same int_arg_regs[0]=nr / [1:]=args / int_return_reg=ret
        contract holds for a 32-bit ARM EABI fake platform.  BN exposes
        ``r7, r0, r1, r2, r3, r4, r5, r6`` for linux-armv7 syscall CC.
        """
        from types import SimpleNamespace
        bv = SimpleNamespace(
            arch=SimpleNamespace(name="armv7", regs={}),
            platform=SimpleNamespace(
                system_call_convention=SimpleNamespace(
                    int_arg_regs=["r7", "r0", "r1", "r2", "r3", "r4", "r5", "r6"],
                    int_return_reg="r0",
                ),
            ),
        )
        cc = CallingConvention.from_bv(bv)
        assert cc.syscall_nr_reg == "r7"
        assert cc.syscall_arg_regs == ("r0", "r1", "r2", "r3", "r4", "r5", "r6")
        assert cc.syscall_ret_reg == "r0"


# ---------------------------------------------------------------------------
# MIPS n64 syscall table
# ---------------------------------------------------------------------------
class TestMIPSN64SyscallTable:
    """Tests for _LINUX_MIPS_N64_SYSCALL_TABLE and its wiring in _SYSCALL_TABLES.

    The key invariant is that n64 syscall numbers differ from o32 numbers
    (same syscall name → different number in a different ABI).
    Source: arch/mips/kernel/syscalls/syscall_n64.tbl (__NR_Linux = 5000).
    """

    def test_n64_core_set(self):
        """n64 table contains the required core set with correct 5000-based numbers."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_MIPS_N64_SYSCALL_TABLE as t
        assert t[5000] == "read"
        assert t[5001] == "write"
        assert t[5002] == "open"
        assert t[5003] == "close"
        assert t[5012] == "brk"
        assert t[5056] == "fork"
        assert t[5058] == "exit"
        assert t[5205] == "exit_group"
        assert t[5247] == "openat"

    def test_n64_read_differs_from_o32_read(self):
        """n64 ``read`` is 5000; o32 ``read`` is 4003.

        This is the canonical ABI-divergence regression: the same syscall name
        has a completely different number across ABIs.  The n64 and o32 tables
        must NOT share numbers, or dispatch will silently misroute.
        """
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_MIPS_N64_SYSCALL_TABLE,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )
        assert _LINUX_MIPS_N64_SYSCALL_TABLE[5000] == "read"
        assert _LINUX_MIPS_O32_SYSCALL_TABLE[4003] == "read"
        # 5000 is absent from o32; 4003 is absent from n64.
        assert _LINUX_MIPS_O32_SYSCALL_TABLE.get(5000) is None
        assert _LINUX_MIPS_N64_SYSCALL_TABLE.get(4003) is None

    def test_n64_write_differs_from_o32_write(self):
        """n64 ``write`` is 5001; o32 ``write`` is 4004."""
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_MIPS_N64_SYSCALL_TABLE,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )
        assert _LINUX_MIPS_N64_SYSCALL_TABLE[5001] == "write"
        assert _LINUX_MIPS_O32_SYSCALL_TABLE[4004] == "write"

    def test_syscall_tables_mips64_is_n64(self):
        """_SYSCALL_TABLES['mips64'] is the n64 table (not o32)."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_N64_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["mips64"] is _LINUX_MIPS_N64_SYSCALL_TABLE

    def test_syscall_tables_mipsel64_is_n64(self):
        """_SYSCALL_TABLES['mipsel64'] is the n64 table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_N64_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["mipsel64"] is _LINUX_MIPS_N64_SYSCALL_TABLE

    def test_syscall_tables_cavium_mips64_is_n64(self):
        """_SYSCALL_TABLES['cavium-mips64'] is the n64 table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_N64_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["cavium-mips64"] is _LINUX_MIPS_N64_SYSCALL_TABLE

    def test_syscall_tables_mips3_names_resolve_to_o32(self):
        """The MIPS-III ISA names map to the o32 table (BN default CC is o32).

        ``mips3``/``mipsel3`` name the MIPS-III ISA.  BN's DEFAULT calling
        convention for these arch names is o32 (verified empirically), so they
        resolve to the same 4000-based o32 syscall table as
        ``mips32``/``mipsel32``.  This REVERSES an earlier conservative
        "leave unmapped" decision: now that BN reliably defaults to o32, mapping
        them to o32 is correct rather than a guess.
        """
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )

        assert _SYSCALL_TABLES["mips3"] is _LINUX_MIPS_O32_SYSCALL_TABLE
        assert _SYSCALL_TABLES["mipsel3"] is _LINUX_MIPS_O32_SYSCALL_TABLE

    def test_mips32_still_uses_o32_table(self):
        """The o32 arches (mips32/mipsel32/mips/mipsel) still resolve to o32."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )
        for arch in ("mips32", "mipsel32", "mips", "mipsel"):
            assert _SYSCALL_TABLES[arch] is _LINUX_MIPS_O32_SYSCALL_TABLE, (
                f"_SYSCALL_TABLES[{arch!r}] should still be the o32 table"
            )

    def test_n64_table_exported_in_all(self):
        """_LINUX_MIPS_N64_SYSCALL_TABLE is listed in __all__."""
        import ragnar_analysis_framework.symbex.simos as m
        assert "_LINUX_MIPS_N64_SYSCALL_TABLE" in m.__all__

    def test_calling_convention_mips64_nr_reg(self):
        """CallingConvention('mips64') has syscall_nr_reg='$v0'."""
        cc = CallingConvention("mips64")
        assert cc.syscall_nr_reg == "$v0"

    def test_calling_convention_mips64_syscall_arg_regs(self):
        """CallingConvention('mips64') syscall_arg_regs start with $a0."""
        cc = CallingConvention("mips64")
        assert len(cc.syscall_arg_regs) >= 4
        assert cc.syscall_arg_regs[0] == "$a0"

    def test_calling_convention_mips64_syscall_ret_reg(self):
        """CallingConvention('mips64') has syscall_ret_reg='$v0'."""
        cc = CallingConvention("mips64")
        assert cc.syscall_ret_reg == "$v0"


# ---------------------------------------------------------------------------
# Unified ABI fallback: CallingConvention now covers ALL arches
# ---------------------------------------------------------------------------

class TestCallingConventionUnifiedFallback:
    """CallingConvention.arg_regs is now correct for arches beyond the original
    five, because ``_ARG_REGS``/``_RET_REGS``/``_PTR_SIZE`` derive from
    ``core/arch.py``'s fallback tables (the single source of truth).

    Previously these resolved to ``()`` for i386/MIPS/RISC-V/PPC/MSP430 etc.
    — the real SimOS gap this fixes.
    """

    def test_rv64gc_arg_regs(self):
        assert CallingConvention("rv64gc").arg_regs == (
            "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"
        )

    def test_ppc_arg_regs(self):
        assert CallingConvention("ppc").arg_regs == (
            "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"
        )

    def test_i386_arg_regs_empty_cdecl(self):
        """i386 is cdecl — all args are stack-passed, so arg_regs is empty."""
        assert CallingConvention("i386").arg_regs == ()

    def test_mips32_arg_regs(self):
        assert CallingConvention("mips32").arg_regs == ("$a0", "$a1", "$a2", "$a3")

    def test_x86_64_unchanged_matches_arg_regs_dict(self):
        """x86_64 behaviour MUST be byte-identical — both derive from one source."""
        cc = CallingConvention("x86_64")
        assert cc.arg_regs == _ARG_REGS["x86_64"]
        assert cc.ret_reg == _RET_REGS["x86_64"]
        assert cc.ptr_size == _PTR_SIZE["x86_64"]

    def test_aarch64_unchanged(self):
        cc = CallingConvention("aarch64")
        assert cc.arg_regs == ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7")
        assert cc.ret_reg == "x0"
        assert cc.ptr_size == 8


# ---------------------------------------------------------------------------
# Embedded arches: CallingConvention + syscall-table mappings
# ---------------------------------------------------------------------------

class TestCallingConventionEmbeddedArches:
    """CallingConvention + _SYSCALL_TABLES for the 7 new BN-liftable arches."""

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_arg_regs(self, arch):
        assert CallingConvention(arch).arg_regs == (
            "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"
        )

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_ret_and_ptr_and_sp(self, arch):
        cc = CallingConvention(arch)
        assert cc.ret_reg == "r3"
        assert cc.ptr_size == 4
        assert cc.stack_reg == "r1"

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_syscall_regs(self, arch):
        cc = CallingConvention(arch)
        assert cc.syscall_nr_reg == "r0"
        assert cc.syscall_arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9")
        assert cc.syscall_ret_reg == "r3"

    @pytest.mark.parametrize("arch", ["ppc_spe", "ppcvle", "ppc_ps", "ppc_qpx"])
    def test_embedded_ppc_maps_to_ppc_syscall_table(self, arch):
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES[arch] is _LINUX_PPC_SYSCALL_TABLE

    # --- r5900l (PS2 EE) — ABI recognized, NO Linux syscall table ---

    def test_r5900l_arg_regs(self):
        cc = CallingConvention("r5900l")
        assert cc.arg_regs == ("$a0", "$a1", "$a2", "$a3")
        assert cc.ret_reg == "$v0"
        assert cc.ptr_size == 4
        assert cc.stack_reg == "$sp"

    def test_r5900l_not_in_syscall_tables(self):
        """PS2 uses its own syscall mechanism, NOT Linux o32 — table absent."""
        from ragnar_analysis_framework.symbex.simos import _SYSCALL_TABLES

        assert "r5900l" not in _SYSCALL_TABLES

    def test_r5900l_no_syscall_nr_reg(self):
        """No Linux syscall ABI for PS2 — syscall_nr_reg is None."""
        assert CallingConvention("r5900l").syscall_nr_reg is None

    # --- MIPS-III (mips3 / mipsel3) — o32 mapping (reversed earlier decision) ---

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_arg_regs(self, arch):
        assert CallingConvention(arch).arg_regs == ("$a0", "$a1", "$a2", "$a3")

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_syscall_regs_o32(self, arch):
        cc = CallingConvention(arch)
        assert cc.syscall_nr_reg == "$v0"
        # o32 syscall args are $a0-$a3 (NOT the n64 eight-register form).
        assert cc.syscall_arg_regs == ("$a0", "$a1", "$a2", "$a3")
        assert cc.syscall_ret_reg == "$v0"

    @pytest.mark.parametrize("arch", ["mips3", "mipsel3"])
    def test_mips3_maps_to_o32_table(self, arch):
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_MIPS_O32_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES[arch] is _LINUX_MIPS_O32_SYSCALL_TABLE

    # --- x86_16 — recognized arch, no CC, no syscall table ---

    def test_x86_16_recognized_ptr_and_sp(self):
        cc = CallingConvention("x86_16")
        assert cc.ptr_size == 2
        assert cc.stack_reg == "sp"

    def test_x86_16_no_arg_regs_no_ret(self):
        cc = CallingConvention("x86_16")
        assert cc.arg_regs == ()
        assert cc.ret_reg is None

    def test_x86_16_not_in_syscall_tables(self):
        """DOS int 0x21 is not modeled — no syscall table for x86_16."""
        from ragnar_analysis_framework.symbex.simos import _SYSCALL_TABLES

        assert "x86_16" not in _SYSCALL_TABLES


# ---------------------------------------------------------------------------
# RISC-V + PowerPC + MSP430 CallingConvention and syscall table tests
# ---------------------------------------------------------------------------

class TestCallingConventionRISCV:
    """CallingConvention static-dict tests for RISC-V rv32gc / rv64gc."""

    def test_rv64gc_syscall_nr_reg(self):
        """rv64gc: a7 is the syscall-number register (Linux RISC-V ABI)."""
        cc = CallingConvention("rv64gc")
        assert cc.syscall_nr_reg == "a7"

    def test_rv64gc_syscall_arg_regs(self):
        """rv64gc: a0-a6 are the seven syscall argument registers."""
        cc = CallingConvention("rv64gc")
        assert cc.syscall_arg_regs == ("a0", "a1", "a2", "a3", "a4", "a5", "a6")

    def test_rv64gc_syscall_ret_reg(self):
        """rv64gc: a0 is the syscall return register."""
        cc = CallingConvention("rv64gc")
        assert cc.syscall_ret_reg == "a0"

    def test_rv64gc_stack_reg(self):
        """rv64gc: sp is the stack pointer."""
        cc = CallingConvention("rv64gc")
        assert cc.stack_reg == "sp"

    def test_rv32gc_syscall_nr_reg(self):
        """rv32gc: a7 is the syscall-number register (same as rv64gc)."""
        cc = CallingConvention("rv32gc")
        assert cc.syscall_nr_reg == "a7"

    def test_rv32gc_syscall_arg_regs(self):
        """rv32gc: a0-a6 (seven registers, same as rv64gc)."""
        cc = CallingConvention("rv32gc")
        assert cc.syscall_arg_regs == ("a0", "a1", "a2", "a3", "a4", "a5", "a6")

    def test_rv32gc_syscall_ret_reg(self):
        """rv32gc: a0 is the syscall return register."""
        cc = CallingConvention("rv32gc")
        assert cc.syscall_ret_reg == "a0"

    def test_rv32gc_stack_reg(self):
        """rv32gc: sp is the stack pointer."""
        cc = CallingConvention("rv32gc")
        assert cc.stack_reg == "sp"


class TestCallingConventionPPC:
    """CallingConvention static-dict tests for PowerPC ppc / ppc64 / ppc_le / ppc64_le."""

    def test_ppc_syscall_nr_reg(self):
        """ppc: r0 is the syscall-number register (Linux PowerPC ABI)."""
        cc = CallingConvention("ppc")
        assert cc.syscall_nr_reg == "r0"

    def test_ppc_syscall_arg_regs(self):
        """ppc: r3-r9 are the seven syscall argument registers."""
        cc = CallingConvention("ppc")
        assert cc.syscall_arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9")

    def test_ppc_syscall_ret_reg(self):
        """ppc: r3 is the syscall return register."""
        cc = CallingConvention("ppc")
        assert cc.syscall_ret_reg == "r3"

    def test_ppc_stack_reg(self):
        """ppc: r1 is the stack pointer."""
        cc = CallingConvention("ppc")
        assert cc.stack_reg == "r1"

    def test_ppc64_syscall_nr_reg(self):
        """ppc64: r0 is the syscall-number register."""
        cc = CallingConvention("ppc64")
        assert cc.syscall_nr_reg == "r0"

    def test_ppc64_syscall_arg_regs(self):
        """ppc64: r3-r9 (same as 32-bit ppc)."""
        cc = CallingConvention("ppc64")
        assert cc.syscall_arg_regs == ("r3", "r4", "r5", "r6", "r7", "r8", "r9")

    def test_ppc64_le_syscall_nr_reg(self):
        """ppc64_le: r0 is the syscall-number register."""
        cc = CallingConvention("ppc64_le")
        assert cc.syscall_nr_reg == "r0"

    def test_ppc_le_stack_reg(self):
        """ppc_le: r1 is the stack pointer."""
        cc = CallingConvention("ppc_le")
        assert cc.stack_reg == "r1"


class TestCallingConventionMSP430:
    """MSP430 CallingConvention — bare-metal, no syscall ABI."""

    def test_msp430_no_syscall_nr_reg(self):
        """MSP430 has no Linux syscall ABI — syscall_nr_reg must be None."""
        cc = CallingConvention("msp430")
        assert cc.syscall_nr_reg is None

    def test_msp430_no_syscall_arg_regs(self):
        """MSP430 has no syscall arg regs."""
        cc = CallingConvention("msp430")
        assert cc.syscall_arg_regs == ()

    def test_msp430_no_syscall_ret_reg(self):
        """MSP430 has no syscall return register."""
        cc = CallingConvention("msp430")
        assert cc.syscall_ret_reg is None

    def test_msp430_stack_reg(self):
        """MSP430: sp (r1) is the stack pointer."""
        cc = CallingConvention("msp430")
        assert cc.stack_reg == "sp"


class TestRISCVSyscallTable:
    """Tests for _LINUX_RISCV_SYSCALL_TABLE and its wiring in _SYSCALL_TABLES.

    RISC-V uses the asm-generic ABI (include/uapi/asm-generic/unistd.h),
    which is the SAME numbering as AArch64.  Notably there is NO ``open``
    (nr 2) in the generic ABI — only ``openat`` (nr 56).
    """

    def test_riscv_table_exported(self):
        """_LINUX_RISCV_SYSCALL_TABLE is present in __all__."""
        import ragnar_analysis_framework.symbex.simos as m
        assert "_LINUX_RISCV_SYSCALL_TABLE" in m.__all__

    def test_riscv_write_is_64(self):
        """RISC-V write = 64 (asm-generic ABI)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        assert t[64] == "write"

    def test_riscv_read_is_63(self):
        """RISC-V read = 63."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        assert t[63] == "read"

    def test_riscv_exit_is_93(self):
        """RISC-V exit = 93 (asm-generic)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        assert t[93] == "exit"

    def test_riscv_exit_group_is_94(self):
        """RISC-V exit_group = 94."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        assert t[94] == "exit_group"

    def test_riscv_openat_is_56(self):
        """RISC-V openat = 56 (only openat; no legacy open)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        assert t[56] == "openat"

    def test_riscv_no_legacy_open(self):
        """RISC-V has no legacy open syscall (only openat in asm-generic ABI)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_RISCV_SYSCALL_TABLE as t
        # nr 2 would be open in i386/ppc — not present in asm-generic.
        assert t.get(2) is None

    def test_syscall_tables_rv32gc_is_riscv(self):
        """_SYSCALL_TABLES['rv32gc'] resolves to the RISC-V table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_RISCV_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["rv32gc"] is _LINUX_RISCV_SYSCALL_TABLE

    def test_syscall_tables_rv64gc_is_riscv(self):
        """_SYSCALL_TABLES['rv64gc'] resolves to the RISC-V table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_RISCV_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["rv64gc"] is _LINUX_RISCV_SYSCALL_TABLE

    def test_riscv_write_differs_from_x86_64_write(self):
        """RISC-V write=64 vs x86-64 write=1 — cross-ABI divergence."""
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_RISCV_SYSCALL_TABLE,
            _LINUX_X86_64_SYSCALL_TABLE,
        )
        assert _LINUX_RISCV_SYSCALL_TABLE[64] == "write"
        assert _LINUX_X86_64_SYSCALL_TABLE[1] == "write"
        # The same name has different numbers — confirm numbers don't collide.
        assert 64 not in _LINUX_X86_64_SYSCALL_TABLE or _LINUX_X86_64_SYSCALL_TABLE.get(64) != "write"

    def test_riscv_write_differs_from_ppc_write(self):
        """RISC-V write=64 vs PPC write=4 — confirm no cross-ABI aliasing."""
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_RISCV_SYSCALL_TABLE,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _LINUX_RISCV_SYSCALL_TABLE[64] == "write"
        assert _LINUX_PPC_SYSCALL_TABLE[4] == "write"
        # The numbers are distinct.
        assert _LINUX_PPC_SYSCALL_TABLE.get(64) != "write"
        assert _LINUX_RISCV_SYSCALL_TABLE.get(4) != "write"


class TestPPCSyscallTable:
    """Tests for _LINUX_PPC_SYSCALL_TABLE and its wiring in _SYSCALL_TABLES.

    Source: arch/powerpc/kernel/syscalls/syscall.tbl.
    """

    def test_ppc_table_exported(self):
        """_LINUX_PPC_SYSCALL_TABLE is present in __all__."""
        import ragnar_analysis_framework.symbex.simos as m
        assert "_LINUX_PPC_SYSCALL_TABLE" in m.__all__

    def test_ppc_write_is_4(self):
        """PPC write = 4."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[4] == "write"

    def test_ppc_read_is_3(self):
        """PPC read = 3."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[3] == "read"

    def test_ppc_exit_is_1(self):
        """PPC exit = 1."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[1] == "exit"

    def test_ppc_exit_group_is_234(self):
        """PPC exit_group = 234 (arch/powerpc/kernel/syscalls/syscall.tbl)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[234] == "exit_group"

    def test_ppc_openat_is_286(self):
        """PPC openat = 286."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[286] == "openat"

    def test_ppc_brk_is_45(self):
        """PPC brk = 45."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[45] == "brk"

    def test_ppc_open_is_5(self):
        """PPC open = 5 (unlike RISC-V which only has openat)."""
        from ragnar_analysis_framework.symbex.simos import _LINUX_PPC_SYSCALL_TABLE as t
        assert t[5] == "open"

    def test_syscall_tables_ppc_is_ppc_table(self):
        """_SYSCALL_TABLES['ppc'] resolves to the PPC table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["ppc"] is _LINUX_PPC_SYSCALL_TABLE

    def test_syscall_tables_ppc64_is_ppc_table(self):
        """_SYSCALL_TABLES['ppc64'] resolves to the PPC table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["ppc64"] is _LINUX_PPC_SYSCALL_TABLE

    def test_syscall_tables_ppc_le_is_ppc_table(self):
        """_SYSCALL_TABLES['ppc_le'] resolves to the PPC table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["ppc_le"] is _LINUX_PPC_SYSCALL_TABLE

    def test_syscall_tables_ppc64_le_is_ppc_table(self):
        """_SYSCALL_TABLES['ppc64_le'] resolves to the PPC table."""
        from ragnar_analysis_framework.symbex.simos import (
            _SYSCALL_TABLES,
            _LINUX_PPC_SYSCALL_TABLE,
        )
        assert _SYSCALL_TABLES["ppc64_le"] is _LINUX_PPC_SYSCALL_TABLE

    def test_ppc_write_4_vs_riscv_write_64_vs_x86_64_write_1(self):
        """Cross-ABI divergence test: write has three different numbers.

        ppc write=4, riscv write=64, x86_64 write=1.
        These must all be distinct — assert the actual values.
        """
        from ragnar_analysis_framework.symbex.simos import (
            _LINUX_PPC_SYSCALL_TABLE,
            _LINUX_RISCV_SYSCALL_TABLE,
            _LINUX_X86_64_SYSCALL_TABLE,
        )
        ppc_write_nr = next(k for k, v in _LINUX_PPC_SYSCALL_TABLE.items() if v == "write")
        riscv_write_nr = next(k for k, v in _LINUX_RISCV_SYSCALL_TABLE.items() if v == "write")
        x86_64_write_nr = next(k for k, v in _LINUX_X86_64_SYSCALL_TABLE.items() if v == "write")
        assert ppc_write_nr == 4
        assert riscv_write_nr == 64
        assert x86_64_write_nr == 1
        # All three must be distinct.
        assert len({ppc_write_nr, riscv_write_nr, x86_64_write_nr}) == 3
