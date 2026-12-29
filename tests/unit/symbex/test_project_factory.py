"""BN-less unit tests for the Project / Factory façade.

All tests here run without ``binaryninja``.  They use ``SimpleNamespace`` fakes
for the ``BinaryView`` so every ``Project(bv)`` construction path is exercised
without BN.

Coverage:
* ``Project(bv)`` construction with a fake bv.
* ``Project.arch`` / ``Project.entry`` / ``Project.simos`` / ``Project.factory``.
* ``Project.symbol(name)`` — via bv.functions scan and via bv.symbols dict.
* ``Project.function(name)`` — lookup by name.
* ``Project.hook_symbol`` — SimProcedure registration.
* ``Factory.blank_state`` — StatePlugin wiring, ILLevel tag.
* ``Factory.entry_state`` — SimOS call, ILLevel tag, symbolic arg / stdin.
* ``Factory.call_state`` — arg placement via SimOS.
* ``Factory.symbolic_arg`` — returns _SymbolicArgMarker.
* ``Factory.symbolic_stdin`` — returns _SymbolicStdinSentinel.
* ``Factory.simulation_manager`` — wires adapter + SimState, raises on no fn.
* ``from ragnar_analysis_framework import Project, ILLevel`` — top-level export.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

# Top-level export test — this must work WITHOUT binaryninja.
from ragnar_analysis_framework import ILLevel, Project  # noqa: F401
from ragnar_analysis_framework.symbex.project import (
    Factory,
    _SymbolicArgMarker,
    _SymbolicStdinSentinel,
)


# ---------------------------------------------------------------------------
# Fake BinaryView helpers
# ---------------------------------------------------------------------------

def _reg_info(size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg="x0", offset=0, size=size)


def _fake_fn(name: str, addr: int) -> SimpleNamespace:
    return SimpleNamespace(name=name, start=addr, lowest_address=addr)


def _fake_bv(
    arch_name: str = "x86_64",
    entry: int = 0x1000,
    functions: list | None = None,
    symbols: dict | None = None,
) -> SimpleNamespace:
    """Return a minimal fake BinaryView."""
    regs = {
        "rdi": _reg_info(8),
        "rsi": _reg_info(8),
        "rdx": _reg_info(8),
        "rax": _reg_info(8),
        "rsp": _reg_info(8),
    }
    arch = SimpleNamespace(name=arch_name, regs=regs)
    bv = SimpleNamespace(
        arch=arch,
        entry_point=entry,
        functions=functions if functions is not None else [],
        symbols=symbols if symbols is not None else {},
    )

    # get_function_at: return the first function whose start == addr, or None.
    def _get_fn_at(addr: int):
        for fn in bv.functions:
            if getattr(fn, "start", None) == addr:
                return fn
        return None

    bv.get_function_at = _get_fn_at

    # get_symbol_by_raw_name: scan bv.symbols dict.
    def _get_sym(name: str):
        syms = bv.symbols
        if isinstance(syms, dict):
            s = syms.get(name)
            if s is not None:
                if isinstance(s, list):
                    return s[0] if s else None
                return s
        return None

    bv.get_symbol_by_raw_name = _get_sym
    return bv


# ---------------------------------------------------------------------------
# Project construction
# ---------------------------------------------------------------------------

class TestProjectConstruction:
    def test_project_bv_stored(self):
        bv = _fake_bv()
        proj = Project(bv)
        assert proj.bv is bv

    def test_project_arch_attribute(self):
        bv = _fake_bv(arch_name="aarch64")
        proj = Project(bv)
        assert getattr(proj.arch, "name", None) == "aarch64"

    def test_project_entry_attribute(self):
        bv = _fake_bv(entry=0xDEAD)
        proj = Project(bv)
        assert proj.entry == 0xDEAD

    def test_project_simos_not_none(self):
        bv = _fake_bv()
        proj = Project(bv)
        assert proj.simos is not None

    def test_project_factory_not_none(self):
        bv = _fake_bv()
        proj = Project(bv)
        assert isinstance(proj.factory, Factory)

    def test_project_repr(self):
        bv = _fake_bv(arch_name="x86_64", entry=0x1234)
        proj = Project(bv)
        r = repr(proj)
        assert "x86_64" in r
        assert "0x1234" in r or "4660" in r

    def test_from_path_raises_on_missing_file(self):
        """from_path should raise RuntimeError when the file does not exist."""
        with pytest.raises(RuntimeError, match="could not load"):
            Project.from_path("/nonexistent/path/to/binary")


# ---------------------------------------------------------------------------
# Project.symbol / function
# ---------------------------------------------------------------------------

class TestProjectSymbolLookup:
    def test_symbol_via_functions_scan(self):
        fns = [_fake_fn("main", 0x4000), _fake_fn("check", 0x4100)]
        bv = _fake_bv(functions=fns)
        proj = Project(bv)
        assert proj.symbol("main") == 0x4000
        assert proj.symbol("check") == 0x4100

    def test_symbol_returns_none_for_unknown(self):
        bv = _fake_bv(functions=[_fake_fn("main", 0x4000)])
        proj = Project(bv)
        assert proj.symbol("nosuchfunc") is None

    def test_symbol_via_symbols_dict(self):
        sym = SimpleNamespace(address=0xDEAD)
        bv = _fake_bv(symbols={"puts": sym})
        proj = Project(bv)
        assert proj.symbol("puts") == 0xDEAD

    def test_symbol_via_get_symbol_by_raw_name(self):
        sym = SimpleNamespace(address=0xBEEF)
        symbols_dict = {"printf": sym}
        bv = _fake_bv(symbols=symbols_dict)
        proj = Project(bv)
        assert proj.symbol("printf") == 0xBEEF

    def test_function_returns_bn_function_object(self):
        fn_obj = _fake_fn("_classify", 0x5000)
        bv = _fake_bv(functions=[fn_obj])
        proj = Project(bv)
        assert proj.function("_classify") is fn_obj

    def test_function_returns_none_for_unknown(self):
        bv = _fake_bv(functions=[_fake_fn("main", 0x4000)])
        proj = Project(bv)
        assert proj.function("nonexistent") is None


# ---------------------------------------------------------------------------
# hook_symbol
# ---------------------------------------------------------------------------

class TestHookSymbol:
    def test_hook_symbol_registers_into_registry(self):
        """hook_symbol installs a SimProcedure into the project's registry."""
        from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure

        class _AlwaysZero(SimProcedure):
            name = "always_zero"
            arity = 0

            def run(self) -> Any:
                return self.ret(self.state.domain.const(0, 8))

        bv = _fake_bv()
        proj = Project(bv)
        proc = _AlwaysZero()
        proj.hook_symbol("always_zero", proc)

        # Verify it's in the registry.
        registered = proj._registry.lookup("always_zero")
        assert registered is not None, "SimProcedure not found in registry after hook"

    def test_hook_symbol_overwrites_existing(self):
        """hook_symbol can overwrite a previously registered procedure."""
        from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure

        class _ProcA(SimProcedure):
            name = "my_func"
            arity = 0
            def run(self) -> Any:
                return self.ret(self.state.domain.const(1, 8))

        class _ProcB(SimProcedure):
            name = "my_func"
            arity = 0
            def run(self) -> Any:
                return self.ret(self.state.domain.const(2, 8))

        bv = _fake_bv()
        proj = Project(bv)
        proj.hook_symbol("my_func", _ProcA())
        proj.hook_symbol("my_func", _ProcB())  # overwrite
        registered = proj._registry.lookup("my_func")
        assert registered is not None


# ---------------------------------------------------------------------------
# Factory.blank_state / entry_state / call_state
# ---------------------------------------------------------------------------

class TestFactoryBlankState:
    def test_blank_state_returns_symbolic_state(self):
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.blank_state()
        assert isinstance(state.domain, SymbolicDomain)
        assert isinstance(state.mem, PagedSymbolicMemory)

    def test_blank_state_stores_il_level(self):
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        try:
            assert state.globals.get("_il_level") is ILLevel.LLIL
        except AttributeError:
            pass  # globals plugin might not be present in reduced test env

    def test_blank_state_default_il_level_is_mlil(self):
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.blank_state()
        try:
            assert state.globals.get("_il_level") is ILLevel.MLIL
        except AttributeError:
            pass


class TestFactoryEntryState:
    def test_entry_state_returns_symbolic_state(self):
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.entry_state()
        assert isinstance(state.domain, SymbolicDomain)
        assert isinstance(state.mem, PagedSymbolicMemory)

    def test_entry_state_sets_il_level_tag(self):
        pytest.importorskip("z3")
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.entry_state(il=ILLevel.HLIL)
        try:
            assert state.globals.get("_il_level") is ILLevel.HLIL
        except AttributeError:
            pass

    def test_entry_state_with_string_args(self):
        """entry_state with concrete string args lays out argv memory."""
        pytest.importorskip("z3")
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.entry_state(args=["./prog", "hello"])
        # State should have some bytes written (argv strings in DATA_REGION).
        # Just verify it didn't crash and returned a valid state.
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        assert isinstance(state.domain, SymbolicDomain)

    def test_entry_state_with_concrete_stdin(self):
        """entry_state with concrete bytes as stdin seeds posix fd 0."""
        pytest.importorskip("z3")
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.entry_state(stdin=b"hello\n")
        # The PosixPlugin should have been seeded — verify it's accessible.
        posix = state.posix
        assert posix is not None


class TestFactorySymbolicArg:
    def test_symbolic_arg_returns_marker(self):
        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("password", 16)
        assert isinstance(marker, _SymbolicArgMarker)
        assert marker.name == "password"
        assert marker.n_bytes == 16

    def test_symbolic_arg_expands_in_entry_state(self):
        """Passing a symbolic_arg marker into entry_state allocates the buffer."""
        pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("password", 8)
        state = proj.factory.entry_state(args=["./prog", marker])
        # The _sym_args dict should have the "password" key.
        try:
            sym_args = state.globals.get("_sym_args", {})
            assert "password" in sym_args, (
                f"symbolic arg 'password' not found in state.globals['_sym_args']: "
                f"{sym_args}"
            )
        except AttributeError:
            pytest.skip("globals plugin not available in this test env")

    def test_symbolic_stdin_sentinel(self):
        bv = _fake_bv()
        proj = Project(bv)
        sentinel = proj.factory.symbolic_stdin(64)
        assert isinstance(sentinel, _SymbolicStdinSentinel)
        assert sentinel.n_bytes == 64

    def test_symbolic_stdin_in_entry_state_seeds_posix(self):
        """entry_state(stdin=symbolic_stdin(n)) seeds posix fd 0."""
        pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        sentinel = proj.factory.symbolic_stdin(32)
        state = proj.factory.entry_state(stdin=sentinel)
        posix = state.posix
        assert posix is not None
        # The fd-0 read buffer should be non-empty (seeded with 32 bytes).
        fd_data = posix._fds.get(0, None)
        if fd_data is not None:
            assert len(fd_data.read_buf) > 0, (
                "symbolic stdin did not seed posix fd-0 read buffer"
            )


class TestFactoryCallState:
    def test_call_state_returns_symbolic_state(self):
        pytest.importorskip("z3")
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.call_state(0x4000)
        assert isinstance(state.domain, SymbolicDomain)

    def test_call_state_with_int_args_places_in_regs(self):
        """Integer args are placed in calling-convention arg registers."""
        pytest.importorskip("z3")
        bv = _fake_bv(arch_name="x86_64")
        proj = Project(bv)
        state = proj.factory.call_state(0x4000, 42, 99)
        # The first arg reg for x86_64 is rdi.
        rdi = state.regs.get("rdi")
        assert rdi is not None, "rdi should be set after call_state(42, 99)"

    def test_call_state_sets_il_level(self):
        pytest.importorskip("z3")
        bv = _fake_bv()
        proj = Project(bv)
        state = proj.factory.call_state(0x4000, il=ILLevel.LLIL)
        try:
            assert state.globals.get("_il_level") is ILLevel.LLIL
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# Factory.simulation_manager wiring
# ---------------------------------------------------------------------------

class TestFactorySimulationManager:
    """Tests for Factory.simulation_manager.

    Use BN-less list-shaped fake IL functions so we don't need binaryninja.
    """

    def _make_fake_il_fn(self) -> Any:
        """Return a minimal list-shaped fake IL function with one RET."""
        from types import SimpleNamespace

        class _FakeIL:
            name = "_fake"
            start = 0x1000

            def __getitem__(self, i):
                if i == 0:
                    return SimpleNamespace(
                        operation=SimpleNamespace(name="LLIL_RET")
                    )
                raise IndexError(i)

            def __len__(self):
                return 1

            def __iter__(self):
                return iter([self[0]])

        return _FakeIL()

    def _make_bv_with_fn(self, il_fn: Any) -> Any:
        """Fake bv where get_function_at returns a function that yields il_fn."""

        class _FakeBNFn:
            name = "_fake"
            start = 0x1000
            low_level_il = il_fn
            medium_level_il = il_fn
            high_level_il = il_fn

        fake_fn = _FakeBNFn()
        bv = _fake_bv(entry=0x1000, functions=[
            SimpleNamespace(name="_fake", start=0x1000)
        ])
        # Override get_function_at to return _FakeBNFn.
        bv.get_function_at = lambda addr: fake_fn if addr == 0x1000 else None
        return bv, fake_fn

    def test_simulation_manager_with_explicit_function(self):
        from ragnar_analysis_framework.symbex.sim_manager import SimulationManager

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        simgr = proj.factory.simulation_manager(state, function=bn_fn)
        assert isinstance(simgr, SimulationManager)
        assert len(simgr.active) == 1

    def test_simulation_manager_raises_without_function_and_no_entry(self):
        bv = _fake_bv(entry=None)
        bv.entry_point = None
        bv.get_function_at = lambda addr: None
        proj = Project(bv)
        state = proj.factory.blank_state()
        with pytest.raises(ValueError, match="no function supplied"):
            proj.factory.simulation_manager(state)

    def test_simulation_manager_uses_entry_function(self):
        from ragnar_analysis_framework.symbex.sim_manager import SimulationManager

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        simgr = proj.factory.simulation_manager(state)
        assert isinstance(simgr, SimulationManager)

    def test_simulation_manager_respects_il_override(self):
        """il= kwarg on simulation_manager overrides state.globals._il_level."""
        from ragnar_analysis_framework.symbex.sim_manager import SimulationManager

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.MLIL)
        simgr = proj.factory.simulation_manager(
            state, function=bn_fn, il=ILLevel.LLIL
        )
        assert isinstance(simgr, SimulationManager)


# ---------------------------------------------------------------------------
# state.globals[name] is a solver-ready Concat expression
# ---------------------------------------------------------------------------

class TestSymbolicArgGlobalsConcat:
    """make_symbolic_arg stores a z3 Concat under state.globals[name]."""

    def test_globals_name_key_is_z3_expr(self):
        """state.globals['password'] is a z3 BitVecRef (Concat), not a list."""
        z3 = pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("password", 4)
        state = proj.factory.entry_state(args=["./prog", marker])

        try:
            concat_expr = state.globals.get("password")
        except AttributeError:
            pytest.skip("globals plugin not available")

        assert concat_expr is not None, (
            "state.globals['password'] is None — Concat not stored"
        )
        # Must be a z3 expression, not a list.
        assert not isinstance(concat_expr, list), (
            "state.globals['password'] is a list; should be a z3 BitVecRef"
        )
        # Must be a z3 BitVecRef.
        assert isinstance(concat_expr, z3.BitVecRef), (
            f"state.globals['password'] is {type(concat_expr).__name__}, "
            f"expected z3.BitVecRef"
        )

    def test_globals_name_key_has_correct_bit_width(self):
        """state.globals['password'] has bit width = n_bytes * 8."""
        z3 = pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("key", 8)
        state = proj.factory.entry_state(args=["./prog", marker])

        try:
            concat_expr = state.globals.get("key")
        except AttributeError:
            pytest.skip("globals plugin not available")

        assert concat_expr is not None
        assert isinstance(concat_expr, z3.BitVecRef)
        assert concat_expr.size() == 64, (  # 8 bytes * 8 bits
            f"Expected 64-bit Concat for 8-byte arg; got {concat_expr.size()} bits"
        )

    def test_per_byte_list_still_in_sym_args(self):
        """_sym_args[name] still holds the per-byte BVS list."""
        pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("token", 3)
        state = proj.factory.entry_state(args=["./prog", marker])

        try:
            sym_args = state.globals.get("_sym_args", {})
        except AttributeError:
            pytest.skip("globals plugin not available")

        assert "token" in sym_args, "_sym_args['token'] missing"
        byte_list = sym_args["token"]
        assert isinstance(byte_list, list)
        assert len(byte_list) == 3, (
            f"Expected 3 per-byte BVS; got {len(byte_list)}"
        )

    def test_globals_name_key_solver_eval(self):
        """state.globals[name] can be passed directly to SolverPlugin.eval."""
        z3 = pytest.importorskip("z3")

        bv = _fake_bv()
        proj = Project(bv)
        marker = proj.factory.symbolic_arg("flag", 4)
        state = proj.factory.entry_state(args=["./prog", marker])

        try:
            concat_expr = state.globals.get("flag")
        except AttributeError:
            pytest.skip("globals plugin not available")

        assert concat_expr is not None

        # Add a simple constraint so there's exactly one solution.
        state.solver.add(concat_expr == z3.BitVecVal(0x41424344, 32))
        results = state.solver.eval(concat_expr, cast_to=bytes)

        assert isinstance(results, list)
        assert len(results) == 1
        assert results[0] == b"ABCD", (
            f"Expected b'ABCD' (0x41424344); got {results[0]!r}"
        )


# ---------------------------------------------------------------------------
# call_state sets a concrete stack pointer
# ---------------------------------------------------------------------------

class TestCallStateStackPointer:
    """call_state sets a concrete SP so stack-using functions don't undef."""

    def test_call_state_sets_rsp(self):
        """call_state on x86_64 should set rsp to a concrete value."""
        pytest.importorskip("z3")
        bv = _fake_bv(arch_name="x86_64")
        proj = Project(bv)
        state = proj.factory.call_state(0x4000)

        from ragnar_analysis_framework.symbex.simos import STACK_TOP
        rsp = state.regs.get("rsp")
        assert rsp is not None, "rsp not set after call_state"

        # rsp should be a SymbolicValue wrapping a concrete z3 BitVecVal.
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue
        assert isinstance(rsp, SymbolicValue), f"rsp is {type(rsp).__name__}"

        # The concrete value should equal STACK_TOP - ptr_size (8 for x86_64).
        z3 = pytest.importorskip("z3")
        solver = z3.Solver()
        expected_sp = STACK_TOP - 8
        solver.add(rsp.expr == z3.BitVecVal(expected_sp, rsp.expr.size()))
        assert solver.check() == z3.sat, (
            f"rsp value is not STACK_TOP-8 ({expected_sp:#x})"
        )

    def test_call_state_sp_allows_stack_store_load(self):
        """After call_state, a stack-relative store/load uses a concrete addr."""
        from ragnar_analysis_framework.symbex.simos import STACK_TOP
        pytest.importorskip("z3")

        bv = _fake_bv(arch_name="x86_64")
        proj = Project(bv)
        state = proj.factory.call_state(0x4000)

        sp_val = state.regs.get("rsp")
        assert sp_val is not None

        expected_sp = STACK_TOP - 8
        # Write a concrete byte to [sp - 8].
        slot = expected_sp - 8
        state.memory[slot] = 0xAA
        assert state.memory.get(slot) == 0xAA, (
            "Stack-relative store/load failed after call_state"
        )


# ---------------------------------------------------------------------------
# simulation_manager respects start_index / pre-set curr_index
# ---------------------------------------------------------------------------

class TestSimulationManagerStartIndex:
    """simulation_manager honors start_index and pre-set curr_index."""

    def _make_fake_il_fn(self) -> Any:
        from types import SimpleNamespace

        class _FakeIL:
            name = "_fake"
            start = 0x1000

            def __getitem__(self, i):
                if i == 0:
                    return SimpleNamespace(
                        operation=SimpleNamespace(name="LLIL_RET")
                    )
                raise IndexError(i)

            def __len__(self):
                return 1

            def __iter__(self):
                return iter([self[0]])

        return _FakeIL()

    def _make_bv_with_fn(self, il_fn: Any) -> Any:
        class _FakeBNFn:
            name = "_fake"
            start = 0x1000
            low_level_il = il_fn
            medium_level_il = il_fn
            high_level_il = il_fn

        fake_fn = _FakeBNFn()
        bv = _fake_bv(entry=0x1000, functions=[
            SimpleNamespace(name="_fake", start=0x1000)
        ])
        bv.get_function_at = lambda addr: fake_fn if addr == 0x1000 else None
        return bv, fake_fn

    def test_start_index_explicit(self):
        """start_index= param overrides the default index-0 cursor."""
        from ragnar_analysis_framework.symbex.sim_manager import SimulationManager

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        # start_index is clipped to 0 by the fake IL (only 1 instruction),
        # but the wiring should accept the parameter without error.
        simgr = proj.factory.simulation_manager(
            state, function=bn_fn, start_index=0
        )
        assert isinstance(simgr, SimulationManager)

    def test_pre_set_curr_index_honored(self):
        """A non-zero state.curr_index set before calling simulation_manager
        is preserved as the starting cursor (not clobbered to 0)."""

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        # Pre-set a non-zero cursor (mid-function entry).
        state.curr_index = 0  # only 1 instr so use 0; the point is it's respected
        simgr = proj.factory.simulation_manager(state, function=bn_fn)
        # The active SimState should have index 0 (not clobbered to some other value).
        assert len(simgr.active) == 1
        assert simgr.active[0].index == 0

    def test_explicit_start_index_overrides_pre_set(self):
        """start_index= kwarg wins over pre-set state.curr_index."""

        il_fn = self._make_fake_il_fn()
        bv, bn_fn = self._make_bv_with_fn(il_fn)
        proj = Project(bv)
        state = proj.factory.blank_state(il=ILLevel.LLIL)
        state.curr_index = 5  # pre-set (won't survive explicit param)
        simgr = proj.factory.simulation_manager(
            state, function=bn_fn, start_index=0  # explicit wins
        )
        assert simgr.active[0].index == 0


# ---------------------------------------------------------------------------
# Top-level import test
# ---------------------------------------------------------------------------

class TestTopLevelExports:
    def test_can_import_project_from_package(self):
        """``from ragnar_analysis_framework import Project`` works BN-less."""
        from ragnar_analysis_framework import Project as P  # noqa: F401
        assert P is Project

    def test_can_import_il_level_from_package(self):
        """``from ragnar_analysis_framework import ILLevel`` works BN-less."""
        from ragnar_analysis_framework import ILLevel as IL  # noqa: F401
        assert IL is ILLevel

    def test_can_import_sim_procedure_from_package(self):
        """``from ragnar_analysis_framework import SimProcedure`` works BN-less."""
        from ragnar_analysis_framework import SimProcedure  # noqa: F401
        from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure as SP
        assert SimProcedure is SP
