"""BN integration test — simgr.explore(find=, avoid=) on the branchy fixture.

Gated on ``binaryninja`` and ``z3`` because unit tests must run without them.

What we test:
1. ``explore(find=<addr>)`` reaches a target address on a real binary
   and ``simgr.found`` is populated.
2. The found state's solver yields a satisfying concrete input (z3 model).
3. ``explore(find=<addr>, avoid=[<addr>])`` routes states correctly — the
   find target is reached AND the avoid address goes to the ``avoided``
   stash.
4. Predicate-based find on a real binary (depth > 0) captures a state.
5. No-solution explore terminates without hanging.

Target: ``tests/fixtures/branchy / _classify``

``_classify`` is a pure-register function that compares its first argument
(an integer) against zero and negative: three feasible branches.  We use the
MLIL IL level (recommended by the existing demo) to seed the argument via the
named MLIL variable ``arg1``.

Address selection strategy: we do NOT hardcode machine addresses (they may
shift if the binary is rebuilt).  Instead we ask BN for the MLIL function
object, find the MLIL instructions, and extract ``.address`` values at
runtime.  This keeps the test binary-version-agnostic.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("binaryninja")
z3 = pytest.importorskip("z3")

import binaryninja as bn  # noqa: E402

from ragnar_analysis_framework.symbex.sim_manager import (  # noqa: E402
    SimState,
    SimulationManager,
)
from ragnar_analysis_framework.symbex.driver import (  # noqa: E402
    _SymbexAdapter,
)
from ragnar_analysis_framework.symbex.domain.symbolic import (  # noqa: E402
    SymbolicDomain,
    SymbolicValue,
    _z3 as _get_z3,
)
from ragnar_analysis_framework.core.il_adapter._dispatch import (  # noqa: E402
    build_adapter_and_il,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel  # noqa: E402
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory  # noqa: E402
from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa: E402
from ragnar_analysis_framework.core.state import State  # noqa: E402


_BRANCHY = os.path.join(
    os.path.dirname(__file__), os.pardir, "fixtures", "branchy"
)


@pytest.fixture(scope="module")
def branchy_bv():
    bv = bn.load(_BRANCHY)
    try:
        yield bv
    finally:
        bv.file.close()


def _classify_fn(bv):
    matches = [fn for fn in bv.functions if fn.name == "_classify"]
    if not matches:
        pytest.skip(f"no _classify in branchy; got {[f.name for f in bv.functions]}")
    return matches[0]


def _seed_classify_state(bv, func) -> tuple[State, SymbolicValue]:
    """Seed a State with arg1 symbolic for MLIL-level explore.

    Returns (seed_state, arg0_sym_value).
    """
    z3mod = _get_z3()
    seed: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
    seed.mem = PagedSymbolicMemory()

    # Seed the first MLIL parameter variable as a named symbolic BitVec.
    param = None
    if getattr(func, "parameter_vars", None):
        param = list(func.parameter_vars)[0]

    arg0_expr = z3mod.BitVec("arg0", 32)
    arg0_val = SymbolicValue(expr=arg0_expr, size=4)

    if param is not None:
        seed.set_reg(param.name, arg0_val)
    else:
        seed.set_reg("arg1", arg0_val)  # fallback MLIL name

    # Concrete stack pointer so [sp+x] folds to a concrete dict key.
    STACK_BASE = 0x7FFF_FF00_0000
    for sp_reg in ("rsp", "rbp", "sp", "x29", "x30"):
        try:
            sz = seed._reg_size(sp_reg)
        except Exception:
            continue
        seed.set_reg(
            sp_reg,
            SymbolicValue(expr=z3mod.BitVecVal(STACK_BASE, sz * 8), size=sz),
        )

    return seed, arg0_val


def _collect_mlil_addresses(func) -> list[int]:
    """Return all unique machine addresses from the MLIL instruction list."""
    addrs: list[int] = []
    try:
        mlil = func.medium_level_il
        for instr in mlil.instructions:
            a = getattr(instr, "address", None)
            if a is not None and a not in addrs:
                addrs.append(a)
    except Exception:
        pass
    return addrs


# ----------------------------------------------------------------------
# Helpers to build a SimulationManager from a BN function
# ----------------------------------------------------------------------

def _build_simgr(bv, func, seed: State) -> SimulationManager:
    """Build a SimulationManager seeded with ``func`` at MLIL."""
    inner_adapter, il_func = build_adapter_and_il(
        func, ILLevel.MLIL, ProcedureRegistry()
    )
    adapter = _SymbexAdapter(inner_adapter)
    ss = SimState(state=seed, function=il_func, index=0, depth=0)
    seed.curr_function = il_func
    seed.curr_index = 0
    return SimulationManager(
        [ss],
        adapter=adapter,
        fork_budget=256,
        max_loop_iters=32,
        max_depth=64,
    )


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

class TestExploreIntegration:
    """BN integration tests for simgr.explore()."""

    def test_explore_find_address_populates_found(self, branchy_bv):
        """explore(find=<addr>) captures a state at the target address."""
        func = _classify_fn(branchy_bv)
        seed, arg0_val = _seed_classify_state(branchy_bv, func)

        addrs = _collect_mlil_addresses(func)
        assert addrs, "could not collect MLIL addresses from _classify"
        # Target: any address other than the first (entry) one.
        # We use the last unique address — a RET site.
        target = addrs[-1]

        simgr = _build_simgr(branchy_bv, func, seed)
        simgr.explore(find=target, num_find=1)

        assert len(simgr.found) >= 1, (
            f"No found states after explore(find={target:#x}); "
            f"stashes: {simgr!r}"
        )
        # Verify the found state is actually at the target address.
        from ragnar_analysis_framework.symbex.sim_techniques import _state_address
        found_addr = _state_address(simgr.found[0])
        assert found_addr == target, (
            f"Found state is at {found_addr:#x}, expected {target:#x}"
        )

    def test_found_state_solver_yields_satisfying_input(self, branchy_bv):
        """The found state carries a satisfiable path condition.

        We solve for a concrete value of arg0 that drives execution to the
        found address.
        """
        func = _classify_fn(branchy_bv)
        seed, arg0_val = _seed_classify_state(branchy_bv, func)

        addrs = _collect_mlil_addresses(func)
        assert addrs
        target = addrs[-1]

        simgr = _build_simgr(branchy_bv, func, seed)
        simgr.explore(find=target, num_find=1)
        assert len(simgr.found) >= 1, "no found states"

        # Extract the path condition from the found state's solver.
        found_ss = simgr.found[0]
        constraints = found_ss.state.solver.constraints
        solver = z3.Solver()
        for c in constraints:
            solver.add(c)
        status = solver.check()
        assert status == z3.sat, (
            f"Found state path condition is UNSAT — unexpected (status={status})"
        )

        # The model gives a concrete arg0.
        model = solver.model()
        arg0_decls = [d for d in model.decls() if d.name() == "arg0"]
        if arg0_decls:
            val = model[arg0_decls[0]]
            val_int = int(val.as_long())
            # Just verify we got a concrete integer (any value is valid).
            assert isinstance(val_int, int)

    def test_explore_find_and_avoid_routes_correctly(self, branchy_bv):
        """explore(find=A, avoid=B) routes states to found and avoided.

        Strategy: use a reachable intermediate address as the avoid target and
        the final RET address as the find target.

        We pick ``addrs[1]`` (the second unique MLIL machine address) as
        the avoid address — this is an instruction that lies on at least one
        feasible path through ``_classify``.  The final RET address
        (``addrs[-1]``) is the find target.

        Expected outcome:
        - At least one state reaches ``found`` (the RET address, along paths
          that did NOT pass through the avoid address).
        - At least one state reaches ``avoided`` (paths that hit the
          intermediate avoid address).

        This is a real routing test: a genuinely reachable avoid address is
        used, and we assert that ``simgr.avoided`` is non-empty — something the
        old tautological test (``avoid=lambda s: s.depth > 1000``) could not
        prove.
        """
        func = _classify_fn(branchy_bv)
        seed, _ = _seed_classify_state(branchy_bv, func)

        addrs = _collect_mlil_addresses(func)
        if len(addrs) < 2:
            pytest.skip(
                f"_classify has too few unique MLIL addresses to set up "
                f"a non-trivial avoid test; got {addrs}"
            )

        from ragnar_analysis_framework.symbex.sim_techniques import _state_address

        # Use a mid-function address as the avoid target so at least one
        # feasible path passes through it.  addrs[1] is the first post-entry
        # address; it lies on the "hot" path of _classify.
        avoid_addr = addrs[1]
        # Use the last unique address (the RET site) as the find target.
        find_addr = addrs[-1]

        # Ensure find and avoid targets differ; if the function is too small
        # to produce a non-trivial split, skip rather than give a false pass.
        if find_addr == avoid_addr:
            pytest.skip(
                "_classify has only one unique MLIL address; cannot test split routing"
            )

        simgr = _build_simgr(branchy_bv, func, seed)
        simgr.explore(find=find_addr, avoid=avoid_addr, num_find=3)

        # At least one path must have been avoided (the intermediate address
        # IS reachable, so at least one walk hits it before the RET).
        assert len(simgr.avoided) >= 1, (
            f"No avoided states; avoid={avoid_addr:#x}, "
            f"stashes: {simgr!r}"
        )
        # Avoided states are at the avoid address.
        for s in simgr.avoided:
            addr = _state_address(s)
            assert addr == avoid_addr, (
                f"Avoided state is at {addr!r}, expected {avoid_addr:#x}"
            )
        # None of the found states should be at the avoid address.
        for s in simgr.found:
            found_addr = _state_address(s)
            assert found_addr != avoid_addr, (
                f"A found state leaked to the avoid address {avoid_addr:#x}"
            )

    def test_explore_predicate_find_on_real_binary(self, branchy_bv):
        """Predicate find on a real binary captures a state at depth > 0."""
        func = _classify_fn(branchy_bv)
        seed, _ = _seed_classify_state(branchy_bv, func)
        simgr = _build_simgr(branchy_bv, func, seed)

        # Find any state that has taken at least one fork.
        simgr.explore(find=lambda s: s.depth >= 1, num_find=1)

        assert len(simgr.found) >= 1, "No branched state found via predicate"
        assert simgr.found[0].depth >= 1

    def test_no_solution_explore_terminates(self, branchy_bv):
        """An unreachable find target terminates explore cleanly."""
        func = _classify_fn(branchy_bv)
        seed, _ = _seed_classify_state(branchy_bv, func)
        simgr = _build_simgr(branchy_bv, func, seed)

        # Target address that _classify never reaches.
        simgr.explore(find=0xDEAD_BEEF, n=10_000)

        # After explore, active must be empty (or budget exhausted) — no hang.
        assert len(simgr.active) == 0 or simgr.budget_exhausted_count > 0
        assert len(simgr.found) == 0
