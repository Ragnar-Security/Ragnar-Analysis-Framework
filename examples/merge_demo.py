#!/usr/bin/env python
"""Control path explosion by merging states with ``SimulationManager.merge``.

    uv run --extra symbex python examples/merge_demo.py
    uv run --extra symbex python examples/merge_demo.py --bn-less

States at the same instruction are folded into one. A fresh boolean guard
``g`` is created, every register or memory cell that differs becomes
``If(g, a, b)``, and the path conditions become ``Implies(g, pc_a)``,
``Implies(Not(g), pc_b)`` and ``Or(pc_a, pc_b)``. No precision is lost.
Merging is explicit: ``run`` and ``step`` never merge on their own.

The first part builds two states by hand and checks those properties. The
second part needs Binary Ninja: it runs the paths of ``_classify`` in the
bundled ``branchy`` fixture to the last instruction and merges them there.
"""

from __future__ import annotations

import argparse
import sys


# ---------------------------------------------------------------------------
# BN-availability guard.
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# BN-less demo — always runnable, exercises the soundness properties.
# ---------------------------------------------------------------------------
def run_bnless_demo() -> None:
    """Demonstrate merge soundness without Binary Ninja."""
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:
        print("z3-solver not installed — cannot run BN-less demo.")
        print("Install it with: uv sync --extra symbex")
        return

    from dataclasses import dataclass
    from types import SimpleNamespace

    from ragnar_analysis_framework.symbex.sim_manager import (
        SimState,
        SimulationManager,
    )
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue, SymbolicDomain
    from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
    from ragnar_analysis_framework.core.state import State

    def _bv():
        return SimpleNamespace(
            arch=SimpleNamespace(
                name="aarch64",
                regs={
                    "x0": SimpleNamespace(full_width_reg="x0", offset=0, size=8),
                }
            ),
            get_function_at=lambda addr: None,
        )

    @dataclass
    class _Fn:
        instructions: list
        name: str = "demo"
        start: int = 0x1000

        def __getitem__(self, i):
            return self.instructions[i]

        def __len__(self):
            return len(self.instructions)

    from ragnar_analysis_framework.core.procedures import ProcedureRegistry
    from ragnar_analysis_framework.symbex.driver import _SymbexAdapter
    from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter

    def _fresh_state():
        state: State[SymbolicValue] = State(bv=_bv(), domain=SymbolicDomain())
        state.mem = PagedSymbolicMemory()
        return state

    print("=" * 60)
    print("Merge soundness demo (no Binary Ninja)")
    print("=" * 60)

    fn = _Fn([SimpleNamespace(operation=SimpleNamespace(name="LLIL_RET"))])
    inner = LLILAdapter(registry=ProcedureRegistry())
    adapter = _SymbexAdapter(inner)

    x = z3.BitVec("x", 32)

    # Build state A: x == 1 (true branch of some IF)
    ss_a = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
    ss_a.state.regs["x0"] = SymbolicValue(expr=x, size=4)
    ss_a.state.solver.add(x == 1)

    # Build state B: x == 2 (false branch of the same IF)
    ss_b = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
    ss_b.state.regs["x0"] = SymbolicValue(expr=x, size=4)
    ss_b.state.solver.add(x == 2)

    print(f"State A: x == 1  (SAT: {ss_a.state.solver.satisfiable()})")
    print(f"State B: x == 2  (SAT: {ss_b.state.solver.satisfiable()})")

    # Merge via simgr.merge()
    simgr = SimulationManager([], adapter=adapter)
    simgr.stashes["active"] = [ss_a, ss_b]
    simgr.merge()

    merged_ss = simgr.active[0]
    print(f"\nAfter merge: {len(simgr.active)} state(s) in active stash")
    print(f"Merged state SAT: {merged_ss.state.solver.satisfiable()}")

    # Find the guard variable (pattern: __merge_guard_N__).
    guard_expr = None
    import re
    for c in merged_ss.state.solver.constraints:
        m = re.search(r"__merge_guard_\d+__", c.sexpr())
        if m:
            guard_expr = z3.Bool(m.group(0))
            print(f"Guard variable: {m.group(0)}")
            break

    assert guard_expr is not None, "No guard found in merged constraints"

    # Prove: under g=True, x == 1 (A's branch).
    s_true = z3.Solver()
    for c in merged_ss.state.solver.constraints:
        s_true.add(c)
    s_true.add(guard_expr)
    assert s_true.check() == z3.sat
    val_true = s_true.model().eval(x, model_completion=True).as_long()
    print(f"\nUnder guard=True  (A's branch): x = {val_true}  (expected 1)")
    assert val_true == 1, f"Expected 1, got {val_true}"

    # Prove: under g=False, x == 2 (B's branch).
    s_false = z3.Solver()
    for c in merged_ss.state.solver.constraints:
        s_false.add(c)
    s_false.add(z3.Not(guard_expr))
    assert s_false.check() == z3.sat
    val_false = s_false.model().eval(x, model_completion=True).as_long()
    print(f"Under guard=False (B's branch): x = {val_false}  (expected 2)")
    assert val_false == 2, f"Expected 2, got {val_false}"

    # Prove: no spurious values.  Under guard=True, x != 1 must be UNSAT.
    s_no_spurious = z3.Solver()
    for c in merged_ss.state.solver.constraints:
        s_no_spurious.add(c)
    s_no_spurious.add(guard_expr)
    s_no_spurious.add(x != 1)
    assert s_no_spurious.check() == z3.unsat, "No spurious values on A's branch"
    print("\nNo-spurious-values check: PASSED (g=True forces x==1 exactly)")

    # Prove equal registers are not wrapped in If.
    # Add a register that's identical in both states.
    shared_val = SymbolicValue(expr=z3.BitVecVal(42, 32), size=4)
    ss_a2 = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
    ss_b2 = SimState(state=_fresh_state(), function=fn, index=0, depth=0)
    ss_a2.state.regs["x1"] = shared_val
    ss_b2.state.regs["x1"] = shared_val
    simgr2 = SimulationManager([], adapter=adapter)
    simgr2.stashes["active"] = [ss_a2, ss_b2]
    simgr2.merge()
    merged_x1 = simgr2.active[0].state.regs.get("x1")
    assert merged_x1 is not None
    assert "ite" not in merged_x1.expr.sexpr(), (
        f"Equal register must not be wrapped in ite: {merged_x1.expr.sexpr()}"
    )
    print("Equal-register no-guard check: PASSED (shared register not wrapped in ite)")

    # Demonstrate SymbolicDomain.join with explicit guard.
    domain = SymbolicDomain()
    g = z3.Bool("demo_guard")
    va = SymbolicValue(expr=z3.BitVec("va", 32), size=4)
    vb = SymbolicValue(expr=z3.BitVec("vb", 32), size=4)
    joined = domain.join(va, vb, guard=g)
    print(f"\nSymbolicDomain.join with guard: {joined.expr.sexpr()}")
    assert "ite" in joined.expr.sexpr(), "join with guard must produce ITE"
    print("SymbolicDomain.join soundness: PASSED")

    print("\nBN-less demo PASSED (all assertions green)")


# ---------------------------------------------------------------------------
# BN-required demo.
# ---------------------------------------------------------------------------
def run_bn_demo(binary: str, function: str) -> None:
    """Merge the finished paths of a real function."""
    import z3

    from ragnar_analysis_framework import ILLevel, Project
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

    project = Project.from_path(binary)
    fn = project.function(function)
    if fn is None:
        print(f"error: function '{function}' not found in {binary}")
        return

    print(f"binary   : {binary}")
    print(f"function : {function}")

    state = project.factory.blank_state(il=ILLevel.MLIL)
    parameter = list(fn.parameter_vars)[0]
    arg0 = z3.BitVec("arg0", parameter.type.width * 8)
    state.set_scoped_reg(parameter.name, SymbolicValue(arg0, parameter.type.width))

    target = list(fn.mlil.instructions)[-1].address
    simgr = project.factory.simulation_manager(state, fn)
    simgr.explore(find=target, num_find=3)
    print(f"states at {target:#x} before merge: {len(simgr.found)}")

    simgr.merge(stash="found")
    print(f"states after merge: {len(simgr.found)}")
    merged = simgr.found[0].state
    print(f"merged state satisfiable: {merged.solver.satisfiable()}")
    print(f"one input that reaches the target: arg0 = {merged.solver.eval(arg0, n=1)[0]:#x}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "binary",
        nargs="?",
        default="tests/fixtures/branchy",
        help="Path to the binary (default: tests/fixtures/branchy).",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_classify",
        help="Function to analyze (default: _classify).",
    )
    parser.add_argument(
        "--bn-less",
        action="store_true",
        help="Run only the first part, which does not need Binary Ninja.",
    )
    args = parser.parse_args(argv)

    run_bnless_demo()

    if args.bn_less:
        return 0

    if not _check_binaryninja_available():
        print("\nBinary Ninja is not importable; skipping the second part.")
        return 0

    print("\n" + "=" * 60)
    print("Merge demo on a binary")
    print("=" * 60)
    run_bn_demo(args.binary, args.function)
    return 0


if __name__ == "__main__":
    sys.exit(main())
