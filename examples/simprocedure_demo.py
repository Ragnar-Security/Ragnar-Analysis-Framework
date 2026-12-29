#!/usr/bin/env python
"""Model library calls with your own ``SimProcedure`` subclasses.

    uv run --extra symbex python examples/simprocedure_demo.py
    uv run --extra symbex python examples/simprocedure_demo.py --list-procs

A ``SimProcedure`` declares a ``name`` (the symbol to hook) and an ``arity``,
implements ``run``, and returns a value with ``self.ret``. Registering it
replaces any built-in summary of the same name.

The first part needs no binary. It registers a custom ``strlen`` and calls
the bundled libc models. The second part needs Binary Ninja: it hooks
``printf`` while running ``_main`` in the bundled ``branchy`` fixture.

When ``strlen`` or ``strcmp`` meet symbolic bytes, they return an
unconstrained value rather than a wrong concrete one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ------------------------------------------------------------------
# Part 1: BN-less — demonstrate the SimProcedure API and expanded
# registry without needing a loaded binary.
# ------------------------------------------------------------------

def demo_no_bn() -> None:
    """Show SimProcedure authoring and registry wiring without Binary Ninja."""
    from types import SimpleNamespace
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.procedures import (
        ProcedureRegistry,
        apply_summary_if_any,
        default_registry,
    )
    from ragnar_analysis_framework.core.sim.procedures import (
        SimProcedure,
        add_expanded_libc,
    )
    from ragnar_analysis_framework.core.state import State

    # ---- Custom SimProcedure ----
    class MyStrlen(SimProcedure):
        """A custom strlen that also counts upper-case letters as double."""
        arity = 1
        name = "my_strlen"

        def run(self, s):
            if not isinstance(s, int):
                return self.ret(self.state.domain.undef(8))
            count = 0
            i = 0
            while True:
                byte = self.state.memory.get(s + i)
                if byte is None or byte == 0:
                    break
                count += 2 if 65 <= byte <= 90 else 1  # upper-case = 2
                i += 1
            return self.ret(self.state.domain.const(count, 8))

    # ---- Wiring ----
    bv = SimpleNamespace(arch=SimpleNamespace(name="aarch64", regs={}))
    state: State[int] = State(bv=bv, domain=ConcreteDomain())

    # Write "Hello" at 0x1000 (H=upper, ello=lower → 1*2 + 4 = 6)
    text = b"Hello\x00"
    for i, b in enumerate(text):
        state.memory[0x1000 + i] = b
    state.set_reg("x0", 0x1000)

    # Build registry + custom hook.
    reg = ProcedureRegistry()
    MyStrlen().register_into(reg)

    callee = SimpleNamespace(
        name="my_strlen",
        symbol=SimpleNamespace(short_name="my_strlen"),
    )
    apply_summary_if_any(state, callee, reg)
    result = state.regs.get("x0")
    print(f"custom my_strlen('Hello') = {result}  (expected 6: 1 upper×2 + 4 lower×1)")

    # ---- Expanded libc ----
    print()
    print("Expanded libc registry:")
    reg2 = default_registry()
    add_expanded_libc(reg2)
    new_names = sorted(set(reg2.by_name.keys()) - {"puts", "printf", "malloc", "free",
                                                    "memcpy", "strlen", "exit"})
    print(f"  New procedures: {', '.join(new_names)}")
    print(f"  Total in registry: {len(reg2.by_name)}")

    # ---- strcmp concrete demo ----

    state2: State[int] = State(bv=bv, domain=ConcreteDomain())
    for i, b in enumerate(b"abc\x00"):
        state2.memory[0x2000 + i] = b
    for i, b in enumerate(b"abd\x00"):
        state2.memory[0x3000 + i] = b
    state2.set_reg("x0", 0x2000)
    state2.set_reg("x1", 0x3000)

    callee2 = SimpleNamespace(
        name="strcmp", symbol=SimpleNamespace(short_name="strcmp")
    )
    reg2_local = default_registry()
    add_expanded_libc(reg2_local)
    apply_summary_if_any(state2, callee2, reg2_local)
    cmp_result = state2.regs.get("x0")
    print()
    print(f"strcmp('abc', 'abd') = {cmp_result}  (expected 4294967295 = -1 as unsigned 32-bit)")


def list_procs() -> None:
    """List all procedures in the full (default + expanded) registry."""
    from ragnar_analysis_framework.core.procedures import default_registry
    from ragnar_analysis_framework.core.sim.procedures import add_expanded_libc

    reg = default_registry()
    add_expanded_libc(reg)
    print("Full procedure registry (default_registry() + add_expanded_libc()):")
    for name in sorted(reg.by_name):
        summary = reg.by_name[name]
        arity_str = "variadic" if summary.arity == -1 else str(summary.arity)
        print(f"  {name:<12}  arity={arity_str}")


# ------------------------------------------------------------------
# Part 2: BN-required — SimProcedure hook visible in symbex on a real
# binary (skip gracefully when BN is absent).
# ------------------------------------------------------------------

def demo_with_bn(binary_path: str, func_name: str) -> int:
    """Run symbex on `binary_path::func_name` with a hooked printf SimProcedure."""
    try:
        import binaryninja  # noqa: F401
        from ragnar_analysis_framework.headless import load_binary
    except ImportError:
        print(
            "Binary Ninja not importable — skipping BN-based demo "
            "(need a BN-equipped machine)."
        )
        return 0

    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.procedures import default_registry
    from ragnar_analysis_framework.core.sim.procedures import (
        SimProcedure,
        add_expanded_libc,
    )
    from ragnar_analysis_framework.symbex.driver import symbex_function

    bv = load_binary(binary_path)
    if bv is None:
        print(
            f"Failed to load {binary_path!r} — "
            "check that Binary Ninja can open it."
        )
        return 1

    # Find the target function.
    fn = None
    for f in bv.functions:
        if f.name == func_name or (f.symbol and f.symbol.short_name == func_name):
            fn = f
            break
    if fn is None:
        print(f"Function {func_name!r} not found in {binary_path}.")
        return 1

    # ---- Custom SimProcedure hook ----
    calls = 0

    class CountingPrintf(SimProcedure):
        """A printf that counts its calls (replaces the built-in model)."""
        arity = 1
        name = "printf"

        def run(self, fmt):
            nonlocal calls
            calls += 1
            return self.ret(self.state.domain.const(0, 4))

    # Build registry with the custom hook + expanded libc.
    reg = default_registry()
    add_expanded_libc(reg)
    CountingPrintf().register_into(reg)

    # ---- Run via symbex_function with the custom registry ----
    report = symbex_function(
        bv,
        fn,
        il_level=ILLevel.MLIL,
        registry=reg,
    )

    print(f"binary   : {binary_path}")
    print(f"function : {func_name}")
    print(f"paths    : {len(report.completed_paths)} completed, "
          f"{report.pruned_paths} pruned, {report.budget_exhausted_paths} budget-clipped")
    print(f"forks    : {report.fork_count}   steps: {report.steps_executed}")
    print(f"CountingPrintf intercepted printf {calls} time(s)")
    print()
    print("Expanded libc procedures registered:")
    new_names = sorted(
        set(reg.by_name.keys()) - {"puts", "printf", "malloc", "free",
                                    "memcpy", "strlen", "exit"}
    )
    print(f"  {', '.join(new_names)}")
    return 0


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hook library calls with SimProcedure subclasses."
    )
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"),
        help="Path to the binary (default: the bundled branchy fixture)",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_main",
        help="Function to run (default: _main)",
    )
    parser.add_argument(
        "--list-procs",
        action="store_true",
        help="List all procedures in the full registry and exit (no BN required)",
    )
    args = parser.parse_args()

    if args.list_procs:
        list_procs()
        return 0

    # Always run the BN-less demo first.
    print("=== Part 1: SimProcedure API (no Binary Ninja) ===")
    demo_no_bn()
    print()

    # Then the BN-based demo (skips gracefully when BN absent).
    print("=== Part 2: SimProcedure hook in symbolic execution (Binary Ninja) ===")
    return demo_with_bn(args.binary, args.function)


if __name__ == "__main__":
    sys.exit(main())
