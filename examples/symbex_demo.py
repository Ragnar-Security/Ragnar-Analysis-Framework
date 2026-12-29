#!/usr/bin/env python
"""Explore every path through a function and solve for an input to each one.

    uv run --extra symbex python examples/symbex_demo.py
    uv run --extra symbex python examples/symbex_demo.py tests/fixtures/branchy _classify \
        --il-level llil

The first argument is seeded with a named symbolic value, ``arg0``, so the
solved model is readable. Each branch forks the state, and infeasible paths
are pruned. The defaults are ``_classify`` in the bundled ``branchy`` fixture.

MLIL is the default because it models arguments as named variables. At LLIL
the script finds the physical register the function reads, for example ``w0``
for a 32-bit argument on AArch64.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# BN-availability guard.  All framework modules import cleanly without BN;
# the actual BN import only happens inside load_binary().  We put a friendly
# guard here so that when BN is absent the user gets actionable instructions
# rather than a cryptic "could not load binary" error message.
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    """Return True if binaryninja can be imported, False otherwise."""
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


def _calling_convention_arg_regs(bv) -> list[str]:
    """Best-effort list of integer argument registers for this platform.

    Pulled from BN's calling convention when available so the demo isn't
    hardcoded to System V.  Falls back to the x86-64 SysV order.
    """
    try:
        cc = bv.platform.default_calling_convention
        regs = list(getattr(cc, "int_arg_regs", []) or [])
        if regs:
            return regs
    except Exception:
        pass
    return ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]


def _first_llil_arg_reg(func, bv) -> tuple[str, int]:
    """Return the (register_name, byte_size) for the first LLIL argument.

    For LLIL we need to know which *physical register* the IL will read when
    it evaluates the function's first argument.  On aarch64 a 32-bit ``int``
    argument lives in ``w0`` (the 32-bit sub-register), not ``x0`` (the
    64-bit full-width).  Seeding ``x0`` with a symbolic BitVec does NOT
    propagate to ``w0`` because ``_propagate_register_write`` is skipped for
    non-int (symbolic) values.

    Strategy: look at the first LLIL instruction that reads a register and
    matches a known arg register, then use that register name + its BN-
    reported size.  Falls back to the calling-convention order when the scan
    doesn't find a match (e.g. a function with no register reads at index 0).
    """
    arg_regs = _calling_convention_arg_regs(bv)
    arch_regs = getattr(getattr(bv, "arch", None), "regs", {})

    # Build a set of "arg family" register names: for each CC arg register
    # (e.g. 'x0') also include sub-registers that share the same full-width
    # (e.g. 'w0').
    arg_families: set[str] = set()
    for cc_reg in arg_regs:
        info = arch_regs.get(cc_reg)
        full = getattr(info, "full_width_reg", cc_reg) if info else cc_reg
        arg_families.add(cc_reg)
        for rname, rinfo in arch_regs.items():
            if getattr(rinfo, "full_width_reg", None) == full:
                arg_families.add(rname)

    # Scan the first ~10 LLIL instructions for a LLIL_REG that names an
    # arg-family register.  The instruction that reads it tells us the exact
    # name and width the IL cares about.
    try:
        llil = func.low_level_il
        for instr in list(llil.instructions)[:10]:
            # Use BN's operands API to find nested LLIL_REG sub-exprs.
            for token in _llil_reg_names(instr):
                if token in arg_families:
                    size = int(getattr(arch_regs.get(token), "size", 4) or 4)
                    return token, size
    except Exception:
        pass

    # Fallback: first CC register, natural size from arch metadata.
    reg = arg_regs[0] if arg_regs else "rdi"
    size = int(getattr(arch_regs.get(reg), "size", 8) or 8)
    return reg, size


def _llil_reg_names(instr) -> list[str]:
    """Recursively collect all register names referenced in an LLIL instruction."""
    results: list[str] = []
    op = getattr(getattr(instr, "operation", None), "name", None)
    if isinstance(op, str) and "REG" in op:
        src = getattr(instr, "src", None)
        if src is not None and isinstance(src, str):
            results.append(src)
        elif hasattr(src, "name"):
            results.append(src.name)
    for attr in ("src", "dest", "left", "right", "condition", "operands"):
        child = getattr(instr, attr, None)
        if child is None:
            continue
        if isinstance(child, (list, tuple)):
            for c in child:
                if hasattr(c, "operation"):
                    results.extend(_llil_reg_names(c))
        elif hasattr(child, "operation"):
            results.extend(_llil_reg_names(child))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"),
        help="Path to the binary to load (default: the bundled branchy fixture).",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_classify",
        help="Name of the function to run (default: _classify).",
    )
    parser.add_argument(
        "--arg-reg",
        default=None,
        help="Register (LLIL) or variable name (MLIL) to seed as the named "
        "symbolic input 'arg0'.  Default: auto-detect from calling convention "
        "and IL level.",
    )
    parser.add_argument(
        "--arg-size",
        type=int,
        default=None,
        help="Argument width in bytes.  Default: auto from arch / parameter type.",
    )
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--max-loop-iters", type=int, default=32)
    parser.add_argument("--fork-budget", type=int, default=256)
    parser.add_argument(
        "--il-level",
        choices=["llil", "mlil"],
        default="mlil",
        help="IL level (default mlil; see the module docstring).",
    )
    args = parser.parse_args(argv)

    # -----------------------------------------------------------------
    # Graceful BN-absent exit (exit 0 with instructions, not a crash).
    # -----------------------------------------------------------------
    if not _check_binaryninja_available():
        print(
            "This script requires Binary Ninja to be installed.\n"
            "\n"
            "Binary Ninja is not importable in the current Python environment.\n"
            "To run this demo:\n"
            "  1. Install Binary Ninja: https://binary.ninja/\n"
            "  2. Run the script via Binary Ninja's bundled Python, or add BN's\n"
            "     site-packages to PYTHONPATH, e.g.:\n"
            "       uv run python examples/symbex_demo.py tests/fixtures/branchy _classify\n"
            "     (uv picks up the venv that has BN's Python API via the BN installer)\n"
        )
        return 0

    # -----------------------------------------------------------------
    # Lazy framework imports — these are all BN-less at module load but
    # we defer them past the guard so the guard itself never needs BN.
    # -----------------------------------------------------------------
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.symbex.domain.symbolic import (
        SymbolicDomain,
        SymbolicValue,
        _z3,
    )
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.state import State
    from ragnar_analysis_framework.headless import load_binary

    # -----------------------------------------------------------------
    # Fixture guard — missing binary is a user error, not a BN problem.
    # -----------------------------------------------------------------
    import os

    if not os.path.exists(args.binary):
        print(
            f"error: binary not found: {args.binary}\n"
            "Run from the repo root, e.g.:\n"
            "  uv run python examples/symbex_demo.py tests/fixtures/branchy _classify"
        )
        return 1

    bv = load_binary(args.binary)
    if bv is None:
        print(f"error: could not load binary: {args.binary}", file=sys.stderr)
        return 1

    funcs = bv.get_functions_by_name(args.function)
    if not funcs:
        print(f"error: no function named {args.function!r} in {args.binary}", file=sys.stderr)
        all_funcs = [f.name for f in bv.functions]
        print(f"  available functions: {all_funcs}", file=sys.stderr)
        return 1
    func = funcs[0]

    il_level = ILLevel.MLIL if args.il_level == "mlil" else ILLevel.LLIL

    # -----------------------------------------------------------------
    # Seed the first argument as a NAMED symbolic value 'arg0'.
    #
    # symbex_function would otherwise lazily mint anonymous `undef` symbols
    # for unset registers; seeding `arg0` ourselves gives a readable name
    # back in the solved model.
    #
    # The KEY the adapter reads the argument under differs by IL level:
    #
    #   MLIL — reads a *named variable* (``arg1``) via ``get_reg(var.name)``.
    #     Seed the function's first parameter variable by name.  At -O0 the
    #     compiler spills a register arg to the stack and reads it back, but
    #     MLIL models the slot as a named variable, so the symbolic value
    #     stays intact across branches.  This is the recommended level.
    #
    #   LLIL — reads a *physical register* (e.g. ``w0`` on aarch64 for a
    #     32-bit int, ``rdi`` on x86-64 for a 64-bit arg).  We detect the
    #     right register name and width using ``_first_llil_arg_reg``, which
    #     scans the first few LLIL instructions for an argument-family read
    #     rather than assuming the full-width CC register.  This matters on
    #     aarch64 where ``int`` args live in ``w0`` (32-bit), not ``x0``
    #     (64-bit) — a symbolic value written to ``x0`` never propagates to
    #     ``w0`` because sub-register width propagation is skipped for
    #     non-int symbolic values.
    # -----------------------------------------------------------------
    z3 = _z3()
    seed = State(bv=bv, domain=SymbolicDomain())

    if il_level is ILLevel.MLIL and getattr(func, "parameter_vars", None):
        # MLIL path: seed the first named parameter variable.
        param = list(func.parameter_vars)[0]
        seed_key = args.arg_reg or param.name
        seed_size = args.arg_size or (
            (param.type.width if param.type else None) or 4
        )
    else:
        # LLIL path: detect which physical register the IL actually reads.
        if args.arg_reg:
            seed_key = args.arg_reg
            arch_regs = getattr(getattr(bv, "arch", None), "regs", {})
            seed_size = args.arg_size or int(
                getattr(arch_regs.get(seed_key), "size", 8) or 8
            )
        else:
            seed_key, seed_size = _first_llil_arg_reg(func, bv)
            if args.arg_size:
                seed_size = args.arg_size

    arg0 = SymbolicValue(expr=z3.BitVec("arg0", seed_size * 8), size=seed_size)
    # The accessor differs by IL level.  MLIL reads named variables (``arg1``,
    # ``var_14``) via the FRAME-SCOPED accessor (``get_scoped_reg``), keyed by
    # ``(var_scope, name)`` — so the seed MUST be written with the matching
    # ``set_scoped_reg`` or the MLIL read sees ``undef`` and every path is
    # unconstrained.  LLIL reads PHYSICAL registers (``w0``/``edi``/``rdi``) via
    # the bare-key ``get_reg``, so it is seeded with ``set_reg`` (which now also
    # propagates sub-register widths).
    if il_level is ILLevel.MLIL:
        seed.set_scoped_reg(seed_key, arg0)
    else:
        seed.set_reg(seed_key, arg0)

    # Seed a CONCRETE stack pointer.  Left symbolic, the function's first
    # ``mov [rbp-x], reg`` would compute a symbolic *address*, which the
    # byte-addressed memory model can't index (it needs a concrete dict key).
    # This keeps stack slots concrete, so only genuinely symbolic *values*
    # stay symbolic.
    STACK_BASE = 0x7FFF_FF00_0000
    for sp_reg in ("rsp", "rbp", "sp", "x29", "x30"):
        try:
            size = seed._reg_size(sp_reg)
        except Exception:
            continue
        seed.set_reg(
            sp_reg, SymbolicValue(expr=z3.BitVecVal(STACK_BASE, size * 8), size=size)
        )

    report = symbex_function(
        bv,
        func,
        max_depth=args.max_depth,
        max_loop_iters=args.max_loop_iters,
        fork_budget=args.fork_budget,
        il_level=il_level,
        seed_state=seed,
    )

    # -----------------------------------------------------------------
    # Report — print path count, then for each completed path, ask z3
    # for a concrete input that satisfies the path condition.
    # -----------------------------------------------------------------
    print(f"function : {args.function}  (seeded {seed_key!r} = symbolic 'arg0')")
    print(f"il level : {args.il_level}")
    print(
        f"paths    : {len(report.completed_paths)} completed, "
        f"{report.pruned_paths} pruned (infeasible), "
        f"{report.budget_exhausted_paths} budget-clipped"
    )
    print(f"forks    : {report.fork_count}   steps: {report.steps_executed}")
    print("-" * 60)

    for i, path in enumerate(report.completed_paths):
        # Hand the path's z3 constraint to a fresh Solver and ask for a
        # satisfying model.  The driver already pruned UNSAT paths, so
        # this should always succeed — we check defensively just in case.
        solver = z3.Solver()
        if path.path_condition.expr is not None:
            solver.add(path.path_condition.expr)
        status = solver.check()
        if status == z3.sat:
            model = solver.model()
            # Pull 'arg0' out of the model by name.  If the path never
            # constrained arg0 (e.g. a path with no input-dependent branch
            # was taken), arg0 won't appear in the model declarations.
            arg0_decl = [d for d in model.decls() if d.name() == "arg0"]
            if arg0_decl:
                val = model[arg0_decl[0]]
                val_int = int(val.as_long())
                print(f"path {i}: reachable when arg0 = {val_int}  ({val_int:#x})")
            else:
                print(f"path {i}: reachable for ANY arg0  (input unconstrained on this path)")
        else:
            # Unexpected: the driver's _is_feasible already checked this.
            print(f"path {i}: UNSAT  (unexpected — driver should have pruned this)")

    if not report.completed_paths:
        print(
            "no completed paths — try raising --max-depth / --fork-budget, "
            "or pick a function with input-dependent branches."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
