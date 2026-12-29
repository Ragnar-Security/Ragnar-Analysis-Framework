#!/usr/bin/env python
"""Symbolic execution at High Level IL, compared with a second IL level.

    uv run --extra symbex python examples/symbex_hlil_demo.py
    uv run --extra symbex python examples/symbex_hlil_demo.py tests/fixtures/branchy _classify

``symbex_function`` accepts ``il_level=ILLevel.HLIL``. The engine and the
symbolic domain are the same as at LLIL and MLIL; only the adapter changes.
The default target, ``_main`` in the bundled ``branchy`` fixture, contains a
``do``/``while`` loop. ``--max-loop-iters`` bounds how often it is unrolled,
so a budget-clipped path means the loop could still continue.

Forking on ``HLIL_DO_WHILE`` is the tested loop form. ``HLIL_WHILE`` and
``HLIL_FOR`` loop bodies may not be explored; the adapter logs a warning.
"""

from __future__ import annotations

import argparse
import sys


# ---------------------------------------------------------------------------
# BN-availability guard.  Must stay at module level so it fires even if
# someone imports this file without calling main().  All framework modules
# import cleanly without BN; the actual BN API is only touched inside
# load_binary() and the BN-guarded section of main().
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    """Return True if binaryninja can be imported, False otherwise."""
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Argument seeding helpers — mirror the baseline demo's approach verbatim.
# These helpers deal with IL-level differences in how function arguments
# are named and where they live in BN's internal representation.
# ---------------------------------------------------------------------------

def _calling_convention_arg_regs(bv) -> list[str]:
    """Best-effort list of integer argument registers for this platform."""
    try:
        cc = bv.platform.default_calling_convention
        regs = list(getattr(cc, "int_arg_regs", []) or [])
        if regs:
            return regs
    except Exception:
        pass
    return ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]


def _first_llil_arg_reg(func, bv) -> tuple[str, int]:
    """Return the (register_name, byte_size) the LLIL actually reads for arg0.

    At HLIL we seed via the MLIL-style named variable path (same dict key as
    MLIL — HLIL uses Variable.name just like MLIL).  This helper is kept in
    case the caller explicitly falls back to --il-level llil.
    """
    arg_regs = _calling_convention_arg_regs(bv)
    arch_regs = getattr(getattr(bv, "arch", None), "regs", {})

    arg_families: set[str] = set()
    for cc_reg in arg_regs:
        info = arch_regs.get(cc_reg)
        full = getattr(info, "full_width_reg", cc_reg) if info else cc_reg
        arg_families.add(cc_reg)
        for rname, rinfo in arch_regs.items():
            if getattr(rinfo, "full_width_reg", None) == full:
                arg_families.add(rname)

    try:
        llil = func.low_level_il
        for instr in list(llil.instructions)[:10]:
            for token in _llil_reg_names(instr):
                if token in arg_families:
                    size = int(getattr(arch_regs.get(token), "size", 4) or 4)
                    return token, size
    except Exception:
        pass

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


# ---------------------------------------------------------------------------
# Core: run symbex at one IL level and return the report + seed metadata.
# ---------------------------------------------------------------------------

def _run_symbex(bv, func, il_level, arg_reg, arg_size, max_depth, max_loop_iters, fork_budget):
    """Seed a named symbolic argument and run symbex_function at ``il_level``.

    Returns ``(report, seed_key, seed_size_bytes)`` so the caller can print
    the seeding summary alongside the run results.

    Seeding strategy (mirrors the baseline demo):
    - HLIL and MLIL both expose ``function.parameter_vars`` as named
      ``Variable`` objects; we seed via the variable's ``.name``.
    - LLIL requires seeding the physical register (e.g. ``w0`` on aarch64);
      we auto-detect via ``_first_llil_arg_reg``.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.symbex.domain.symbolic import (
        SymbolicDomain,
        SymbolicValue,
        _z3,
    )
    from ragnar_analysis_framework.core.state import State

    z3 = _z3()
    seed = State(bv=bv, domain=SymbolicDomain())

    # Determine the seed key (variable/register name) and bit width.
    # HLIL uses Variable.name exactly like MLIL — both map to state.regs[name].
    if il_level.value in ("hlil", "mlil") and getattr(func, "parameter_vars", None):
        param = list(func.parameter_vars)[0]
        seed_key = arg_reg or param.name
        seed_size = arg_size or (
            (param.type.width if param.type else None) or 4
        )
    else:
        if arg_reg:
            seed_key = arg_reg
            arch_regs = getattr(getattr(bv, "arch", None), "regs", {})
            seed_size = arg_size or int(
                getattr(arch_regs.get(seed_key), "size", 8) or 8
            )
        else:
            seed_key, seed_size = _first_llil_arg_reg(func, bv)
            if arg_size:
                seed_size = arg_size

    arg0 = SymbolicValue(expr=z3.BitVec("arg0", seed_size * 8), size=seed_size)
    # HLIL and MLIL read named variables through the frame-scoped accessor.
    # LLIL reads physical registers.
    if il_level.value in ("hlil", "mlil"):
        seed.set_scoped_reg(seed_key, arg0)
    else:
        seed.set_reg(seed_key, arg0)

    # Seed a CONCRETE stack pointer.  Without this, the function's first
    # ``mov [rbp-N], reg`` computes a symbolic *address*, which the
    # byte-addressed State.memory dict cannot use as a key (it needs a Python
    # int, not a z3 BitVec expression).  A concrete initial SP keeps stack
    # slots concrete while only input-dependent values stay symbolic.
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
        max_depth=max_depth,
        max_loop_iters=max_loop_iters,
        fork_budget=fork_budget,
        il_level=il_level,
        seed_state=seed,
    )
    return report, seed_key, seed_size


# ---------------------------------------------------------------------------
# Printing: solve each path's condition and report the concrete input.
# ---------------------------------------------------------------------------

def _print_report(report, seed_key: str, func_name: str, il_level_str: str, max_loop_iters: int, is_hlil: bool = False) -> None:
    """Print the path report: per-path solved inputs."""
    from ragnar_analysis_framework.symbex.domain.symbolic import _z3

    z3 = _z3()

    print(f"  il level : {il_level_str}")
    print(
        f"  paths    : {len(report.completed_paths)} completed, "
        f"{report.pruned_paths} pruned (infeasible), "
        f"{report.budget_exhausted_paths} budget-clipped"
    )
    print(f"  forks    : {report.fork_count}   steps: {report.steps_executed}")
    print()

    for i, path in enumerate(report.completed_paths):
        solver = z3.Solver()
        if path.path_condition.expr is not None:
            solver.add(path.path_condition.expr)
        status = solver.check()
        if status == z3.sat:
            model = solver.model()
            arg0_decl = [d for d in model.decls() if d.name() == "arg0"]
            if arg0_decl:
                val = model[arg0_decl[0]]
                val_int = int(val.as_long())
                print(f"  path {i}: reachable when arg0 = {val_int}  ({val_int:#x})")
            else:
                print(f"  path {i}: reachable for ANY arg0  (input unconstrained on this path)")
        else:
            print(f"  path {i}: UNSAT  (unexpected — driver should have pruned this)")

    if not report.completed_paths:
        print(
            "  no completed paths — try raising --max-depth / --fork-budget,\n"
            "  or pick a function with input-dependent branches."
        )
    if report.budget_exhausted_paths > 0 and is_hlil:
        # For the primary HLIL run, explain that the clipped paths are the
        # open loop back-edges — an expected consequence of bounded DO_WHILE
        # unrolling, not a budget-pressure artifact.
        print(
            f"\n  note: {report.budget_exhausted_paths} path(s) were budget-clipped.\n"
            "  For a DO_WHILE loop, these are the open back-edges — the\n"
            "  'still iterating beyond the bound' states.  Bounded unrolling\n"
            "  always leaves these open; they are expected, not errors."
        )


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HLIL symbolic-execution demo — path enumeration at ILLevel.HLIL."
    )
    parser.add_argument(
        "binary",
        nargs="?",
        default="tests/fixtures/branchy",
        help="Path to the binary (default: tests/fixtures/branchy).",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_main",
        help="Function name to symbex (default: _main, which has an HLIL_DO_WHILE loop).",
    )
    parser.add_argument(
        "--arg-reg",
        default=None,
        help="Register (LLIL) or variable name (MLIL/HLIL) to seed as 'arg0'. "
             "Default: auto-detect from first parameter_var.",
    )
    parser.add_argument(
        "--arg-size",
        type=int,
        default=None,
        help="Argument width in bytes (default: auto from parameter type).",
    )
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument(
        "--max-loop-iters",
        type=int,
        default=8,
        help="Loop bound: max times any IL index is revisited per path (default 8). "
             "Controls how many loop iterations are unrolled for DO_WHILE loops. "
             "At 8, branchy/_main HLIL produces 8 completed paths (one per "
             "iteration depth), clearly exceeding MLIL's 5 flat-back-edge paths.",
    )
    parser.add_argument(
        "--fork-budget",
        type=int,
        default=512,
        help="Global cap on total forks across all paths (default 512). "
             "512 is well above the ~17 forks branchy/_main HLIL takes at "
             "max_loop_iters=8, so the default run is never fork-budget-clipped.",
    )
    parser.add_argument(
        "--il-level",
        choices=["hlil", "mlil", "llil"],
        default="hlil",
        help="Primary IL level (default hlil — the focus of this demo).",
    )
    parser.add_argument(
        "--compare-il-level",
        choices=["hlil", "mlil", "llil", "none"],
        default="mlil",
        help="Second IL level to run for side-by-side comparison (default mlil; "
             "pass 'none' to skip).",
    )
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # Graceful BN-absent exit.  Skip with exit 0 + instructions, NOT a crash.
    # This is the standard guard used across all demos.
    # ------------------------------------------------------------------
    if not _check_binaryninja_available():
        print(
            "Binary Ninja not importable — skipping demo (need a BN-equipped machine).\n"
            "\n"
            "To run this demo:\n"
            "  1. Install Binary Ninja: https://binary.ninja/\n"
            "  2. Run: uv run python examples/symbex_hlil_demo.py\n"
            "     (uv picks up the venv that includes BN's Python API via the BN installer)\n"
        )
        return 0

    # ------------------------------------------------------------------
    # Lazy framework imports — deferred past the BN guard so the guard
    # itself never needs binaryninja.  All framework modules are importable
    # without BN at the module level; it's only the *headless loader* that
    # actually opens a BinaryView.
    # ------------------------------------------------------------------
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.headless import load_binary

    import os

    if not os.path.exists(args.binary):
        print(
            f"error: binary not found: {args.binary}\n"
            "Run from the repo root, e.g.:\n"
            "  uv run python examples/symbex_hlil_demo.py tests/fixtures/branchy _main"
        )
        return 1

    print("[HLIL symbolic execution demo]")
    print(f"binary   : {args.binary}")
    print(f"function : {args.function}")
    print()

    bv = load_binary(args.binary)
    if bv is None:
        print(f"error: could not load binary: {args.binary}", file=sys.stderr)
        return 1

    funcs = bv.get_functions_by_name(args.function)
    if not funcs:
        print(
            f"error: no function named {args.function!r} in {args.binary}",
            file=sys.stderr,
        )
        all_funcs = [f.name for f in bv.functions]
        print(f"  available functions: {all_funcs}", file=sys.stderr)
        return 1
    func = funcs[0]

    # Map CLI string → ILLevel enum.
    _il_map = {"llil": ILLevel.LLIL, "mlil": ILLevel.MLIL, "hlil": ILLevel.HLIL}
    primary_level = _il_map[args.il_level]

    # ------------------------------------------------------------------
    # PRIMARY run — at the chosen il-level (default: HLIL).
    # ------------------------------------------------------------------
    print(f"--- {args.il_level.upper()} symbex ---")
    print()

    if primary_level is ILLevel.HLIL and args.function == "_main":
        print(
            "  _main contains a do/while loop. HLIL keeps it as one structured\n"
            "  node, and the adapter forks on it. Each iteration count becomes a\n"
            f"  separate path, up to max_loop_iters={args.max_loop_iters}.\n"
        )

    print("  seeded   : first parameter_var = symbolic 'arg0'")
    print(f"  max_loop_iters={args.max_loop_iters}  max_depth={args.max_depth}  fork_budget={args.fork_budget}")
    print()

    report, seed_key, seed_size = _run_symbex(
        bv=bv,
        func=func,
        il_level=primary_level,
        arg_reg=args.arg_reg,
        arg_size=args.arg_size,
        max_depth=args.max_depth,
        max_loop_iters=args.max_loop_iters,
        fork_budget=args.fork_budget,
    )

    print(f"  seeded key: {seed_key!r}  ({seed_size * 8}-bit)")
    _print_report(report, seed_key, args.function, args.il_level, args.max_loop_iters, is_hlil=(primary_level is ILLevel.HLIL))

    primary_path_count = len(report.completed_paths)

    # ------------------------------------------------------------------
    # SECONDARY comparison run — shows HLIL/LLIL/MLIL parity side-by-side.
    # The comparison run uses the same seeds and budget.
    # ------------------------------------------------------------------
    if args.compare_il_level != "none":
        compare_level = _il_map[args.compare_il_level]
        print()
        print(f"--- {args.compare_il_level.upper()} comparison (same function, same budget) ---")
        print()
        try:
            cmp_report, cmp_seed_key, cmp_seed_size = _run_symbex(
                bv=bv,
                func=func,
                il_level=compare_level,
                arg_reg=args.arg_reg,
                arg_size=args.arg_size,
                max_depth=args.max_depth,
                max_loop_iters=args.max_loop_iters,
                fork_budget=args.fork_budget,
            )
            print(f"  seeded key: {cmp_seed_key!r}  ({cmp_seed_size * 8}-bit)")
            _print_report(cmp_report, cmp_seed_key, args.function, args.compare_il_level, args.max_loop_iters, is_hlil=False)
            compare_path_count = len(cmp_report.completed_paths)

            # Print the headline comparison.
            print()
            print("--- IL-level parity summary ---")
            print(f"  {args.il_level.upper():4s} completed paths : {primary_path_count}")
            print(f"  {args.compare_il_level.upper():4s} completed paths : {compare_path_count}")
            if primary_path_count == compare_path_count:
                print("  => PATH COUNT MATCHES — HLIL is in parity with", args.compare_il_level.upper())
            elif primary_path_count > compare_path_count:
                # HLIL found more paths — the expected outcome when HLIL_DO_WHILE
                # loop-forking is active: each bounded iteration is a distinct path
                # that the flat GOTO back-edge at LLIL/MLIL does not produce.
                print(
                    f"  => HLIL SEES MORE PATHS (+{primary_path_count - compare_path_count}) — "
                    f"HLIL_DO_WHILE loop-forking enumerates {primary_path_count} iteration-depth "
                    f"paths vs {compare_path_count} for {args.compare_il_level.upper()} "
                    f"(which treats the loop as a flat back-edge)."
                )
            else:
                # HLIL found fewer completed paths than the comparison level.
                # At default settings this should not occur (HLIL and MLIL are
                # in full parity on branchy/_main and _classify).  The most
                # likely cause if it does appear: HLIL's DO_WHILE back-edge
                # forking is more fork-intensive than a flat GOTO back-edge, so
                # a tight --fork-budget or low --max-loop-iters can clip some
                # HLIL loop-unrolling paths before the comparison level hits
                # the same cap.  Raise those limits to restore parity.
                diff = compare_path_count - primary_path_count
                if report.budget_exhausted_paths > 0:
                    print(
                        f"  => {args.compare_il_level.upper()} finds {diff} more completed path(s) "
                        f"than HLIL ({report.budget_exhausted_paths} HLIL path(s) were budget-clipped).\n"
                        f"     HLIL forks the DO_WHILE back-edge more aggressively than a flat GOTO;\n"
                        f"     raise --fork-budget (current: {args.fork_budget}) or\n"
                        f"     --max-loop-iters (current: {args.max_loop_iters}) to see full parity."
                    )
                else:
                    # Zero budget-clipping on both sides — unexpected; flag for
                    # investigation (unmodeled opcode or missed fork in the adapter).
                    print(
                        f"  => PATH COUNT DIFFERS by {diff} "
                        f"({args.compare_il_level.upper()} found more paths with 0 budget-clipping "
                        f"on both sides — check for an unmodeled HLIL opcode or a missed fork)."
                    )
        except Exception as exc:
            print(f"  (comparison run failed: {exc})", file=sys.stderr)
            print(f"  Continuing — primary {args.il_level.upper()} result above is still valid.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
