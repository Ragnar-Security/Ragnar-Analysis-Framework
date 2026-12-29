#!/usr/bin/env python
"""Goal-directed symbolic execution with ``explore(find=, avoid=)``.

    uv run --extra symbex python examples/explore_demo.py
    uv run --extra symbex python examples/explore_demo.py tests/fixtures/branchy _classify \
        --num-find 3

The first parameter of the function is seeded with a named symbolic value,
``arg0``. ``explore`` runs until a state reaches the target address, and the
solver then produces an input for each found state.

The default target is the last instruction of ``_classify`` in the bundled
``branchy`` fixture. An address matches only when a state steps onto it. An
address that appears only as an operand, such as a branch target, does not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_DEFAULT_BINARY = Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("binary", nargs="?", default=str(_DEFAULT_BINARY))
    parser.add_argument("function", nargs="?", default="_classify")
    parser.add_argument("--find", help="Target address (hex). Default: the last instruction.")
    parser.add_argument("--avoid", action="append", default=[], help="Address to prune (hex).")
    parser.add_argument("--num-find", type=int, default=1, help="Stop after this many states.")
    parser.add_argument("--il-level", choices=["llil", "mlil"], default="mlil")
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--max-loop-iters", type=int, default=32)
    parser.add_argument("--fork-budget", type=int, default=256)
    args = parser.parse_args(argv)

    try:
        import binaryninja  # noqa: F401
        import z3
    except ImportError as exc:
        print(f"explore_demo: skipped. It needs Binary Ninja and z3 ({exc}).")
        return 0

    from ragnar_analysis_framework import ILLevel, Project
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

    project = Project.from_path(args.binary)
    function = project.function(args.function)
    if function is None:
        names = [f.name for f in project.bv.functions]
        print(f"no function named {args.function!r}; available: {names}", file=sys.stderr)
        return 1

    il = ILLevel.MLIL if args.il_level == "mlil" else ILLevel.LLIL
    state = project.factory.blank_state(il=il)

    # MLIL reads named variables. LLIL reads the first argument register.
    if il is ILLevel.MLIL:
        parameter = list(function.parameter_vars)[0]
        arg0 = z3.BitVec("arg0", parameter.type.width * 8)
        state.set_scoped_reg(parameter.name, SymbolicValue(arg0, parameter.type.width))
    else:
        register = project.bv.platform.default_calling_convention.int_arg_regs[0]
        width = project.bv.arch.regs[register].size
        arg0 = z3.BitVec("arg0", width * 8)
        state.set_reg(register, SymbolicValue(arg0, width))

    if args.find is not None:
        find = int(args.find, 0)
    else:
        il_function = function.mlil if il is ILLevel.MLIL else function.llil
        find = list(il_function.instructions)[-1].address
    avoid = [int(address, 0) for address in args.avoid]

    manager = project.factory.simulation_manager(
        state,
        function,
        fork_budget=args.fork_budget,
        max_loop_iters=args.max_loop_iters,
        max_depth=args.max_depth,
    )
    manager.explore(find=find, avoid=avoid or None, num_find=args.num_find)

    print(f"function : {function.name}  (il level {args.il_level})")
    print(f"find     : {find:#x}")
    print(f"avoid    : {[hex(address) for address in avoid] or 'none'}")
    print(
        f"found {len(manager.found)}, avoided {len(manager.avoided)}, "
        f"unsat {len(manager.unsat)}, forks {manager.fork_count}, "
        f"steps {manager.steps_executed}"
    )
    if not manager.found:
        print("No state reached the target. Raise the budgets or pick another address.")
        return 0

    for index, found in enumerate(manager.found):
        value = found.state.solver.eval(arg0, n=1)[0]
        print(f"found[{index}]: arg0 = {value:#x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
