#!/usr/bin/env python
"""The ``Project`` and ``factory`` API from load to solved input.

    uv run --extra symbex python examples/project_demo.py

Loads the bundled ``branchy`` fixture, makes the argument of ``_classify``
symbolic, runs every path to the function's last instruction, and prints one
input for each path.
"""

from __future__ import annotations

from pathlib import Path

_BRANCHY = Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"


def main() -> int:
    try:
        import binaryninja  # noqa: F401
        import z3
    except ImportError as exc:
        print(f"project_demo: skipped. It needs Binary Ninja and z3 ({exc}).")
        return 0

    from ragnar_analysis_framework import ILLevel, Project
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

    project = Project.from_path(str(_BRANCHY))
    print(f"project  : {project!r}")
    function = project.function("_classify")

    state = project.factory.entry_state(il=ILLevel.MLIL)
    parameter = list(function.parameter_vars)[0]
    arg0 = z3.BitVec("arg0", parameter.type.width * 8)
    state.set_scoped_reg(parameter.name, SymbolicValue(arg0, parameter.type.width))

    target = list(function.mlil.instructions)[-1].address
    manager = project.factory.simulation_manager(state, function=function)
    manager.explore(find=target, num_find=3)

    print(f"target   : {target:#x}")
    print(f"stashes  : { {name: len(s) for name, s in manager.stashes.items() if s} }")
    if not manager.found:
        print("no state reached the target")
        return 1
    for index, found in enumerate(manager.found):
        value = found.state.solver.eval(arg0, n=1)[0]
        print(f"found[{index}]: arg0 = {value:#x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
