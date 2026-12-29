"""core.sim — PluginHub, built-in State plugins, and SimProcedure authoring API.

Public API:

    from ragnar_analysis_framework.core.sim import (
        StatePlugin,
        PluginHub,
        SolverPlugin,
        GlobalsPlugin,
        PosixPlugin,
        MMIOPlugin,
        PL011,
        SimProcedure,
        add_expanded_libc,
        # SimOS + posix-aware read/write
        CallingConvention,
        SimOS,
        SimReadPosix,
        SimWritePosix,
        build_registry,
        seed_symbolic_stdin,
    )

All modules here are BN-less and import cleanly without ``binaryninja``.
``z3`` is lazy (needed only by ``SolverPlugin``'s methods and symbolic
procedure fallbacks, not at import time).

Note: ``CallingConvention``, ``SimOS``, ``SimReadPosix``, ``SimWritePosix``,
``build_registry``, and ``seed_symbolic_stdin`` have moved to
``ragnar_analysis_framework.symbex.simos``.  This ``__init__.py`` re-exports
them from the new location for backwards compatibility.  The re-exports are
LAZY — importing ``core.sim`` does NOT import the symbex sub-package.
"""

from __future__ import annotations

import importlib

from ragnar_analysis_framework.core.sim.globals import GlobalsPlugin
from ragnar_analysis_framework.core.sim.mmio import PL011, MMIODevice, MMIOPlugin
from ragnar_analysis_framework.core.sim.plugins import PluginHub, StatePlugin
from ragnar_analysis_framework.core.sim.posix import PosixPlugin
from ragnar_analysis_framework.core.sim.procedures import SimProcedure, add_expanded_libc
from ragnar_analysis_framework.core.sim.solver import SolverPlugin

# Lazy re-exports of symbex symbols — attr name → module path.
_LAZY_SYMBEX: dict[str, str] = {
    "CallingConvention": "ragnar_analysis_framework.symbex.simos",
    "SimOS": "ragnar_analysis_framework.symbex.simos",
    "SimReadPosix": "ragnar_analysis_framework.symbex.simos",
    "SimWritePosix": "ragnar_analysis_framework.symbex.simos",
    "build_registry": "ragnar_analysis_framework.symbex.simos",
    "seed_symbolic_stdin": "ragnar_analysis_framework.symbex.simos",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_SYMBEX.get(name)
    if module_path is None:
        raise AttributeError(
            f"module 'ragnar_analysis_framework.core.sim' has no attribute {name!r}"
        )
    try:
        mod = importlib.import_module(module_path)
        obj = getattr(mod, name)
        # Cache in globals so subsequent accesses skip __getattr__
        globals()[name] = obj
        return obj
    except ImportError as exc:
        raise ImportError(
            f"'ragnar_analysis_framework.core.sim.{name}' requires the symbex extra "
            f"(pip install ragnar-analysis-framework[symbex]).  "
            f"Original error: {exc}"
        ) from exc


__all__ = [
    "GlobalsPlugin",
    "MMIODevice",
    "MMIOPlugin",
    "PL011",
    "PluginHub",
    "PosixPlugin",
    "SimProcedure",
    "SolverPlugin",
    "StatePlugin",
    "add_expanded_libc",
    # SimOS layer
    "CallingConvention",
    "SimOS",
    "SimReadPosix",
    "SimWritePosix",
    "build_registry",
    "seed_symbolic_stdin",
]
