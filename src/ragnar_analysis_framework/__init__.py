"""Ragnar Analysis Framework — program analysis on top of Binary Ninja.

Top-level re-exports for the "from ragnar_analysis_framework import ..." pattern.

BN-less importability
---------------------
All symbols below are importable without ``binaryninja`` installed.  ``z3``
imports inside ``Project.factory.*`` methods are lazy.

Graceful degradation
--------------------
``Project``, ``Factory``, and ``SimProcedure`` are lazy-gated: they resolve
on first access so that ``import ragnar_analysis_framework`` succeeds even when
the symbex extra (z3-solver) is absent or the symbex sub-package has not yet
been moved into place.  Accessing them without the extra installed raises a
clear ``ImportError`` with installation instructions.
"""

from __future__ import annotations

import importlib

__version__ = "0.1.0"

# IL level selector — always present (core, no z3 needed).
from ragnar_analysis_framework.core.il_adapter.base import ILLevel  # noqa: F401

# NOTE: Project, Factory, SimProcedure are NOT eagerly imported here.
# Project and Factory now live in symbex.project.
# SimProcedure stays in core.sim.procedures.base.
# Accessing them without the symbex extra installed raises ImportError
# with a clear message.

_LAZY_SYMBEX: dict[str, str] = {
    "Project": "ragnar_analysis_framework.symbex.project",
    "Factory": "ragnar_analysis_framework.symbex.project",
    "SimProcedure": "ragnar_analysis_framework.core.sim.procedures.base",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_SYMBEX.get(name)
    if module_path is None:
        raise AttributeError(f"module 'ragnar_analysis_framework' has no attribute {name!r}")
    try:
        mod = importlib.import_module(module_path)
        obj = getattr(mod, name)
        # Cache in globals so subsequent accesses skip __getattr__
        globals()[name] = obj
        return obj
    except ImportError as exc:
        raise ImportError(
            f"'ragnar_analysis_framework.{name}' requires the symbex extra "
            f"(pip install ragnar-analysis-framework[symbex]).  "
            f"Original error: {exc}"
        ) from exc


__all__ = [
    "__version__",
    "ILLevel",
    "Project",
    "Factory",
    "SimProcedure",
]
