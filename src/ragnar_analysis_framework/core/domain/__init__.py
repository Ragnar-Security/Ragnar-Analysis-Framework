"""Pluggable value domains for the analysis engine.

See [base.py](base.py) for the `Domain` protocol, [concrete.py](concrete.py)
for the Python-int domain that subsumes today's emulator,
[taint.py](taint.py) for the `(concrete_value, taint_set)` lattice,
[symbex.domain.symbolic](../symbex/domain/symbolic.py) for the z3-BitVec symbolic domain
(lazy z3 import; requires `uv sync --extra symbex` at runtime), and
[symbex.domain.concolic](../symbex/domain/concolic.py) for the concolic mix of concrete
int plus optional z3 BitVec shadow that the concolic driver uses.

Note: ``symbolic`` and ``concolic`` domains have moved to
``ragnar_analysis_framework.symbex.domain.*``.  This ``__init__.py`` re-exports
them from the new locations for backwards compatibility.  The re-exports are
LAZY — importing ``core.domain`` does NOT import the symbex sub-package.
Access ``SymbolicDomain``, ``SymbolicValue``, ``ConcolicDomain``, or
``ConcolicValue`` to trigger the (possibly absent) symbex import on demand.
"""

from __future__ import annotations

import importlib

from ragnar_analysis_framework.core.domain.base import Domain, V
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.domain.taint import (
    TaintDomain,
    TaintedValue,
    tainted,
    untainted,
)

# Lazy re-exports of symbex symbols — attr name → module path.
# Accessing these triggers import of symbex.domain.* on demand.
_LAZY_SYMBEX: dict[str, str] = {
    "ConcolicDomain": "ragnar_analysis_framework.symbex.domain.concolic",
    "ConcolicValue": "ragnar_analysis_framework.symbex.domain.concolic",
    "SymbolicDomain": "ragnar_analysis_framework.symbex.domain.symbolic",
    "SymbolicValue": "ragnar_analysis_framework.symbex.domain.symbolic",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_SYMBEX.get(name)
    if module_path is None:
        raise AttributeError(
            f"module 'ragnar_analysis_framework.core.domain' has no attribute {name!r}"
        )
    try:
        mod = importlib.import_module(module_path)
        obj = getattr(mod, name)
        # Cache in globals so subsequent accesses skip __getattr__
        globals()[name] = obj
        return obj
    except ImportError as exc:
        raise ImportError(
            f"'ragnar_analysis_framework.core.domain.{name}' requires the symbex extra "
            f"(pip install ragnar-analysis-framework[symbex]).  "
            f"Original error: {exc}"
        ) from exc


__all__ = [
    "ConcolicDomain",
    "ConcolicValue",
    "ConcreteDomain",
    "Domain",
    "SymbolicDomain",
    "SymbolicValue",
    "TaintDomain",
    "TaintedValue",
    "V",
    "tainted",
    "untainted",
]
