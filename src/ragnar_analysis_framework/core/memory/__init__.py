"""core.memory — pluggable memory model for ``State``.

Public surface:

* ``MemoryModel`` — the protocol every memory backend must satisfy.
* ``FlatByteMemory`` — the concrete byte-dict backend (byte-identical to the
  original ``State.memory: dict[int, int]``).  Default for Concrete/Taint.
* ``PagedSymbolicMemory`` — value-carrying, page-backed backend that holds
  concrete-or-symbolic bytes and resolves symbolic-address access via
  concretization strategies.  Used under Symbolic/Concolic.
* Concretization strategies (``eval``/``any``/``min``/``max``/``all``) and the
  ``ConstraintContext`` / ``Resolution`` plumbing they use.

Note: ``PagedSymbolicMemory`` and the concretization strategies have moved to
``ragnar_analysis_framework.symbex.memory.*``.  This ``__init__.py`` re-exports
them from the new locations for backwards compatibility.  The re-exports are
LAZY — importing ``core.memory`` does NOT import the symbex sub-package.
Access any symbex-backed symbol to trigger the (possibly absent) symbex import
on demand.
"""

from __future__ import annotations

import importlib

from ragnar_analysis_framework.core.memory.base import MemoryModel
from ragnar_analysis_framework.core.memory.flat import FlatByteMemory
from ragnar_analysis_framework.core.memory.tainted import TaintedMemory

# Lazy re-exports of symbex symbols — attr name → module path.
_LAZY_SYMBEX: dict[str, str] = {
    "AllStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "AnyStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "ConcretizationStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "ConstraintContext": "ragnar_analysis_framework.symbex.memory.concretization",
    "EvalStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "MaxStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "MinStrategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "Resolution": "ragnar_analysis_framework.symbex.memory.concretization",
    "make_strategy": "ragnar_analysis_framework.symbex.memory.concretization",
    "PagedSymbolicMemory": "ragnar_analysis_framework.symbex.memory.paged",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_SYMBEX.get(name)
    if module_path is None:
        raise AttributeError(
            f"module 'ragnar_analysis_framework.core.memory' has no attribute {name!r}"
        )
    try:
        mod = importlib.import_module(module_path)
        obj = getattr(mod, name)
        # Cache in globals so subsequent accesses skip __getattr__
        globals()[name] = obj
        return obj
    except ImportError as exc:
        raise ImportError(
            f"'ragnar_analysis_framework.core.memory.{name}' requires the symbex extra "
            f"(pip install ragnar-analysis-framework[symbex]).  "
            f"Original error: {exc}"
        ) from exc


__all__ = [
    "MemoryModel",
    "FlatByteMemory",
    "PagedSymbolicMemory",
    "TaintedMemory",
    "ConcretizationStrategy",
    "ConstraintContext",
    "Resolution",
    "EvalStrategy",
    "AnyStrategy",
    "MinStrategy",
    "MaxStrategy",
    "AllStrategy",
    "make_strategy",
]
