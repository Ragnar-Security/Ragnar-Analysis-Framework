"""Verify that importing core modules does not eagerly import the symbex sub-package.

This test blocks the ENTIRE ``ragnar_analysis_framework.symbex`` subtree via a
``sys.meta_path`` finder, then asserts that:

* ``import ragnar_analysis_framework`` succeeds.
* ``core.domain``, ``core.memory``, ``core.sim``, and ``core.engine`` all
  import successfully.

The test would FAIL against the old eager-import form of those modules
(where ``core/domain/__init__.py`` etc. imported from ``symbex.*`` at
module top level) and PASS after the lazy-``__getattr__`` conversion.

Note: __init__.py's _LAZY_SYMBEX now points Project/Factory
at symbex.project (not core.sim.project).  We now block the full symbex
subtree, not just symbex.project.
"""

from __future__ import annotations

import importlib
import sys
import types
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec

import pytest

_SYMBEX_PREFIX = "ragnar_analysis_framework.symbex"

# Modules to evict from sys.modules before each block — includes the root
# package so it gets re-imported fresh, and all symbex sub-modules.
_CORE_MODULES_TO_EVICT = [
    "ragnar_analysis_framework",
    "ragnar_analysis_framework.core",
    "ragnar_analysis_framework.core.domain",
    "ragnar_analysis_framework.core.memory",
    "ragnar_analysis_framework.core.sim",
    "ragnar_analysis_framework.core.engine",
]


class _BlockSymbexFinder(MetaPathFinder):
    """A sys.meta_path finder that raises ModuleNotFoundError for any module
    whose name starts with ``ragnar_analysis_framework.symbex``.  Install it
    at the FRONT of sys.meta_path so it intercepts before the real finders.
    """

    def find_spec(
        self,
        fullname: str,
        path: object,
        target: types.ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname == _SYMBEX_PREFIX or fullname.startswith(_SYMBEX_PREFIX + "."):
            raise ModuleNotFoundError(
                f"[test blocker] symbex subtree is not available: {fullname!r}"
            )
        return None  # let other finders handle everything else


def _evict_baf_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove ragnar_analysis_framework and all ragnar_analysis_framework.symbex.*
    entries from sys.modules so re-imports start fresh.
    """
    # Collect all raf-related keys first (can't mutate during iteration).
    raf_keys = [k for k in sys.modules if k.startswith("ragnar_analysis_framework")]
    for key in raf_keys:
        monkeypatch.delitem(sys.modules, key, raising=False)


def _install_symbex_blocker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prepend the blocking finder to sys.meta_path for the duration of the test."""
    blocker = _BlockSymbexFinder()
    new_meta_path = [blocker, *sys.meta_path]
    monkeypatch.setattr(sys, "meta_path", new_meta_path)


def _setup_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evict all raf modules then install the symbex blocker."""
    _evict_baf_modules(monkeypatch)
    _install_symbex_blocker(monkeypatch)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_top_level_import_succeeds_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``import ragnar_analysis_framework`` must not eagerly pull in symbex.*."""
    _setup_block(monkeypatch)
    # Must not raise — Project/Factory/SimProcedure are lazy
    raf = importlib.import_module("ragnar_analysis_framework")
    assert raf.__version__ == "0.1.0"


def test_core_domain_import_succeeds_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``core.domain`` import must not eagerly touch symbex.domain.*."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.domain")
    # Non-symbex symbols must be accessible without triggering the blocker
    assert hasattr(mod, "ConcreteDomain")
    assert hasattr(mod, "TaintDomain")
    assert hasattr(mod, "Domain")


def test_core_memory_import_succeeds_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``core.memory`` import must not eagerly touch symbex.memory.*."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.memory")
    assert hasattr(mod, "FlatByteMemory")
    assert hasattr(mod, "MemoryModel")


def test_core_sim_import_succeeds_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``core.sim`` import must not eagerly touch symbex.simos."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.sim")
    assert hasattr(mod, "PluginHub")
    assert hasattr(mod, "SolverPlugin")
    assert hasattr(mod, "SimProcedure")


def test_core_engine_import_succeeds_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``core.engine`` must not pull in symbex indirectly."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.engine")
    assert mod is not None


def test_ilevel_accessible_without_symbex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ILLevel must remain directly accessible even with symbex blocked."""
    _setup_block(monkeypatch)
    raf = importlib.import_module("ragnar_analysis_framework")
    assert hasattr(raf, "ILLevel")


def test_lazy_symbex_attr_raises_when_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accessing .Project when symbex is blocked must raise ImportError."""
    _setup_block(monkeypatch)
    raf = importlib.import_module("ragnar_analysis_framework")
    with pytest.raises((ImportError, AttributeError)):
        _ = raf.Project


def test_lazy_domain_symbex_attr_raises_when_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accessing SymbolicDomain when symbex is blocked must raise ImportError."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.domain")
    with pytest.raises((ImportError, AttributeError)):
        _ = mod.SymbolicDomain


def test_lazy_memory_symbex_attr_raises_when_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accessing PagedSymbolicMemory when symbex is blocked must raise ImportError."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.memory")
    with pytest.raises((ImportError, AttributeError)):
        _ = mod.PagedSymbolicMemory


def test_lazy_sim_symbex_attr_raises_when_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accessing SimOS when symbex is blocked must raise ImportError."""
    _setup_block(monkeypatch)
    mod = importlib.import_module("ragnar_analysis_framework.core.sim")
    with pytest.raises((ImportError, AttributeError)):
        _ = mod.SimOS
