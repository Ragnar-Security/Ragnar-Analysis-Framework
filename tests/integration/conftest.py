"""Integration test conftest: ensure the dev src/ package takes priority.

Problem
-------
When `binaryninja.load()` is called anywhere during the test session
(including at module import time during collection), BN's plugin system
prepends the BN plugin directory's `src/` path to `sys.path`. If
`ragnar_analysis_framework` was previously installed there, that stale
copy shadows the dev `src/` tree for any module that hasn't been
imported yet.

Previous approach (pytest_runtest_setup) ran AFTER collection, so
sibling integration tests that import ragnar_analysis_framework at module
scope during collection (e.g. test_cli.py, test_features.py) could bind
the stale copy during collection and hold it for the whole session.

Fix
---
`pytest_configure` runs before any test modules are imported or
collected. We insert the dev `src/` at position 0 here, before BN's
plugin loader gets a chance to prepend its own path. We also register a
`binaryninja.load` monkey-patch via a session-scoped autouse fixture that
re-checks and re-promotes the dev src after BN's plugin system fires
(which happens on the first `binaryninja.load()` call, not at import
time).

The `sys.modules` purge is intentionally dropped from the per-test
hook: once we hold position 0 at configure time and re-promote after the
first load(), Python's import machinery will find the dev tree on every
subsequent import without needing a module cache flush. Flushing the
cache per-test was the workaround for the ordering problem; that
ordering problem is now solved at configure time.
"""

from __future__ import annotations

import os
import sys

import pytest


_DEV_SRC = os.path.normpath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "src")
)

# Ops that BN's plugin loader might add to sys.path that shadow our dev src.
_BN_PLUGIN_MARKER = "Binary Ninja/plugins"


def _promote_dev_src() -> None:
    """Move dev src/ to sys.path[0].

    Removes all existing occurrences (there may be one from the venv's
    editable install wiring) then inserts at the front so it wins over
    any BN plugin directory the plugin loader prepended.
    """
    while _DEV_SRC in sys.path:
        sys.path.remove(_DEV_SRC)
    sys.path.insert(0, _DEV_SRC)


def pytest_configure(config):
    """Called very early — before collection, before any test imports.

    Promote the dev src so the first import of ragnar_analysis_framework
    (which may happen during collection in test_cli.py / test_features.py)
    resolves from the dev tree, not from a stale BN plugin copy.
    """
    _promote_dev_src()


@pytest.fixture(autouse=True, scope="session")
def _repromote_after_bn_load(tmp_path_factory):
    """Re-promote dev src/ after the first binaryninja.load() call.

    BN's plugin loader fires on the first binaryninja.load() inside a
    test (not at import time) and prepends its paths to sys.path,
    temporarily pushing dev src to position N>0. This fixture wraps
    binaryninja.load at session scope to re-promote dev src immediately
    after each load call, keeping us at position 0 for all subsequent
    imports triggered by the test body.

    Only activated when binaryninja is actually importable (skipped
    silently in CI without BN).
    """
    try:
        import binaryninja as _bn  # noqa: PLC0415
    except ImportError:
        yield
        return

    _orig_load = _bn.load

    def _patched_load(*args, **kwargs):
        result = _orig_load(*args, **kwargs)
        # BN's plugin loader may have prepended its path; re-promote ours.
        _promote_dev_src()
        return result

    _bn.load = _patched_load
    try:
        yield
    finally:
        _bn.load = _orig_load
