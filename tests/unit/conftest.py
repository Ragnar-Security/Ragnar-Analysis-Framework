"""Pytest fixtures for the unit-test layer.

Unit tests run as if `binaryninja` were not installed (the
`tests/unit/` suite must run without BN). In dev environments
where BN's Python bindings are wired into the venv via `install_api.py`,
the `binaryninja` module IS importable — that breaks tests which assert
log output reached `sys.stderr`, because the canonical `_log_warn` /
`_log_info` shims try BN's logger first and only fall back to stderr on
`ImportError`. When BN is present, the shim calls `log_warn(msg)` and
`capsys` sees nothing.

The fixture below removes any pre-imported `binaryninja*` modules from
`sys.modules` and monkey-patches `builtins.__import__` to raise
`ImportError` for `binaryninja` (and its submodules) for the duration
of each test. The shims' `try: from binaryninja import log_warn` re-runs
on every call, so blocking the import is sufficient — no need to touch
the shim itself.

This makes unit tests deterministic regardless of whether the developer
has run `install_api.py` against their uv venv.
"""

from __future__ import annotations

import builtins
import sys

import pytest


_BLOCKED_PREFIXES = ("binaryninja", "binaryninjaui")


def _is_blocked(name: str) -> bool:
    """True if `name` is `binaryninja[ui]` or one of its submodules."""
    return any(name == p or name.startswith(p + ".") for p in _BLOCKED_PREFIXES)


@pytest.fixture(autouse=True)
def bn_module_doubles(monkeypatch):
    """Block real BN imports; individual adapter tests may supply exact module doubles."""
    doubles = {}
    # `monkeypatch.delitem` reverts on teardown, restoring whatever was
    # there before the test ran. No manual restore loop needed.
    for name in [n for n in list(sys.modules) if _is_blocked(n)]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if not level and name in doubles:
            return doubles[name]
        if _is_blocked(name):
            raise ImportError(
                f"binaryninja import blocked by tests/unit/conftest.py "
                f"(unit tests run without BN); requested: {name!r}"
            )
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    yield doubles
