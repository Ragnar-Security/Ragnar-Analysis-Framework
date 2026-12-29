"""Shared Qt lazy-import helper for the plugin widgets package.

`plugin.widgets.taint_viewer` and `plugin.widgets.similar_functions`
both need the same PySide6-preferred / PySide2-fallback import dance
that mirrors `binaryninjaui`'s own selection logic. Rather than copy
the branch into each widget module, we expose a single
`try_import_qt_widgets(names)` helper.

Import-time policy: this module stays importable without any Qt
flavour installed. The actual `from PySide* import ...` lines live
inside `try_import_qt_widgets()` so importing the helper itself
never fails.
"""

from __future__ import annotations

import importlib
from typing import Any


def try_import_qt_widgets(names: tuple[str, ...]) -> tuple[Any, ...]:
    """Import a tuple of `QtWidgets` symbols, preferring PySide6.

    `names` is a tuple of `QtWidgets` class names (e.g. `("QWidget",
    "QLabel", "QTableWidget")`); the helper returns them in the same
    order. Raises `ImportError` when neither PySide6 nor PySide2 is
    importable — callers should treat that as "Qt is unavailable, use
    the log fallback".

    The selection logic mirrors `plugin/commands.py::_import_qt`:
    `binaryninjaui` is consulted (if importable) for its
    `qt_major_version`; outside BN we default to "try PySide6 first,
    then PySide2", which is the order BN's own UI module prefers.
    """
    try:
        binaryninjaui = importlib.import_module("binaryninjaui")
        is_qt6 = (
            "qt_major_version" in binaryninjaui.__dict__
            and binaryninjaui.qt_major_version == 6
        )
    except ImportError:
        # No `binaryninjaui` (running outside BN) — try PySide6 first
        # then fall through to PySide2 the way BN's own UI module does.
        is_qt6 = True

    if is_qt6:
        try:
            module = importlib.import_module("PySide6.QtWidgets")
            return tuple(getattr(module, name) for name in names)
        except ImportError:
            pass  # fall through to PySide2

    module = importlib.import_module("PySide2.QtWidgets")
    return tuple(getattr(module, name) for name in names)


__all__ = ["try_import_qt_widgets"]
