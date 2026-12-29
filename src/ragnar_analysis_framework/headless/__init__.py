"""Headless Binary Ninja entry points.

This package wraps the small ceremony of opening a binary outside of the
Binary Ninja UI so the rest of the framework (CLI, analyses, pipelines)
doesn't have to repeat it.

Import policy: `binaryninja` is *not* on PyPI and is wired into the venv
by Binary Ninja's own installer. To keep this module importable in CI and
unit tests without BN, the BN import is performed lazily inside
`load_binary`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors `analyses.ml.features._log_warn` so the headless layer follows
    the same logging convention without taking a hard dependency on it.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def load_binary(path: Union[str, Path]) -> "BinaryView | None":
    """Open ``path`` headlessly and return the resulting `BinaryView`.

    Uses `binaryninja.load(path)` which, in recent BN releases, handles
    view-type selection and runs analysis to completion before returning.
    The returned view is BN's auto-close handle — callers may use::

        bv = load_binary(path)
        if bv is None:
            return
        with bv:
            ...

    Returns `None` (with a logged warning) when:
      * the file does not exist,
      * `binaryninja` is not importable,
      * BN cannot produce a view for the file.

    The BN module is imported lazily so this package remains importable
    in environments without Binary Ninja (CI, unit tests).
    """
    p = Path(path)
    if not p.exists():
        _log_warn(f"headless.load_binary: file not found: {p}")
        return None

    try:
        import binaryninja  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - exercised only without BN
        _log_warn(f"headless.load_binary: binaryninja import failed: {exc}")
        return None

    try:
        bv = binaryninja.load(str(p))
    except Exception as exc:
        _log_warn(f"headless.load_binary: binaryninja.load({p}) raised: {exc}")
        return None

    if bv is None:
        _log_warn(f"headless.load_binary: binaryninja.load returned None for {p}")
        return None

    return bv


__all__ = ["load_binary"]
