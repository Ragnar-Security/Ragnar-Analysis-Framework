"""Component registry for framework extensions."""

from __future__ import annotations

import importlib.metadata as metadata
import sys
import threading
from typing import Any, Callable

VALID_CATEGORIES = frozenset(
    {"analysis", "domain", "representation", "dataset", "model", "task", "index"}
)


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the per-module shim in `headless/__init__.py`. Kept here so
    the registry can surface entry-point load failures without a hard
    dependency on `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:
        print(msg, file=sys.stderr)


class RegistryError(RuntimeError):
    """Raised when registry operations fail."""


class Registry:
    """Typed component registry with fail-fast duplicate checks.

    Thread-safety
    -------------
    All mutation paths (`register`, `discover_entry_points`) and read
    paths (`resolve`, `list`) acquire `self._lock` (an `RLock`) before
    touching `self._items` or `self._discovered`. Using an `RLock` rather
    than a plain `Lock` is important because `discover_entry_points` calls
    `self.register` internally — a plain `Lock` would deadlock on that
    re-entrant acquisition.

    Reload idempotency
    ------------------
    `register` no-ops when the *same* object (by identity, or matching
    ``__module__`` + ``__qualname__``) is re-registered under the same
    category/name. This survives `importlib.reload` on modules that apply
    the `@register(...)` decorator at class-definition time (e.g.
    `embeddings.py`, `index/linear.py`, `representations/vector.py`).
    A genuine duplicate — a *different* object registered under the same
    key — still raises `RegistryError` fail-fast.
    """

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {c: {} for c in VALID_CATEGORIES}
        self._discovered = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, category: str, name: str) -> Callable[[Any], Any]:
        if category not in VALID_CATEGORIES:
            raise RegistryError(f"unknown category {category!r}")

        def deco(obj: Any) -> Any:
            if category == "analysis" and not callable(obj):
                raise RegistryError(f"{category}:{name} must be callable")
            with self._lock:
                bucket = self._items[category]
                if name in bucket:
                    existing = bucket[name]
                    # Idempotent on reload: same object (identity) or same
                    # qualified name (survives reload creating a fresh class
                    # object at the same dotted path).
                    if existing is obj or _same_qualname(existing, obj):
                        return obj
                    raise RegistryError(f"{category}:{name} already registered")
                bucket[name] = obj
            return obj

        return deco

    # ------------------------------------------------------------------
    # Entry-point discovery
    # ------------------------------------------------------------------

    def discover_entry_points(self) -> None:
        """Load and register all installed entry points for this registry.

        Discovery is transactional per entry point: a failing EP (import
        error, registration collision with a *different* object, etc.) is
        logged and skipped so one bad plugin can't block the others.
        `self._discovered` is set in a `finally` block so that a partial
        failure does not cause every subsequent `resolve`/`list` call to
        re-run discovery and re-raise.
        """
        with self._lock:
            if self._discovered:
                return
            try:
                if self is _DEFAULT:
                    # Reserve built-in names before any installed entry points can claim them.
                    from ragnar_analysis_framework.analyses.extensions import _block_count

                    self.register("analysis", "block-count")(_block_count)

                for category in VALID_CATEGORIES:
                    group = f"raf.{category}"
                    for ep in _entry_points_for_group(group):
                        try:
                            obj = ep.load()
                            self.register(category, ep.name)(obj)
                        except (Exception, SystemExit) as exc:
                            # An entry point that exits during import is broken too.
                            _log_warn(
                                f"registry: skipping entry point "
                                f"{group}:{ep.name} — {exc}"
                            )
            finally:
                self._discovered = True

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def resolve(self, category: str, name: str) -> Any:
        self.discover_entry_points()
        with self._lock:
            try:
                return self._items[category][name]
            except KeyError:
                raise RegistryError(
                    f"no {category} registered as {name!r}"
                ) from None

    def list(self, category: str) -> list[str]:
        self.discover_entry_points()
        with self._lock:
            return sorted(self._items.get(category, {}))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _same_qualname(a: Any, b: Any) -> bool:
    """Return True when `a` and `b` share the same module + qualified name.

    Used by `register` to detect a module-reload producing a fresh class
    object at the same logical identity. The identity check (`is`) handles
    the common case; this handles the reload case where `a is b` is False
    but they're the same class re-created after `importlib.reload`.

    Heuristic trade-off: this deliberately favours ``importlib.reload``
    tolerance over collision detection — two genuinely different classes
    that happen to live at the same ``module.qualname`` path (e.g. a
    plugin that shadows a built-in) will be silently accepted rather than
    raising ``RegistryError``. That is the correct behaviour for the
    reload case and acceptable for the rare shadowing case; a stricter
    check would require per-EP versioning, which is not implemented.
    """
    try:
        return (
            getattr(a, "__module__", None) == getattr(b, "__module__", None)
            and getattr(a, "__qualname__", None) == getattr(b, "__qualname__", None)
            and getattr(a, "__qualname__", None) is not None
        )
    except Exception:
        return False


def _entry_points_for_group(group: str) -> list[Any]:
    """Return entry points for `group` using the Python 3.10+ keyword API."""
    return list(metadata.entry_points(group=group))


# ---------------------------------------------------------------------------
# Module-level default registry + convenience wrappers
# ---------------------------------------------------------------------------

_DEFAULT = Registry()
register = _DEFAULT.register
resolve = _DEFAULT.resolve
list_category = _DEFAULT.list


__all__ = [
    "Registry",
    "RegistryError",
    "VALID_CATEGORIES",
    "metadata",
    "register",
    "resolve",
    "list_category",
]
