"""PluginHub — lazily-attached, fork-safe plugin slots on ``State``.

Every plugin is a ``StatePlugin`` subclass.  Plugins are stored in a
``_plugins: dict[str, StatePlugin]`` dict on ``State`` and accessed via
attribute lookup (``state.solver``, ``state.globals``, ``state.posix``).

Fork safety (critical for symbex)
-----------------------------------
When the symbex driver clones a state (``_clone_state``), it calls
``state.clone_plugins(new_state)`` which invokes each plugin's
``clone(new_state)`` hook.  Each plugin returns an *independent* copy:
mutating a forked state's plugin cannot affect the parent's plugin.

BN-less / z3-less importability
---------------------------------
This module contains zero z3 and zero ``binaryninja`` imports.  Plugins
that need z3 (``SolverPlugin``) import it lazily inside their methods.
Importing ``core.sim.plugins`` in a stripped-down venv is always safe.

Conventions (shared with the rest of ``core/``)
-------------------------------------------------
* Logging shim via BN if available, else stderr / drop.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass


class StatePlugin:
    """Base class for all ``State`` plugins.

    Subclasses must implement ``clone(new_state)`` — it is called by
    ``State.clone_plugins`` each time the symbex driver forks a path.
    The returned plugin is installed into the child state and must be
    **independent** of the parent's plugin (no shared mutable references).

    ``set_state`` is called by ``State.register_plugin`` after attaching so
    a plugin can store a back-reference to its owning state (e.g.
    ``SolverPlugin`` needs the state for the ``satisfiable`` helper that
    could later grow to read from state memory).  The default no-ops.
    """

    def set_state(self, state: Any) -> None:  # noqa: ANN401
        """Called when this plugin is registered on ``state``."""

    def clone(self, new_state: Any) -> "StatePlugin":  # noqa: ANN401
        """Return a copy of this plugin for a forked state.

        The returned plugin will be registered on ``new_state`` via
        ``set_state`` immediately after ``clone`` returns.

        **Independence contract — plugin bookkeeping only.**  The clone
        must be independent in its *own* bookkeeping structures (e.g.
        ``SolverPlugin``'s constraint list, ``PosixPlugin``'s fd buffers).
        For plugins that act as pass-through stores (``GlobalsPlugin``),
        the clone is a shallow copy of the store: the dict *structure*
        (key set, key→value mapping) is independent, but mutable *values*
        (e.g. a list stored under a key) are shared by reference.
        Callers who store mutable payloads in a plugin are responsible for
        their own fork-independence — this matches angr's ``state.globals``
        semantics and avoids per-fork deep-copy costs on z3 AST nodes.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.clone() is not implemented"
        )


class PluginHub:
    """Registry of named plugins attached to a ``State``.

    Stored as ``State._plugins: PluginHub`` (not a dataclass field, set
    directly to avoid the generic-dataclass complications with an ``Any``
    field).

    Attribute access on ``State`` for a name that is not a real field or
    method falls through to ``State.__getattr__``, which delegates here.
    """

    def __init__(self) -> None:
        self._plugins: dict[str, StatePlugin] = {}

    def register(self, name: str, plugin: StatePlugin, state: Any) -> None:
        """Register ``plugin`` under ``name`` and call ``plugin.set_state``."""
        self._plugins[name] = plugin
        plugin.set_state(state)

    def get(self, name: str) -> StatePlugin | None:
        """Return the plugin registered under ``name``, or ``None``."""
        return self._plugins.get(name)

    def clone_into(self, new_state: Any) -> "PluginHub":
        """Return a new ``PluginHub`` with each plugin cloned independently.

        Called by ``State.clone_plugins(new_state)`` during a symbex fork.
        Each plugin's ``clone(new_state)`` is called, and the returned
        independent copy is registered on ``new_state`` (``set_state`` fires
        inside the new hub's ``register``).
        """
        new_hub = PluginHub()
        for name, plugin in self._plugins.items():
            child_plugin = plugin.clone(new_state)
            new_hub.register(name, child_plugin, new_state)
        return new_hub

    def __contains__(self, name: str) -> bool:
        return name in self._plugins


__all__ = ["StatePlugin", "PluginHub"]
