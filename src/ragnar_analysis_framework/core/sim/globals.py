"""GlobalsPlugin — per-state dict scratchpad (``state.globals``).

Angr exposes ``state.globals`` as a user-level key→value store for
labelling symbolic values, thread IDs, or any other per-path metadata.
For example, storing a symbolic arg there:

    state.globals["password"] = state.solver.BVS("password", 16)
    ...
    print(s.solver.eval(state.globals["password"], cast_to=bytes))

This plugin is a thin dict wrapper that clones with the state on every
symbex fork.

Clone semantics — shallow copy (angr-consistent)
-------------------------------------------------
``GlobalsPlugin.clone`` copies the *dict structure* (key set, key→value
mapping) but does **not** deep-copy the values.  This matches angr's
``state.globals`` semantics and is deliberate:

* The typical values are **immutable** — z3 ``BitVec``/``BoolRef`` AST
  nodes, Python ints, strings.  z3 expressions are never mutated in
  place; operators produce new objects.  For these types a shallow copy
  IS a full independent copy.
* **Mutable values (lists, dicts, custom objects)** stored under a key
  WILL be shared between parent and child forks after a clone.  Callers
  who store mutable payloads own their own fork-independence.  This is
  the same contract angr imposes and avoids paying deep-copy overhead on
  z3 AST nodes (which are shared by design across the entire z3 session).

So: after ``clone``, adding/removing/replacing keys in one fork is
invisible to the other (the dict structure is independent); but mutating
the *object a key points to* is visible to both (the reference is shared).

BN-less / z3-less: zero imports from ``binaryninja`` or ``z3``.
"""

from __future__ import annotations

from typing import Any, Iterator

from ragnar_analysis_framework.core.sim.plugins import StatePlugin


class GlobalsPlugin(StatePlugin):
    """Dict-like scratchpad attached as ``state.globals``.

    Supports all standard dict operations (``[]``, ``get``, ``in``,
    ``keys``, ``values``, ``items``, ``update``, ``pop``, ``len``).
    Clones as a shallow-copied dict on every symbex fork.
    """

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # StatePlugin protocol
    # ------------------------------------------------------------------
    def set_state(self, state: Any) -> None:
        """Store a back-reference to the owning ``State`` (unused today)."""
        self._state = state

    def clone(self, new_state: Any) -> "GlobalsPlugin":
        """Return a shallow-copied ``GlobalsPlugin`` for a forked state.

        The dict *structure* (key membership, key→value assignments) is
        independent: adding/removing/replacing keys in the child does not
        affect the parent.  Mutable *values* are shared by reference
        (shallow copy — angr-consistent; see module docstring).
        """
        child = GlobalsPlugin()
        # Shallow copy: keys and their value-references are copied; the
        # referenced objects themselves are not duplicated.
        child._store = dict(self._store)
        child.set_state(new_state)
        return child

    # ------------------------------------------------------------------
    # Dict interface
    # ------------------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._store[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._store[key] = value

    def __delitem__(self, key: str) -> None:
        del self._store[key]

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __iter__(self) -> Iterator[str]:
        return iter(self._store)

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def pop(self, key: str, *args: Any) -> Any:
        return self._store.pop(key, *args)

    def keys(self) -> Any:
        return self._store.keys()

    def values(self) -> Any:
        return self._store.values()

    def items(self) -> Any:
        return self._store.items()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._store.update(*args, **kwargs)

    def __repr__(self) -> str:
        return f"GlobalsPlugin({self._store!r})"


__all__ = ["GlobalsPlugin"]
