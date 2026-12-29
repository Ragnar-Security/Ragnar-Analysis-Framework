"""ExplorationTechnique plugin chain for SimulationManager.

Techniques are the angr-style plugin hooks that customise how the
SimulationManager steps and routes states between stashes.  They
compose: ``simgr.use_technique(t)`` adds ``t`` to the chain; all
installed techniques are called in registration order.

Technique contract
------------------
Every technique is a subclass of ``ExplorationTechnique``.  The
SimulationManager calls the technique hooks at the appropriate points:

* ``setup(simgr)`` — called once when ``use_technique`` registers the
  technique.  Use it to attach per-technique state to the manager or
  initialise counters.
* ``filter(simgr, states, stash)`` → list of SimState — called by
  ``step()`` just before advancing states in ``stash``.  The returned
  list replaces the stash content for the step; use it to reorder,
  cap, or split the worklist (e.g. DFS vs BFS ordering).
* ``successors(simgr, state)`` → list of SimState — called by
  ``step()`` in place of the manager's default successor-generation
  if the technique wants to own stepping (rare).  ``None`` means
  "use the default".  Most techniques leave this as ``None``; only
  override it for very deep customisation.
* ``complete(simgr)`` → bool — called by ``run()`` each iteration.
  Return ``True`` to stop even if ``active`` is non-empty.

Ordering techniques (DFS / BFS) override ``filter`` to reorder the
active stash.  Budget techniques (LoopSeer / LengthLimiter) override
``filter`` to move states that have exceeded their budget into a
``looping`` or ``too_long`` stash on the manager.

Import-time policy
------------------
This module is importable without ``binaryninja`` and without ``z3``
(techniques hold no z3 references directly).

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.symbex.sim_manager import SimState, SimulationManager


# ----------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------
class ExplorationTechnique:
    """Base class for all SimulationManager exploration techniques.

    Subclasses override the hooks they care about; the defaults are
    all pass-through / no-op so techniques compose cleanly.
    """

    def setup(self, simgr: "SimulationManager") -> None:
        """Called once when the technique is registered on ``simgr``."""

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        """Return the (possibly reordered / filtered) state list for ``stash``.

        Called by ``SimulationManager.step()`` just before it advances
        the states in ``stash``.  The default returns ``states`` unchanged.
        """
        return states

    def successors(
        self,
        simgr: "SimulationManager",
        state: "SimState",
    ) -> "Optional[List[SimState]]":
        """Optionally override successor generation for ``state``.

        Return a list of ``SimState`` successors, or ``None`` to fall
        through to the manager's default single-step logic.  Most
        techniques leave this as ``None``.
        """
        return None  # default: let the manager handle it

    def complete(self, simgr: "SimulationManager") -> bool:
        """Return True to stop ``run()`` even when ``active`` is non-empty."""
        return False


# ----------------------------------------------------------------------
# Ordering techniques
# ----------------------------------------------------------------------
class DFS(ExplorationTechnique):
    """LIFO (depth-first) ordering of the ``active`` stash.

    This is the default exploration order — it matches today's ``deque``
    worklist which calls ``worklist.pop()`` (stack semantics).

    ``filter`` reverses the active list so the most-recently-added
    state is stepped first.  Because the manager processes states in
    list order and new successors are appended, this is equivalent to
    a LIFO stack.
    """

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        if stash == "active":
            # Return reversed so the last element (newest) is processed
            # first — LIFO / DFS order matching the original deque.pop().
            return list(reversed(states))
        return states


class BFS(ExplorationTechnique):
    """FIFO (breadth-first) ordering of the ``active`` stash.

    ``filter`` returns the active list in insertion order (the default),
    so states are processed oldest-first.  New successors are appended
    to the end, naturally giving BFS order.
    """

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        # Already in insertion order — no reordering needed.
        return states


# ----------------------------------------------------------------------
# Budget techniques (correspond to max_loop_iters / max_depth guards)
# ----------------------------------------------------------------------
class LoopSeer(ExplorationTechnique):
    """Budget guard wrapping ``max_loop_iters``.

    States that visit any one instruction index more than ``bound``
    times are moved to the ``looping`` stash (out of ``active``) and
    counted as ``budget_exhausted_paths`` by the manager.

    This encapsulates the per-path loop-counter guard.  The manager still
    owns the ``loop_counter`` dict on ``SimState``; this technique just
    applies the eviction policy.
    """

    def __init__(self, bound: int = 32) -> None:
        self.bound = bound

    def setup(self, simgr: "SimulationManager") -> None:
        """Ensure the ``looping`` stash exists."""
        simgr.stashes.setdefault("looping", [])

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        """Move states that have exceeded the loop bound to ``looping``."""
        if stash != "active":
            return states
        # Import lazily inside filter to avoid circular import:
        # sim_manager imports sim_techniques, so a module-level import here
        # would create a cycle.  _loop_key is a lightweight tuple builder
        # so the per-call import cost is negligible (Python caches it).
        from ragnar_analysis_framework.symbex.sim_manager import _loop_key
        keep: List[Any] = []
        for st in states:
            visits = st.loop_counter.get(_loop_key(st), 0)
            if visits > self.bound:
                simgr.stashes["looping"].append(st)
                simgr._budget_exhausted_count += 1
            else:
                keep.append(st)
        return keep


class LengthLimiter(ExplorationTechnique):
    """Budget guard wrapping ``max_depth``.

    States whose ``depth`` exceeds ``max_length`` are moved to the
    ``too_long`` stash and counted as ``budget_exhausted_paths``.

    This encapsulates the depth-limit guard applied when states fork.
    """

    def __init__(self, max_length: int = 64) -> None:
        self.max_length = max_length

    def setup(self, simgr: "SimulationManager") -> None:
        """Ensure the ``too_long`` stash exists."""
        simgr.stashes.setdefault("too_long", [])

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        """Move states whose depth exceeds the limit to ``too_long``."""
        if stash != "active":
            return states
        keep: List[Any] = []
        for st in states:
            if st.depth > self.max_length:
                simgr.stashes["too_long"].append(st)
                simgr._budget_exhausted_count += 1
            else:
                keep.append(st)
        return keep


# ----------------------------------------------------------------------
# Explorer technique — goal-directed exploration (find= / avoid=)
# ----------------------------------------------------------------------

#: Type accepted by ``find`` / ``avoid`` in ``Explorer`` and ``explore()``.
#: One or many addresses (int), or a callable predicate.
GoalSpec = Union[int, List[int], Callable[["SimState"], bool]]


def _state_address(sim_state: "SimState") -> Optional[int]:
    """Return the machine address of the current IL instruction, or None.

    BN IL instructions expose a ``.address`` attribute that gives the
    corresponding machine-level address.  We access it as
    ``sim_state.function[sim_state.index].address``.

    The lookup can fail in three legitimate circumstances:

    * **BN-less / fake functions** (unit tests): the fake ``_Fn`` objects do
      not expose ``.address`` on their instruction fakes.  We return ``None``
      so the address-match predicate cleanly misses.
    * **Out-of-bounds index** (dead end): the index has moved past the end of
      the instruction list.  Also ``None``.
    * **Adapter-level functions** (non-BN IL): same — no ``.address``
      attribute on the instruction.

    Predicate find/avoid never calls this function — they evaluate the
    ``SimState`` directly, so the BN-absent case is handled correctly
    regardless.
    """
    try:
        instr = sim_state.function[sim_state.index]
        return getattr(instr, "address", None)
    except Exception:
        return None


def _build_predicate(
    goal: "GoalSpec",
) -> "Callable[[SimState], bool]":
    """Normalise a ``GoalSpec`` into a ``(SimState) -> bool`` predicate.

    * ``int`` → match when the state's current instruction address equals it.
    * ``list`` / ``tuple`` → match when the address is in the set.
    * ``callable`` → used directly.

    The address lookup goes through ``_state_address`` which returns ``None``
    for BN-less fakes — so address-based predicates simply never fire in unit
    tests that do not attach ``.address`` to their fake instructions.  Tests
    that need address-matching in a BN-less environment must attach ``.address``
    to their fake instruction objects (as the integration tests do via real BN).

    **Duplicate-address limitation** — Binary Ninja can emit multiple LLIL or
    MLIL instructions that share the same machine address (e.g. a multi-µop
    expansion of a single machine instruction).  An integer address goal
    matches the *first* IL node that reaches ``active`` with that address,
    which may not be the logical end-of-instruction boundary.  If you need
    cursor-level precision, pass a callable predicate that checks
    ``(sim_state.function, sim_state.index)`` directly instead of an int
    address.
    """
    if callable(goal):
        return goal  # type: ignore[return-value]
    if isinstance(goal, int):
        target = goal
        def _addr_pred(s: "SimState") -> bool:
            addr = _state_address(s)
            return addr is not None and addr == target
        return _addr_pred
    # Iterable of ints.
    targets = frozenset(goal)
    def _addrs_pred(s: "SimState") -> bool:
        addr = _state_address(s)
        return addr is not None and addr in targets
    return _addrs_pred


class Explorer(ExplorationTechnique):
    """Goal-directed exploration — moves states into ``found`` / ``avoided``.

    This is the ``ExplorationTechnique`` that backs
    ``SimulationManager.explore(find=, avoid=)``.  It is registered on the
    manager via ``use_technique`` and then the caller drives the manager with
    ``run()`` (or ``explore()`` does this internally).

    Algorithm (applied during each ``run()`` iteration via ``complete``):

    After each ``step()`` call ``run()`` checks ``complete()``. ``Explorer``
    uses ``complete()`` as its *classification hook* — it is called once per
    ``run()`` iteration and inspects the **whole ``active`` stash** right
    after the step, moving states that match ``avoid`` to ``avoided`` and
    states that match ``find`` to ``found``.  The step that routes a state
    into ``active`` (via fall-through or a branch successor) happens first;
    the Explorer then checks the resulting ``active`` stash and re-routes
    matching states before the next step.

    This design means ``complete`` does two things:
    1. Classifies states: move find→found and avoid→avoided.
    2. Signals completion: return ``True`` when ``len(found) >= num_find``.

    Using ``complete`` (rather than a custom ``run()`` override) keeps the
    technique composable with DFS/BFS/LoopSeer/LengthLimiter — those
    techniques act on ``filter``; Explorer acts on ``complete``.

    Parameters
    ----------
    find : GoalSpec
        Address (int), list of addresses, or ``callable(SimState) -> bool``
        predicate identifying "found" states.
    avoid : GoalSpec | None
        Address, list, or predicate identifying states to prune.  ``avoid``
        states are moved to ``avoided`` and never stepped further.  Avoid
        takes precedence: a state that matches both ``find`` and ``avoid``
        goes to ``avoided``.
    find_stash : str
        Destination stash for matching states.  Default ``"found"``.
    avoid_stash : str
        Destination stash for avoided states.  Default ``"avoided"``.
    num_find : int
        Stop when this many states have accumulated in ``find_stash``.
        Default 1.
    """

    def __init__(
        self,
        find: "GoalSpec",
        avoid: "Optional[GoalSpec]" = None,
        find_stash: str = "found",
        avoid_stash: str = "avoided",
        num_find: int = 1,
    ) -> None:
        self._find_pred = _build_predicate(find)
        self._avoid_pred = _build_predicate(avoid) if avoid is not None else None
        self._find_stash = find_stash
        self._avoid_stash = avoid_stash
        self._num_find = num_find

    def setup(self, simgr: "SimulationManager") -> None:
        """Ensure the target stashes exist on the manager."""
        simgr.stashes.setdefault(self._find_stash, [])
        simgr.stashes.setdefault(self._avoid_stash, [])

    def complete(self, simgr: "SimulationManager") -> bool:
        """Classify newly-active states then check the completion condition.

        Called by ``SimulationManager.run()`` after every ``step()`` call.
        We classify first (so the check sees the updated stash) then signal
        done if ``num_find`` states have accumulated.
        """
        self._classify(simgr)
        return len(simgr.stashes.get(self._find_stash, [])) >= self._num_find

    def _classify(self, simgr: "SimulationManager") -> None:
        """Move active states into found / avoided as appropriate.

        Avoid takes precedence: a state matching both is moved to
        ``avoided``.  This prunes paths through known-bad addresses
        even if they also satisfy the find condition.
        """
        active = simgr.stashes.get("active", [])
        keep: List["SimState"] = []
        for st in active:
            if self._avoid_pred is not None and self._avoid_pred(st):
                destination = self._avoid_stash
                outcome = "avoided"
            elif self._find_pred(st):
                destination = self._find_stash
                outcome = "found"
            else:
                keep.append(st)
                continue
            if simgr.strict_run is not None:
                if not simgr.strict_run.admit(st):
                    continue
                simgr.strict_run.counts[outcome] += 1
                if outcome == "avoided":
                    continue
            simgr.stashes[destination].append(st)
        simgr.stashes["active"] = keep


# ----------------------------------------------------------------------
# MergePoint — automatic state merging when the active stash grows
# ----------------------------------------------------------------------
class MergePoint(ExplorationTechnique):
    """Auto-merge the active stash when it exceeds ``threshold`` states.

    This is the lightweight, Veritesting-flavoured technique: instead of a
    full static-symbolic veritesting analysis, it caps path explosion by
    calling ``simgr.merge(stash, merge_key=...)`` whenever the stash grows
    past ``threshold``.  States that share a merge key fuse into one guarded
    state (``If(g, A, B)``); divergent-scope / divergent-call-stack states
    stay separate (the merge() guard).

    Composes with DFS/BFS/LoopSeer/LengthLimiter: like the budget techniques
    it acts on ``filter``.  Order matters only in that whichever ``filter``
    runs last sees the merged list — registering ``MergePoint`` after the
    ordering technique keeps DFS/BFS ordering applied to the merged set.

    Parameters
    ----------
    threshold : int
        Merge fires when ``len(states) > threshold`` for the watched stash.
        Default 16.
    stash : str
        Which stash to watch / merge.  Default ``"active"``.
    merge_key : callable(SimState) -> hashable, optional
        Grouping policy passed straight to ``simgr.merge``.  ``None`` uses
        merge()'s built-in default (call-stack + var_scope identity).  Use
        ``merge_key_by_cursor()`` for more aggressive join-point merging.
    max_merges : int or None
        Cap on how many times ``filter`` may trigger a merge across the
        lifetime of this technique instance.  ``None`` (default) means
        unlimited.  Use a finite cap to bound path-condition growth: a
        pathological loop that regenerates more than ``threshold`` states
        every step would otherwise merge on every ``filter`` call,
        accumulating ``O(M)`` ``Implies``/``Or`` nodes in the path condition
        and growing nested ITEs without bound.  Once the cap is reached,
        ``filter`` returns the stash list unchanged (no merge, no z3 cost).

    Implementation note on ``filter`` staging
    ------------------------------------------
    ``filter()`` intentionally writes the incoming ``states`` list into
    ``simgr.stashes[stash]`` before calling ``simgr.merge()``, because
    ``merge()`` is stash-based and reads/writes stash content directly.
    This is the ONLY ``ExplorationTechnique`` that touches stash state inside
    ``filter()``; it is deliberate.  ``step()`` overwrites ``stashes[stash]``
    with the merged result immediately after ``filter()`` returns, so no
    stash-state inconsistency can persist.

    z3 note: merging needs z3 (guarded ITEs).  ``filter`` only triggers
    merge when over threshold, so a sub-threshold run pays no z3 cost.
    """

    def __init__(
        self,
        threshold: int = 16,
        stash: str = "active",
        merge_key: "Optional[Callable[[Any], Any]]" = None,
        max_merges: "Optional[int]" = None,
    ) -> None:
        self._threshold = threshold
        self._stash = stash
        self._merge_key = merge_key
        self._max_merges = max_merges
        self._merge_count = 0

    def filter(
        self,
        simgr: "SimulationManager",
        states: "List[SimState]",
        stash: str,
    ) -> "List[SimState]":
        if stash != self._stash or len(states) <= self._threshold:
            return states
        if self._max_merges is not None and self._merge_count >= self._max_merges:
            # Cap reached: skip merging to prevent unbounded path-condition growth.
            return states
        # Reflect the incoming list onto the stash so merge() sees it, then
        # merge and return the collapsed stash content.  See the "staging"
        # note in the docstring for why this is necessary.
        simgr.stashes[stash] = list(states)
        simgr.merge(stash, merge_key=self._merge_key)
        self._merge_count += 1
        return simgr.stashes[stash]


# ``Veritesting`` is an alias for ``MergePoint``, so the familiar angr
# name is usable as the lightweight auto-merge technique.
Veritesting = MergePoint


__all__ = [
    "ExplorationTechnique",
    "DFS",
    "BFS",
    "LoopSeer",
    "LengthLimiter",
    "MergePoint",
    "Veritesting",
    "Explorer",
    "GoalSpec",
    "_build_predicate",
    "_state_address",
]
