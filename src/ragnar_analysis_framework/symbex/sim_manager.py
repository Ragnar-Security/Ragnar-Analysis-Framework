"""SimulationManager — angr-style stashed exploration surface.

The ``SimulationManager`` is the central object for symbolic execution.
It holds a collection of *stashes* (named lists of ``SimState``s) and
drives exploration by stepping states from one stash to others.

Architecture (migration-by-encapsulation)
-----------------------------------------
This module encapsulates the proven worklist mechanics from
``symbex.driver`` UNCHANGED:

* ``_SymbexAdapter`` — the IF / STORE / LOAD interceptor.
* ``_is_feasible(state)`` — feasibility check via ``state.solver``.
* ``_clone_state`` — fork-safe snapshot.
* ``_branch_predicate`` — z3 BoolRef for one branch of an IF.

The outer loop structure is now the SimulationManager's ``step()`` /
``run()`` API rather than a bare ``while worklist:`` block. The
``symbex_function`` entry point in ``symbex.driver`` is now a thin wrapper
that builds a simgr, runs it to completion, and projects the stashes back
into a
``SymbexReport``.

SimState (was PathState)
------------------------
``SimState`` carries every field of the old ``PathState``:

* ``state``           — the ``State[SymbolicValue]`` for this path.
* ``function``        — the IL function currently being walked.
* ``index``           — current IL instruction index.
* ``depth``           — number of forks taken so far.
* ``loop_counter``    — per-index visit count for the loop guard.

``path_condition`` is no longer stored on ``SimState``.  Instead,
``state.solver`` is the authoritative accumulator of branch predicates:
when the driver forks at an IF, it calls ``child_state.solver.add(predicate)``
on each fork's clone.  ``state.solver.constraints`` IS the path
condition for that state.

Back-compat
~~~~~~~~~~~
``PathState`` is an alias for ``SimState`` — existing imports continue
to work.  ``CompletedPath.path_condition`` is a ``PathCondition``
built by reconstructing it from ``state.solver.constraints``, so the
test assertion ``p.path_condition.expr is not None`` keeps passing.

Stash names (angr-standard)
---------------------------
* ``active``       — states being stepped (the worklist).
* ``deadended``    — states that reached a clean RET (was ``completed_paths``).
* ``found``        — states matching an ``explore(find=)`` predicate.
* ``avoided``      — states matching an ``explore(avoid=)`` predicate.
* ``errored``      — states where an unhandled exception occurred.
* ``unsat``        — states pruned as infeasible by z3 (was just a count).
* ``unconstrained``— states that went to an address without known code.  These
  paths are incomplete.

Budget accounting
-----------------
The three guards from the original driver are preserved:

* ``max_loop_iters`` — per-path loop-visit cap (→ LoopSeer technique).
* ``max_depth``      — per-path fork-depth cap (→ LengthLimiter technique).
* ``fork_budget``    — global fork cap (still a manager-level counter).

Techniques (``LoopSeer`` / ``LengthLimiter``) move over-budget states
into auxiliary stashes and increment ``_budget_exhausted_count``.

Import-time policy
------------------
BN-less and z3-lazy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

from ragnar_analysis_framework.symbex.domain.symbolic import (
    SymbolicValue,
)
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.state import State
from ragnar_analysis_framework.symbex.run_types import DiagnosticCode, RunDiagnostic, RunProgress
from ragnar_analysis_framework.symbex.strict_run import StrictRun

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.symbex.sim_techniques import (
        ExplorationTechnique,
    )


# ----------------------------------------------------------------------
# Logging shim
# ----------------------------------------------------------------------
def _log_warn(msg: str) -> None:
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]
        log_warn(msg)
    except Exception:  # pragma: no cover
        import sys
        print(msg, file=sys.stderr)


def _log_debug(msg: str) -> None:
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]
        log_debug(msg)
    except Exception:  # pragma: no cover
        return


# ----------------------------------------------------------------------
# SimState — one entry in a stash.
# ----------------------------------------------------------------------
@dataclass
class SimState:
    """A point in the symbolic state space managed by SimulationManager.

    Replaces ``PathState`` from the original worklist driver.  Every
    ``PathState`` field is preserved here so the transition is purely
    structural (no semantic change).

    The key architectural difference from ``PathState``: there is no
    ``path_condition`` field here.  The path's accumulated constraints
    live in ``state.solver._constraints``.  Branch predicates are
    added via ``state.solver.add(predicate)`` at fork time; feasibility
    is checked via ``state.solver.satisfiable()``.
    """

    state: State[SymbolicValue]
    function: Any
    index: int
    depth: int
    # loop_counter is keyed by the namespaced loop key `(var_scope, index)`
    # (see ``_loop_key``) so a caller's loop and a descended callee's loop at
    # the same IL index keep independent budgets.  Pre-namespacing callers
    # that constructed a SimState with a bare-int-keyed dict still work — the
    # dict is opaque to the fork/merge copies; only ``_step_one`` reads/writes
    # it via ``_loop_key``.
    loop_counter: dict[Any, int] = field(default_factory=dict)
    path_id: int = 0
    diagnostics: tuple[RunDiagnostic, ...] = ()
    sat_stamp: tuple[Any, int] | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------
    # Convenience properties that forward to state.solver for callers
    # that want a path-condition-like view.
    # ------------------------------------------------------------------
    @property
    def solver(self) -> Any:
        """Forward to ``state.solver``."""
        return self.state.solver


# PathState is preserved as an alias for backward compatibility.
# Existing callers (tests, concolic) that do ``PathState(state=..., ...)``
# continue to work because the constructor argument list is a superset
# of what SimState needs — the only difference is the absence of
# ``path_condition`` (which is now ``state.solver``).
#
# We do NOT make PathState a true alias for SimState because the original
# PathState DOES carry a ``path_condition`` field and some tests construct
# it with that field.  Instead we keep the original PathState importable
# from symbex.driver (where it still lives), and here we just document
# the relationship.
#
# SimState is the canonical name inside this module; PathState is the
# canonical name inside symbex.driver.


# ----------------------------------------------------------------------
# SimulationManager
# ----------------------------------------------------------------------
class SimulationManager:
    """Angr-style symbolic execution manager with named stashes.

    The manager drives exploration by calling ``step()`` until ``active``
    is empty (or a technique signals completion).  Each ``step()`` call:

    1. Applies technique ``filter`` hooks to reorder / evict states.
    2. Advances each active state one instruction step.
    3. Routes successors into the appropriate stash.

    Parameters
    ----------
    initial_states : list[SimState]
        The initial states to explore (seeded into ``active``).
    adapter : _SymbexAdapter
        The IF/STORE/LOAD intercepting adapter wrapping the IL adapter.
    fork_budget : int
        Global fork cap.  Forks beyond this cap cause the state to be
        moved to ``errored`` / dropped and ``_budget_exhausted_count``
        to be incremented.
    max_loop_iters : int
        Per-path per-index visit cap.  States that exceed this are dropped
        and counted as budget_exhausted.
    max_depth : int
        Per-path fork-depth cap.  Forks that would exceed this depth are
        dropped.
    """

    def __init__(
        self,
        initial_states: "List[SimState]",
        adapter: Any,  # _SymbexAdapter — avoid circular import at runtime
        fork_budget: int = 256,
        max_loop_iters: int = 32,
        max_depth: int = 64,
        *,
        _strict_run: StrictRun | None = None,
    ) -> None:
        self.stashes: dict[str, List[SimState]] = {
            "active": list(initial_states),
            "deadended": [],
            "found": [],
            "avoided": [],
            "errored": [],
            "unsat": [],
            "unconstrained": [],
        }
        self._adapter = adapter
        self.strict_run = _strict_run
        self._fork_budget = fork_budget
        self._max_loop_iters = max_loop_iters
        self._max_depth = max_depth
        self._fork_count: int = 0
        self._steps_executed: int = 0
        self._budget_exhausted_count: int = 0
        self._techniques: List[Any] = []  # List[ExplorationTechnique]
        self._last_exception: Optional[Exception] = None

    # ------------------------------------------------------------------
    # Technique registration
    # ------------------------------------------------------------------
    def use_technique(self, technique: "ExplorationTechnique") -> "SimulationManager":
        """Register an ``ExplorationTechnique`` on this manager.

        Calls ``technique.setup(self)`` immediately, then appends the
        technique to the chain.  Returns ``self`` for chaining.
        """
        if self.strict_run is not None:
            from ragnar_analysis_framework.symbex.sim_techniques import BFS, DFS, Explorer

            if type(technique) not in (BFS, DFS, Explorer):
                raise ValueError("strict exploration permits only ordering and goal techniques")
        technique.setup(self)
        self._techniques.append(technique)
        return self

    # ------------------------------------------------------------------
    # Stash convenience properties
    # ------------------------------------------------------------------
    @property
    def active(self) -> "List[SimState]":
        return self.stashes["active"]

    @active.setter
    def active(self, value: "List[SimState]") -> None:
        self.stashes["active"] = value

    @property
    def deadended(self) -> "List[SimState]":
        return self.stashes["deadended"]

    @property
    def found(self) -> "List[SimState]":
        return self.stashes["found"]

    @property
    def avoided(self) -> "List[SimState]":
        return self.stashes["avoided"]

    @property
    def errored(self) -> "List[SimState]":
        return self.stashes["errored"]

    @property
    def unsat(self) -> "List[SimState]":
        return self.stashes["unsat"]

    @property
    def unconstrained(self) -> "List[SimState]":
        return self.stashes["unconstrained"]

    # ------------------------------------------------------------------
    # Move helper
    # ------------------------------------------------------------------
    def move(
        self,
        from_stash: str,
        to_stash: str,
        filter: Optional[Callable[["SimState"], bool]] = None,
    ) -> "SimulationManager":
        """Move states from ``from_stash`` to ``to_stash``.

        If ``filter`` is given, only states for which ``filter(state)``
        returns True are moved.  The rest stay in ``from_stash``.

        Creates ``to_stash`` if it does not exist.  Returns ``self``
        for chaining.
        """
        self.stashes.setdefault(to_stash, [])
        src = self.stashes.get(from_stash, [])
        if filter is None:
            self.stashes[to_stash].extend(src)
            self.stashes[from_stash] = []
        else:
            keep: List[SimState] = []
            move: List[SimState] = []
            for st in src:
                (move if filter(st) else keep).append(st)
            self.stashes[from_stash] = keep
            self.stashes[to_stash].extend(move)
        return self

    # ------------------------------------------------------------------
    # Merge — exact, guard-based state merging
    # ------------------------------------------------------------------
    def merge(
        self,
        stash: str = "active",
        merge_key: Optional[Callable[["SimState"], Any]] = None,
    ) -> "SimulationManager":
        """Merge states in ``stash`` that share the same cursor into one.

        **Supported envelope (exact within these conditions).**

        merge() is EXACT for ``SymbolicDomain`` states (and exact for the
        *symbolic shadow* of ``ConcolicDomain`` states — see the concolic
        caveat at the end of this docstring) that satisfy ALL of:

        * Both states use ``PagedSymbolicMemory`` AND have no divergent memory
          cells, OR both use ``PagedSymbolicMemory`` with divergent cells
          (which are merged via ``If(g, cell_A, cell_B)``).
        * Both states share identical call stacks (same function-id +
          return-index per frame), enforced by the default merge_key.
        * Both states' plugin state (``posix`` fd buffers AND ``globals``
          dict) is identical — branch divergence in I/O or global state
          is refused rather than silently corrupted.

        Specifically within the supported envelope:

        * Registers that differ are merged as ``If(g, A_val, undef_A)`` /
          ``If(g, undef_B, B_val)`` for one-sided definitions, and
          ``If(g, A_val, B_val)`` for two-sided differences.
        * Memory cells follow the same rule per byte cell.
        * Path conditions: ``Implies(g, pc_A) ∧ Implies(¬g, pc_B) ∧ Or(pc_A, pc_B)``.
        * ``loop_counter`` is merged per-index via ``max`` so loop budgets
          are independent of merge order.

        Registers are merged via ``state.domain.join(a, b, guard=g)`` so the
        domain owns the value type: ``SymbolicDomain`` yields ``SymbolicValue``
        ITEs; ``ConcolicDomain`` yields ``ConcolicValue``s whose symbolic
        shadow is the guarded ITE.

        **ConcolicDomain caveat (not branch-consistent under concrete
        execution).** The merged ``ConcolicValue``'s symbolic shadow is an
        exact ``If(g, A, B)``, but its *concrete* component collapses to A's
        (``ConcolicDomain.join`` warns when a differing ``b.concrete`` is
        dropped). Concolic control flow reads only the concrete track, so a
        merged state resumed under CONCRETE execution follows A's branch; B is
        recoverable only via the symbolic shadow / solver. Merging concolic
        states is sound for solver-driven consumers; it is lossy for concrete
        stepping after the merge. (A guard-aware concrete model is not
        implemented.)

        States outside this envelope are refused with clear errors:

        * ``ConcreteDomain`` (and any domain without a guarded ``join``) raise
          ``TypeError`` — a concrete merge has no symbolic shadow and would be
          lossy.
        * Divergent memory on a non-``PagedSymbolicMemory`` backend raises
          ``TypeError``.
        * Divergent posix/globals plugin state raises ``TypeError``.

        States with different call stacks do NOT group together (the default
        merge_key includes call-stack identity).

        For each group of N ≥ 2 states ``A₁ … Aₙ``:

        1. **Guard variable** — a fresh z3 ``Bool`` named
           ``__merge_guard_<counter>__`` is introduced.  The double-underscore
           prefix ensures the name cannot clash with program variables (IL
           variables are ``undef_N``; path predicates derived from instruction
           comparisons never carry this prefix).  For N=2 the guard is the
           selector: ``g=True`` → recover ``A₁``'s path; ``g=False`` →
           recover ``A₂``'s path.  For N>2 states are merged pairwise (left-
           fold), each recursive merge introducing one guard.

        2. **Register merge** — for each register name in the union of both
           states' register maps:

           * Both have the same value → keep verbatim (no guard).
           * Both have different values → ``If(g, A_val, B_val)``.
           * Only A has the register → ``If(g, A_val, fresh_undef_for_B)``.
           * Only B has the register → ``If(g, fresh_undef_for_A, B_val)``.

        3. **Memory merge** — same one-sided/two-sided rule applied per byte
           cell of ``PagedSymbolicMemory``.  Non-``PagedSymbolicMemory``
           backends with divergent cells raise ``TypeError``.

        4. **Path-condition merge** — the merged solver gets:
           ``Implies(g, pc_A)``, ``Implies(¬g, pc_B)``, ``Or(pc_A, pc_B)``.

        5. **Loop counter merge** — ``merged.loop_counter[idx] = max(A[idx], B[idx])``
           over all indices present in either state.

        6. **Stash replacement** — the N candidates are replaced by the 1
           merged state; singleton groups stay unchanged.

        **Invariants:**

        * Merge is **EXPLICIT ONLY** — ``run()`` / ``step()`` never call
          ``merge()`` automatically.
        * BN-less and z3-lazy — no z3 cost unless ``merge()`` is called.
        * The no-merge default path is completely unchanged.

        Parameters
        ----------
        stash : str
            Which stash to merge.  Default ``"active"``.
        merge_key : callable(SimState) -> hashable, optional
            Controls grouping.  Default: ``(id(fn), index, call_stack_key)``
            where ``call_stack_key`` is a tuple of ``(id(frame.function),
            frame.return_index)`` per frame — two states only merge if they
            are at the same IL instruction AND have identical call stacks.

        Returns
        -------
        SimulationManager
            ``self`` for chaining.

        Raises
        ------
        TypeError
            When a merge-candidate group contains states whose domain is
            neither ``SymbolicDomain`` nor ``ConcolicDomain`` (e.g.
            ``ConcreteDomain``).  A concrete merge has no symbolic shadow and
            would be lossy.
        TypeError
            When two states to be merged have divergent memory cells on a
            non-``PagedSymbolicMemory`` backend.  symbex_function provides a
            ``PagedSymbolicMemory``-backed state automatically.
        TypeError
            When two states to be merged have divergent posix fd buffers or
            globals dict.  Guarded merging of plugin state is not
            implemented.
        ImportError
            When ``z3-solver`` is not installed and a merge is attempted.
        """
        if self.strict_run is not None:
            raise ValueError("strict exploration does not merge path evidence")
        src = self.stashes.get(stash, [])
        if len(src) < 2:
            return self  # nothing to merge

        # Default key: (function identity, IL index, call-stack identity,
        # variable-scope identity).
        #
        # Including the call stack prevents two states at the same cursor
        # but with divergent callers from being fused — a fused state would
        # pop the wrong frame on the next RET.
        #
        # Including var_scope (the per-frame variable namespace, plus each
        # saved frame scope) is REQUIRED for soundness: var_scope is a
        # path-dependent MONOTONIC counter, so two states at the same cursor
        # and call-stack reached via different call histories carry DIVERGENT
        # scope ids.  MLIL/HLIL variables are keyed by (var_scope, name), so
        # merging such states would strand one side's `(scope_B, 'var_8')`
        # under a key the other side never reads — post-merge
        # get_scoped_reg('var_8') would return only `If(g, A, undef)` and the
        # g=False branch would see `undef` instead of B's value (silent false
        # models).  Adding the scope ids to the key keeps divergent-scope
        # states in SEPARATE groups — they are not merged (refuse, don't
        # corrupt), exactly like the divergent-caller case above.
        #
        # (Canonicalizing scope ids by call-stack POSITION would make
        # same-call-stack states mergeable again.  This is the sound minimal
        # approach.)
        if merge_key is None:
            def merge_key(ss: "SimState") -> Any:  # type: ignore[misc]
                cs_key = tuple(
                    (id(frame.function), frame.return_index, frame.var_scope)
                    for frame in ss.state.call_stack
                )
                return (id(ss.function), ss.index, cs_key, ss.state.var_scope)

        # Group states by merge key.
        groups: dict[Any, List[SimState]] = {}
        for ss in src:
            k = merge_key(ss)
            groups.setdefault(k, []).append(ss)

        # For each group: type-check domain, then merge pairwise if ≥ 2.
        result: List[SimState] = []
        for group in groups.values():
            if len(group) == 1:
                result.append(group[0])
                continue
            # Refuse ConcreteDomain (and any other non-guarded-join domain)
            # with a clear error.  SymbolicDomain and ConcolicDomain both
            # implement guard-based ``join`` and merge via the domain-routed
            # register path in ``_merge_two``; ConcreteDomain has no symbolic
            # shadow, so a guard-based merge would collapse to one branch's
            # concrete value (lossy) — refuse rather than silently corrupt.
            for ss in group:
                domain_name = type(ss.state.domain).__name__
                if domain_name not in ("SymbolicDomain", "ConcolicDomain"):
                    raise TypeError(
                        f"SimulationManager.merge() supports SymbolicDomain "
                        f"and ConcolicDomain states; found domain "
                        f"'{domain_name}'.  ConcreteDomain has no symbolic "
                        f"shadow, so a guarded merge would be lossy and is "
                        f"refused."
                    )
            # Left-fold: merge group[0] with group[1], then with group[2], …
            merged_ss = group[0]
            for other_ss in group[1:]:
                merged_ss = _merge_two(merged_ss, other_ss, self)
            result.append(merged_ss)

        self.stashes[stash] = result
        return self

    # ------------------------------------------------------------------
    # Core step — single-pop LIFO/FIFO (matches original worklist)
    # ------------------------------------------------------------------
    def step(self, stash: str = "active") -> "SimulationManager":
        """Pop ONE state from ``stash`` in technique-determined order,
        advance it one instruction, and push successors back.

        **Single-pop semantics:**
        The default exploration order is that of a LIFO worklist
        (``pop()`` → step → append successors): one state is selected per ``step()`` call and
        successors land immediately behind it so DFS dives into the
        newest path on the next call.  Generational/batch stepping
        (snapshot all, step all, push all) diverges from this on any
        CFG shape where a tight budget matters.

        Technique ordering:
        * Techniques' ``filter`` hooks are applied to the whole active
          list to let them reorder or evict states (LoopSeer / LengthLimiter
          still work).  After filtering, the FIRST element of the returned
          list is popped and stepped.
        * DFS reverses the list so index 0 is the newest state (LIFO).
        * BFS leaves the list in insertion order so index 0 is the oldest
          state (FIFO).

        Routing logic:
        * Pending fork → two successors with feasibility check; infeasible
          go to ``unsat``; feasible are prepended to ``active`` so the
          next ``step()`` call dives into them (DFS) or queues them (BFS).
        * CALL → push frame, swap to callee, stays active.
        * RET with empty call stack → move to ``deadended``.
        * RET with non-empty stack → pop frame, resume caller, stays active.
        * GOTO / fall-through → stays active.
        * Exception → stored in ``_last_exception``; state moves to
          ``errored``.  ``symbex_function`` re-raises after run() if
          ``errored`` is non-empty (fail-fast).
        * Budget exceeded → state dropped, counter incremented.

        Returns ``self`` for chaining.
        """
        src = self.stashes.get(stash, [])
        if not src:
            return self

        # Apply technique filter hooks to the full list (allows
        # reordering / eviction).  The FIRST element after filtering
        # is the one we step.
        ordered = list(src)
        for technique in self._techniques:
            ordered = technique.filter(self, ordered, stash)

        if not ordered:
            # All states were evicted by a technique filter.
            self.stashes[stash] = []
            return self

        # Pop the selected state (index 0 after filtering).
        sim_state = ordered[0]
        remaining = ordered[1:]

        # Rebuild the stash from the remaining states.
        self.stashes[stash] = remaining

        # Step the selected state; route successors.
        new_successors: List[SimState] = []
        try:
            self._step_one(sim_state, new_successors)
        except Exception as exc:  # noqa: BLE001
            if self.strict_run is not None:
                self.strict_run.discard(sim_state, exc)
                self.stashes[stash].extend(new_successors)
                return self
            _log_warn(
                f"SimulationManager.step: unhandled exception at "
                f"index {sim_state.index}: {exc!r}; routing to errored"
            )
            self._last_exception = exc
            # Attach the exception to the state too.  ``_last_exception`` is
            # last-write-wins, so a later underconstrained-pointer drop can
            # overwrite an earlier genuine error; the per-state copy lets the
            # driver find a real (non-underconstrained) error to re-raise.
            setattr(sim_state, "_step_error", exc)
            self.stashes["errored"].append(sim_state)
            return self

        # Append successors to the END of the stash (insertion order).
        # Techniques reorder on the next step() call via filter():
        #   DFS reverses the list → newest (last appended) becomes index 0 → stepped first.
        #   BFS leaves in order → oldest (index 0) is stepped first.
        # This single append-to-end rule gives correct DFS and BFS semantics
        # without step() needing to know which technique is installed.
        self.stashes[stash] = self.stashes[stash] + new_successors
        return self

    def _step_one(
        self,
        sim_state: SimState,
        new_active: "List[SimState]",
    ) -> None:
        """Advance one ``SimState`` by one instruction; route the result.

        This is the core of the driver loop, migrated from the
        ``while worklist:`` block in the original ``symbex_function``.
        Logic is preserved exactly — only the data structures changed
        (SimState instead of PathState; state.solver instead of
        PathCondition).
        """
        # Loop bound: bump the visit counter for the current index, then
        # check the limit (matching the original worklist driver's order:
        # bump, check, proceed-or-drop).
        #
        # The key is NAMESPACED by the current frame's variable scope
        # (`state.var_scope`), not the bare IL index.  Under inter-procedural
        # descent a caller's loop at index N and a callee's loop at the SAME
        # index N would otherwise share one `loop_counter[N]` bucket — the
        # callee's iterations would burn the caller's budget (and vice versa),
        # cutting paths that should still be live.  `var_scope` is the same
        # per-frame identity used to namespace MLIL/HLIL variables
        # (`State.push_call` allocates a fresh monotonic scope on every CALL,
        # for ALL IL levels — LLIL bumps it too even though it doesn't key
        # physical registers by it), so `(var_scope, index)` gives each call
        # frame an independent loop budget.
        strict = self.strict_run
        if strict is not None:
            if self._steps_executed >= strict.budgets.max_steps:
                strict.cutoff(sim_state, "total step limit")
                return
            if not strict.admit(sim_state):
                return
        loop_key = _loop_key(sim_state)
        visits = sim_state.loop_counter.get(loop_key, 0) + 1
        sim_state.loop_counter[loop_key] = visits
        if visits > self._max_loop_iters:
            if strict is not None:
                strict.cutoff(sim_state, "loop visit limit")
                return
            _log_debug(
                f"SimulationManager: loop bound ({self._max_loop_iters}) "
                f"hit at index {sim_state.index} scope={sim_state.state.var_scope} "
                f"(visits={visits}); dropping state"
            )
            self._budget_exhausted_count += 1
            return  # drop — no stash placement

        # Sync the state cursor so the IL adapter sees the correct index
        # when it evaluates sub-expressions.
        sim_state.state.curr_function = sim_state.function
        sim_state.state.curr_index = sim_state.index

        # Inject accumulated constraints from state.solver into the memory
        # backend so concretization strategies resolve symbolic addresses
        # soundly.  state.solver IS the authoritative constraint store;
        # PathCondition is not used to build them.
        if strict is not None:
            # Count attempted instructions, including unsupported operations. Preserve
            # read-site notices even when a later operand terminates the instruction.
            self._steps_executed += 1
            try:
                result = self._adapter.step(sim_state.state, sim_state.function, sim_state.index)
            finally:
                for code, message in self._adapter.notices:
                    strict.note(sim_state, DiagnosticCode(code), message)
        else:
            _sync_solver_to_memory(sim_state.state)
            try:
                result = self._adapter.step(sim_state.state, sim_state.function, sim_state.index)
            except NotImplementedError as exc:
                _log_warn(
                    f"SimulationManager: symbolic memory write at index "
                    f"{sim_state.index}: {exc}; treating as no-op and advancing"
                )
                sim_state.index += 1
                self._steps_executed += 1
                new_active.append(sim_state)
                return
            self._steps_executed += 1

        # Fold any symbolic-address STORE pin constraints into state.solver.
        # These are the "any-strategy" pins from LLIL/MLIL/HLIL STORE
        # intercepted by _SymbexAdapter; they must be added to the path's
        # constraint set so future accesses of the same symbolic address
        # land on the same cell.
        if self._adapter.pending_constraints:
            for pin in self._adapter.pending_constraints:
                sim_state.state.solver.add(pin)
            # Re-sync memory backend after adding new pins.
            _sync_solver_to_memory(sim_state.state)

        # Pending fork?
        branches = _pending_branches(self._adapter, result)
        if branches:
            self._fork(sim_state, branches, new_active)
        else:
            self._advance(sim_state, result, new_active)

    def _fork(
        self,
        sim_state: SimState,
        branches: "list[tuple[Any, StepResult]]",
        new_active: "List[SimState]",
    ) -> None:
        """Continue one copy of ``sim_state`` for each feasible branch.

        A fork into N feasible states costs N - 1 of the fork budget, and at
        least one.
        """
        from ragnar_analysis_framework.symbex.driver import _clone_state, _is_feasible_state

        strict = self.strict_run
        # Global fork budget check.
        if self._fork_count >= self._fork_budget:
            if strict is not None:
                strict.cutoff(sim_state, "fork limit")
                return
            _log_debug(
                f"SimulationManager: fork budget ({self._fork_budget}) "
                f"exhausted at index {sim_state.index}; dropping state"
            )
            self._budget_exhausted_count += 1
            return  # drop — no stash placement (legacy behavior)

        # Depth check: applies to the CHILD depth (same as original).
        child_depth = sim_state.depth + 1
        if child_depth > self._max_depth:
            if strict is not None:
                strict.cutoff(sim_state, "fork depth limit")
                return
            _log_debug(
                f"SimulationManager: depth limit ({self._max_depth}) "
                f"reached at index {sim_state.index}; dropping state"
            )
            self._budget_exhausted_count += 1
            return  # drop — no stash placement

        self._fork_count += 1
        feasible = 0
        for predicate, result in branches:
            # Clone the state FIRST (so each branch has an independent
            # solver), then add the branch predicate.
            child_state = _clone_state(sim_state.state)
            child_state.solver.add(predicate)
            child = SimState(
                state=child_state, function=sim_state.function, index=sim_state.index,
                depth=child_depth, loop_counter=dict(sim_state.loop_counter),
                path_id=0, diagnostics=sim_state.diagnostics,
            )
            if strict is not None:
                child.path_id = next(strict.path_ids)
                if strict.admit(child):
                    self._advance(child, result, new_active)
                continue
            if not _is_feasible_state(child_state):
                if result.unresolved is None:
                    child.index = child.index if result.next_index is None else result.next_index
                    self.stashes["unsat"].append(child)
                continue
            feasible += 1
            if feasible > 2:
                if self._fork_count >= self._fork_budget:
                    self._budget_exhausted_count += 1
                    continue
                self._fork_count += 1
            if result.unresolved is not None:
                self._adapter.note_unresolved(result.unresolved)
            self._advance(child, result, new_active)

    def _advance(
        self,
        sim_state: SimState,
        result: "StepResult",
        new_active: "List[SimState]",
    ) -> None:
        """Move ``sim_state`` to where ``result`` says that control goes."""
        strict = self.strict_run
        # CALL: push frame, swap to callee, stay active.
        if result.call_target is not None:
            if strict is not None and sim_state.state.call_depth >= strict.budgets.max_call_depth:
                strict.cutoff(sim_state, "call depth limit")
                return
            if result.is_tail_call and sim_state.state.tail_calls >= self._max_loop_iters:
                # A chain of tail calls is a loop that pushes no frames.
                if strict is not None:
                    strict.cutoff(sim_state, "loop visit limit")
                    return
                _log_debug(
                    f"SimulationManager: loop bound ({self._max_loop_iters}) "
                    f"hit by a chain of tail calls; dropping state"
                )
                self._budget_exhausted_count += 1
                return
            result.enter_callee(sim_state.state, sim_state.index)
            sim_state.function = result.call_target
            sim_state.index = result.next_index or 0
            new_active.append(sim_state)
            return

        # RET: pop frame or complete.
        if result.is_return:
            frame = sim_state.state.pop_call()
            if frame is None and result.unresolved is not None:
                # The run ends in a function that did not run.
                self.stashes["unconstrained"].append(sim_state)
                return
            if frame is None:
                # Clean completion — route to deadended.
                if strict is None:
                    self.stashes["deadended"].append(sim_state)
                else:
                    strict.counts["deadended"] += 1
                return
            sim_state.function = frame.function
            sim_state.index = (
                frame.return_index if result.next_index is None else result.next_index
            )
            new_active.append(sim_state)
            return

        # Explicit branch target (GOTO).
        if result.next_index is not None:
            sim_state.index = result.next_index
            new_active.append(sim_state)
            return

        # A jump or return to an address without known code ends the path.
        if result.unresolved is not None:
            self.stashes["unconstrained"].append(sim_state)
            return

        # Fall through.
        sim_state.index += 1
        new_active.append(sim_state)

    # ------------------------------------------------------------------
    # Run to fixpoint
    # ------------------------------------------------------------------
    def run(
        self,
        n: Optional[int] = None,
        stash: str = "active",
    ) -> "SimulationManager":
        """Call ``step()`` until ``stash`` is empty or a limit is reached.

        Because ``step()`` pops ONE state per call, ``n`` is the maximum
        number of *individual state steps*, not generational rounds.

        Parameters
        ----------
        n : int | None
            Maximum number of ``step()`` calls (one state per call).
            ``None`` = unlimited.
        stash : str
            Which stash to drive.  Almost always ``"active"``.
        """
        i = 0
        while self.stashes.get(stash):
            if n is not None and i >= n:
                break
            if any(t.complete(self) for t in self._techniques):
                break
            self.step(stash=stash)
            i += 1
        return self

    # ------------------------------------------------------------------
    # Goal-directed exploration
    # ------------------------------------------------------------------
    def explore(
        self,
        find: "Union[int, list, Callable[[SimState], bool]]",
        avoid: "Optional[Union[int, list, Callable[[SimState], bool]]]" = None,
        find_stash: str = "found",
        avoid_stash: str = "avoided",
        num_find: int = 1,
        n: "Optional[int]" = None,
    ) -> "SimulationManager":
        """Run goal-directed exploration toward ``find`` while sidestepping ``avoid``.

        This is the headline angr-parity API: the caller specifies *where to
        reach* and (optionally) *what to avoid*, then calls ``explore()``;
        the manager drives the worklist and stops as soon as enough "found"
        states have accumulated.

        Parameters
        ----------
        find : int | list[int] | callable(SimState) -> bool
            The goal.  An ``int`` is treated as a machine address; a list of
            ints is a set of goal addresses; a callable is a predicate applied
            to each active state after every step.  A state "hits" an address
            target when its current IL instruction's ``.address`` attribute
            equals the target (BN IL instructions expose this; BN-less fakes
            return ``None`` and never match address-based goals — use a
            predicate instead for BN-less unit tests).
        avoid : int | list[int] | callable | None
            States that reach any address (or satisfy the predicate) in
            ``avoid`` are moved to ``avoided`` and pruned from ``active``.
            Avoid takes precedence over find: a state matching both is
            avoided, not found.  ``None`` means no avoidance.
        find_stash : str
            Stash name to accumulate found states in.  Default ``"found"``.
        avoid_stash : str
            Stash name to accumulate avoided states in.  Default ``"avoided"``.
        num_find : int
            Stop once ``len(stashes[find_stash]) >= num_find``.  Default 1.
        n : int | None
            Maximum step count (one state per step call).  ``None`` = unlimited.

        Returns
        -------
        SimulationManager
            ``self`` — chainable.  On return, ``simgr.found`` (or the custom
            ``find_stash``) holds the reached states; call
            ``state.solver.eval(...)`` on any of them to extract a concrete
            input.

        Notes
        -----
        ``explore()`` installs an ``Explorer`` ``ExplorationTechnique`` for
        the duration of the call and removes it on return (``finally`` block),
        so successive ``explore()`` / ``run()`` calls do not accumulate stale
        Explorer instances.  The ``Explorer`` hooks into the ``complete()``
        callback: after every ``step()`` it classifies newly-active states
        into found/avoided, then signals completion when ``num_find`` states
        have been collected.  The existing techniques (DFS/BFS, LoopSeer,
        LengthLimiter) compose cleanly with the Explorer because those
        techniques act on ``filter``; Explorer acts on ``complete``.

        **No-solution termination** — when no path reaches ``find``, the
        manager eventually exhausts ``active`` via the budget guards
        (LoopSeer / LengthLimiter / fork_budget) and ``run()`` returns
        naturally with an empty ``found`` stash.  Callers should check
        ``if simgr.found:`` before reading results.

        **HLIL note** — HLIL instructions also expose ``.address`` via
        Binary Ninja, so address-based find/avoid works at LLIL, MLIL, and
        HLIL without any adapter change.  The flattened HLIL instruction
        objects carry the source address of the original HLIL statement.

        The ``branchy`` fixture is a runnable demo target; see
        ``examples/explore_demo.py`` for the invocation.  Targets that read
        input via stdin or argv need the SimOS symbolic-input layer.
        """
        # Import here to avoid a circular import at module load time.
        from ragnar_analysis_framework.symbex.sim_techniques import Explorer

        tech = Explorer(
            find=find,
            avoid=avoid,
            find_stash=find_stash,
            avoid_stash=avoid_stash,
            num_find=num_find,
        )
        # Count only the finds added by THIS call: num_find is a per-call
        # threshold, not an absolute stash size.  Without this baseline a
        # second explore() on a reused manager whose find_stash is already
        # populated would return immediately without ever searching for the
        # new goal.  (Minor, intentional deviation from angr's accumulate
        # semantics, chosen so sequential explore() calls "just work".)
        _baseline = len(self.stashes.get(find_stash, []))
        self.use_technique(tech)
        try:
            # Classify the initial active stash BEFORE stepping.  A state that
            # is already at the find/avoid address when explore() is called must
            # be classified immediately — stepping it first would execute past
            # the target and route it to deadended instead of found/avoided.
            tech._classify(self)
            if len(self.stashes.get(find_stash, [])) - _baseline >= num_find:
                return self

            # Drive the step → classify → check loop.
            i = 0
            while self.stashes.get("active"):
                if n is not None and i >= n:
                    break
                # Check other (non-Explorer) techniques for early completion.
                if any(t.complete(self) for t in self._techniques if t is not tech):
                    break
                self.step(stash="active")
                i += 1
                # Classify newly-active successors and check if we're done.
                tech._classify(self)
                if len(self.stashes.get(find_stash, [])) - _baseline >= num_find:
                    break
        finally:
            # Remove Explorer from the persistent technique chain so successive
            # explore() or run() calls are not polluted by stale goal predicates.
            try:
                self._techniques.remove(tech)
            except ValueError:
                pass  # safety: already removed (shouldn't happen)
        return self

    # ------------------------------------------------------------------
    # Counters (for SymbexReport projection)
    # ------------------------------------------------------------------
    def progress_snapshot(self) -> RunProgress:
        """Exact disposition counts for the strict run, including discarded paths."""
        if self.strict_run is None:
            raise ValueError("bounded progress accounting requires a strict manager")
        return self.strict_run.snapshot(active=len(self.active), steps=self.steps_executed,
                                        forks=self.fork_count)

    @property
    def fork_count(self) -> int:
        return self._fork_count

    @property
    def steps_executed(self) -> int:
        return self._steps_executed

    @property
    def budget_exhausted_count(self) -> int:
        if self.strict_run is not None:
            return self.strict_run.counts["cutoff"]
        return self._budget_exhausted_count

    @property
    def unimplemented(self) -> dict[str, int]:
        """Opcodes the IL adapter skipped, with a count for each."""
        inner = getattr(self._adapter, "_inner", self._adapter)
        return dict(getattr(inner, "unimplemented", {}))

    @property
    def unmodeled_intrinsics(self) -> dict[str, int]:
        """Intrinsics whose effects were not modeled, with a count for each."""
        inner = getattr(self._adapter, "_inner", self._adapter)
        return dict(getattr(inner, "unmodeled_intrinsics", {}))

    @property
    def suspect_lifts(self) -> dict[str, int]:
        """Instructions that ran and that BN is known to lift wrongly, with a count."""
        inner = getattr(self._adapter, "_inner", self._adapter)
        return dict(getattr(inner, "suspect_lifts", {}))

    @property
    def skipped_calls(self) -> dict[str, int]:
        """Calls and jumps whose target did not run, with a count for each."""
        inner = getattr(self._adapter, "_inner", self._adapter)
        return dict(getattr(inner, "skipped_calls", {}))

    def __repr__(self) -> str:
        stash_summary = {k: len(v) for k, v in self.stashes.items() if v}
        # Without these, a search that ran out of budget or skipped an opcode
        # looks the same as one that proved the goal unreachable.
        notes = ""
        if self.budget_exhausted_count:
            notes += f", budget_exhausted={self.budget_exhausted_count}"
        if self.unimplemented:
            notes += f", unimplemented={self.unimplemented}"
        if self.unmodeled_intrinsics:
            notes += f", unmodeled_intrinsics={self.unmodeled_intrinsics}"
        if self.skipped_calls:
            notes += f", skipped_calls={self.skipped_calls}"
        if self.suspect_lifts:
            notes += f", suspect_lifts={self.suspect_lifts}"
        return f"SimulationManager(stashes={stash_summary}{notes})"


# ----------------------------------------------------------------------
# State-merge helpers
# ----------------------------------------------------------------------

# Module-level counter so each merge guard gets a unique name even
# across multiple merge() calls on the same or different managers.
_merge_guard_counter: int = 0


def _merge_two(ss_a: SimState, ss_b: SimState, manager: SimulationManager) -> SimState:
    """Merge two ``SimState``s at the same cursor into one.

    This is the core merge primitive called by ``SimulationManager.merge()``.
    Returns a new ``SimState`` whose:

    * registers are guarded ``If(g, A_val, B_val)`` where both states have
      the register with different values; ``If(g, A_val, undef)`` where only
      A has it; ``If(g, undef, B_val)`` where only B has it; or the shared
      value verbatim where both agree.  One-sided definitions are guarded with
      a fresh undef so the absent side remains unconstrained — NOT forced to
      the present side's value.
    * memory cells follow the same one-sided / two-sided ITE rule
      (``PagedSymbolicMemory`` only; divergent cells on other backends raise).
    * solver constraints encode the exact guard/PC semantics.
    * ``loop_counter`` is the per-index max of A's and B's counts.

    The caller (``SimulationManager.merge()``) is responsible for:
    * Ensuring both states share a domain that implements guarded ``join``
      (``SymbolicDomain`` or ``ConcolicDomain``; ``ConcreteDomain`` is refused
      there).  Divergent register values are routed through
      ``state.domain.join(a, b, guard=g)`` so the domain owns the value type:
      ``SymbolicValue`` ITEs for symbolic states, ``ConcolicValue`` (guarded
      shadow + preserved concrete) for concolic states.
    * Ensuring both states share the same cursor and call-stack key (enforced
      by the default merge_key grouping).

    Raises ``TypeError`` if:
    * Plugin state (posix fd buffers or globals) diverges between A and B.
    * Memory diverges between A and B on a non-``PagedSymbolicMemory`` backend.

    This function is **not exported** in ``__all__`` — callers must go
    through ``SimulationManager.merge()``.
    """
    global _merge_guard_counter

    z3 = _z3()

    # ------------------------------------------------------------------
    # 0. Plugin-state equality check (soundness).
    #
    #    B's posix fd buffers and globals dict are NOT merged — the merged
    #    state inherits A's via the clone.  This is sound only when A and B
    #    agree on all plugin state.  If they differ we refuse rather than
    #    silently keep A's I/O context on both branches.
    # ------------------------------------------------------------------
    _check_plugin_states_equal(ss_a, ss_b)

    # Fresh Boolean guard.  Double-underscore prefix is disjoint from all
    # program-level variable names (IL vars are "undef_N"; path predicates
    # are derived from instruction comparisons and never carry this prefix).
    guard_name = f"__merge_guard_{_merge_guard_counter}__"
    _merge_guard_counter += 1
    g = z3.Bool(guard_name)

    # ------------------------------------------------------------------
    # 1. Clone ss_a's underlying State as the base of the merged state.
    #    We will surgically update registers and memory in place.
    # ------------------------------------------------------------------
    from ragnar_analysis_framework.symbex.driver import _clone_state

    merged_state = _clone_state(ss_a.state)

    # ------------------------------------------------------------------
    # 2. Path-condition merge.
    #
    #    Let pc_A = And(*A.constraints), pc_B = And(*B.constraints).
    #    (An empty constraint list means "True".)
    #
    #    Add to the merged solver:
    #      Implies(g, pc_A)       — g=True  ⇒ A's constraints hold
    #      Implies(¬g, pc_B)      — g=False ⇒ B's constraints hold
    #      Or(pc_A, pc_B)         — reachability: at least one was feasible
    #
    #    This is exact: there is no combination of variable values and guard
    #    values that makes the merged state SAT unless that same combination
    #    is SAT in A (with g=True) or in B (with g=False).
    # ------------------------------------------------------------------
    a_constraints = ss_a.state.solver.constraints
    b_constraints = ss_b.state.solver.constraints

    pc_a = z3.And(*a_constraints) if a_constraints else z3.BoolVal(True)
    pc_b = z3.And(*b_constraints) if b_constraints else z3.BoolVal(True)

    # Reset the merged solver (clone copied A's constraints verbatim;
    # we need the guard-conditioned version instead).
    merged_state.solver.set_constraints([])

    merged_state.solver.add(z3.Implies(g, pc_a))
    merged_state.solver.add(z3.Implies(z3.Not(g), pc_b))
    merged_state.solver.add(z3.Or(pc_a, pc_b))

    # ------------------------------------------------------------------
    # 3. Register merge.
    #
    #    Union the set of register names from both states.  Four cases:
    #    (a) Both absent                    → skip (can't happen given union)
    #    (b) Both present, equal            → keep verbatim (no guard)
    #    (c) Both present, different        → If(g, A_val, B_val)
    #    (d) Only A present (B absent)      → If(g, A_val, undef_for_B)
    #    (e) Only B present (A absent)      → If(g, undef_for_A, B_val)
    #
    #    Cases (d) and (e) use a fresh undef so the absent side is
    #    unconstrained under the branch where it did not exist, exactly
    #    matching what the engine would return for an unset register.
    #
    #    The guarded value is produced by ``domain.join(left, right, guard=g)``
    #    rather than building the ``If`` here directly.  This lets the DOMAIN
    #    own the value type and any concrete-component preservation:
    #
    #    * ``SymbolicDomain.join`` returns ``SymbolicValue(If(g, a, b))``,
    #      coercing the narrower operand up via ZeroExt before the ``If``.
    #    * ``ConcolicDomain.join`` returns a ``ConcolicValue`` whose symbolic
    #      shadow is ``If(g, sym_a, sym_b)`` AND whose concrete component is
    #      preserved (``a.concrete``) — dropping the concrete half would
    #      produce an unsound concolic merge.
    #
    #    ``join`` follows the convention that ``g=True`` recovers the FIRST
    #    operand's path; the merge guard ``g`` selects A (g=True) vs B (g=False),
    #    so A is always the first argument.
    # ------------------------------------------------------------------
    domain = ss_a.state.domain  # SymbolicDomain or ConcolicDomain
    all_regs = set(ss_a.state.regs) | set(ss_b.state.regs)
    for reg_name in all_regs:
        val_a = ss_a.state.regs.get(reg_name)
        val_b = ss_b.state.regs.get(reg_name)

        if val_a is None and val_b is None:
            continue  # shouldn't happen given the union, but guard anyway

        # Determine the natural byte-size for this register (for undef).
        present_val = val_a if val_a is not None else val_b
        reg_size = getattr(present_val, "size", None) or 8

        if val_a is None:
            # Case (e): only B has this register.
            # Guard it: join(undef_for_A, B_val, g) so A's branch (g=True)
            # gets a fresh undef and B's branch (g=False) gets B_val.
            merged_state.regs[reg_name] = domain.join(
                domain.undef(reg_size), val_b, guard=g
            )
            continue

        if val_b is None:
            # Case (d): only A has this register.
            # Guard it: join(A_val, undef_for_B, g) so B's branch (g=False)
            # gets a fresh undef and A's branch (g=True) gets A_val.
            merged_state.regs[reg_name] = domain.join(
                val_a, domain.undef(reg_size), guard=g
            )
            continue

        # Both have it: are they structurally equal?
        if _sym_vals_equal(val_a, val_b):
            # Values agree — no guard needed; clone already has val_a.
            continue

        # Case (c): values differ — domain.join builds the guarded value
        # (If(g, A_val, B_val) symbolically; concrete preserved for concolic).
        merged_state.regs[reg_name] = domain.join(val_a, val_b, guard=g)

    # ------------------------------------------------------------------
    # 4. Memory merge (PagedSymbolicMemory).
    #
    #    Four cases per byte cell, mirroring the register logic:
    #    (a) Both absent                 → skip
    #    (b) Both present, equal         → keep verbatim
    #    (c) Both present, different     → If(g, cell_A, cell_B)
    #    (d) Only A present              → If(g, cell_A, undef_byte)
    #    (e) Only B present              → If(g, undef_byte, cell_B)
    #
    #    A fresh 8-bit undef symbolises the missing byte on the absent branch.
    # ------------------------------------------------------------------
    from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory

    mem_a = ss_a.state.mem
    mem_b = ss_b.state.mem
    merged_mem = merged_state.mem  # clone already copied A's pages

    if isinstance(mem_a, PagedSymbolicMemory) and isinstance(mem_b, PagedSymbolicMemory):
        pages_a: dict[int, dict[int, Any]] = mem_a._pages
        pages_b: dict[int, dict[int, Any]] = mem_b._pages

        all_page_nos = set(pages_a) | set(pages_b)
        for page_no in all_page_nos:
            page_a = pages_a.get(page_no, {})
            page_b = pages_b.get(page_no, {})
            all_offsets = set(page_a) | set(page_b)
            for off in all_offsets:
                cell_a = page_a.get(off)
                cell_b = page_b.get(off)

                if cell_a is None and cell_b is None:
                    continue

                addr = page_no * PagedSymbolicMemory.PAGE_SIZE + off

                if cell_a is None:
                    # Case (e): only B — If(g, undef_byte, cell_B).
                    undef_byte = z3.BitVec(
                        f"__merge_undef_byte_{addr}_{guard_name}__", 8
                    )
                    merged_mem._set_cell(addr, z3.If(g, undef_byte, _cell_to_expr(cell_b, z3)))
                    continue

                if cell_b is None:
                    # Case (d): only A — If(g, cell_A, undef_byte).
                    # Clone already has cell_A; overwrite with guarded form.
                    undef_byte = z3.BitVec(
                        f"__merge_undef_byte_{addr}_{guard_name}__", 8
                    )
                    merged_mem._set_cell(addr, z3.If(g, _cell_to_expr(cell_a, z3), undef_byte))
                    continue

                # Both have it.
                if _cells_equal(cell_a, cell_b):
                    # Case (b): same cell — no guard needed.
                    continue

                # Case (c): cells differ — If(g, cell_A, cell_B).
                merged_cell = z3.If(g, _cell_to_expr(cell_a, z3), _cell_to_expr(cell_b, z3))
                merged_mem._set_cell(addr, merged_cell)
    else:
        # Non-PagedSymbolicMemory backend.  Register-only merges are fine
        # (the memory loop above just does nothing when there are no paged
        # cells), but divergent memory cells cannot be represented in a
        # concrete-only backend — refuse them explicitly.
        _check_non_paged_memory_nodivergence(mem_a, mem_b)

    # ------------------------------------------------------------------
    # 5. Build the merged SimState (cursor from ss_a).
    #
    #    loop_counter is merged per-index via max so the loop budget is
    #    independent of merge order (A's count alone would
    #    under-count if B has visited some index more).
    # ------------------------------------------------------------------
    merged_loop_counter: dict[int, int] = {}
    for idx in set(ss_a.loop_counter) | set(ss_b.loop_counter):
        merged_loop_counter[idx] = max(
            ss_a.loop_counter.get(idx, 0),
            ss_b.loop_counter.get(idx, 0),
        )

    merged_sim_state = SimState(
        state=merged_state,
        function=ss_a.function,
        index=ss_a.index,
        depth=max(ss_a.depth, ss_b.depth),
        loop_counter=merged_loop_counter,
    )

    _log_debug(
        f"SimulationManager.merge: merged 2 states at "
        f"(fn={getattr(ss_a.function, 'name', '?')}, idx={ss_a.index}) "
        f"with guard {guard_name}"
    )
    return merged_sim_state


# ----------------------------------------------------------------------
# Merge cell/value helpers
# ----------------------------------------------------------------------

def _sym_vals_equal(val_a: Any, val_b: Any) -> bool:
    """Return True if two domain values are structurally equal.

    For ``SymbolicValue``: compare ``sexpr()`` of the wrapped z3 expr.
    For concrete ints or identical objects: ``==`` / ``is``.
    """
    if val_a is val_b:
        return True
    if type(val_a) is not type(val_b):
        return False
    # SymbolicValue: compare z3 sexpr strings.
    expr_a = getattr(val_a, "expr", None)
    expr_b = getattr(val_b, "expr", None)
    if expr_a is not None and expr_b is not None:
        return expr_a.sexpr() == expr_b.sexpr()
    # ConcolicValue: compare concrete component + symbolic shadow.
    sym_a = getattr(val_a, "symbolic", None)
    sym_b = getattr(val_b, "symbolic", None)
    conc_a = getattr(val_a, "concrete", None)
    conc_b = getattr(val_b, "concrete", None)
    if conc_a is not None or conc_b is not None:
        if conc_a != conc_b:
            return False
        if sym_a is None and sym_b is None:
            return True
        if sym_a is None or sym_b is None:
            return False
        return sym_a.sexpr() == sym_b.sexpr()
    # Fallback.
    return val_a == val_b


def _cells_equal(cell_a: Any, cell_b: Any) -> bool:
    """Return True if two memory cells (int byte or z3 BitVecRef) are equal."""
    if type(cell_a) is not type(cell_b):
        return False
    if isinstance(cell_a, int):
        return cell_a == cell_b
    # z3 expr: compare sexpr strings.
    try:
        return cell_a.sexpr() == cell_b.sexpr()
    except Exception:
        return False


def _cell_to_expr(cell: Any, z3: Any) -> Any:
    """Return a 1-byte z3 BitVecRef from a memory cell.

    A concrete ``int`` byte becomes ``BitVecVal(byte, 8)``.
    A symbolic cell is already an 8-bit z3 expression; return it directly.
    """
    if isinstance(cell, int):
        return z3.BitVecVal(cell, 8)
    # Symbolic cell — must be 8-bit (PagedSymbolicMemory invariant).
    return cell


def _check_plugin_states_equal(ss_a: SimState, ss_b: SimState) -> None:
    """Raise ``TypeError`` if the two states' plugin state diverges.

    Compares posix fd buffers and the globals dict.  If either plugin is
    registered in one state and not the other (or both have it but with
    different content), the merge would silently keep A's I/O context on
    both branches — an unsound result.  We refuse instead.

    Only plugins that have already been accessed (registered on the hub)
    are compared.  States that never touched ``state.posix`` or
    ``state.globals`` have no registered plugin there and compare as equal
    by the "neither has it" rule.
    """
    # Compare posix plugin state.
    hub_a = object.__getattribute__(ss_a.state, "__dict__").get("_plugins")
    hub_b = object.__getattribute__(ss_b.state, "__dict__").get("_plugins")

    posix_a = hub_a.get("posix") if hub_a is not None else None
    posix_b = hub_b.get("posix") if hub_b is not None else None

    if posix_a is None and posix_b is None:
        pass  # neither has posix — equal
    elif posix_a is None or posix_b is None:
        raise TypeError(
            "SimulationManager.merge(): cannot merge states with divergent "
            "posix plugin state — one state has 'posix' registered, the "
            "other does not."
        )
    else:
        # Both have posix — compare fd sets and their buffers.
        if set(posix_a._fds) != set(posix_b._fds):
            raise TypeError(
                "SimulationManager.merge(): cannot merge states with "
                "divergent posix fd sets.  States have different open fds: "
                f"A={set(posix_a._fds)}, B={set(posix_b._fds)}."
            )
        for fd in posix_a._fds:
            fd_a = posix_a._fds[fd]
            fd_b = posix_b._fds[fd]
            if fd_a.read_buf != fd_b.read_buf or fd_a.write_buf != fd_b.write_buf:
                raise TypeError(
                    f"SimulationManager.merge(): cannot merge states with "
                    f"divergent posix fd {fd} buffers.  "
                    f"A.read={bytes(fd_a.read_buf)!r}, "
                    f"B.read={bytes(fd_b.read_buf)!r}; "
                    f"A.write={bytes(fd_a.write_buf)!r}, "
                    f"B.write={bytes(fd_b.write_buf)!r}."
                )

    # Compare MMIO devices: queued input and transmitted output are per path.
    mmio_a = hub_a.get("mmio") if hub_a is not None else None
    mmio_b = hub_b.get("mmio") if hub_b is not None else None
    if (mmio_a.snapshot() if mmio_a else []) != (mmio_b.snapshot() if mmio_b else []):
        raise TypeError(
            "SimulationManager.merge(): cannot merge states with divergent "
            "MMIO device state."
        )

    # Compare globals plugin state.
    globals_a = hub_a.get("globals") if hub_a is not None else None
    globals_b = hub_b.get("globals") if hub_b is not None else None

    if globals_a is None and globals_b is None:
        pass  # neither has globals — equal
    elif globals_a is None or globals_b is None:
        raise TypeError(
            "SimulationManager.merge(): cannot merge states with divergent "
            "globals plugin state — one state has 'globals' registered, the "
            "other does not."
        )
    else:
        if globals_a._store != globals_b._store:
            raise TypeError(
                "SimulationManager.merge(): cannot merge states with "
                "divergent globals dicts.  "
                f"A.globals={globals_a._store!r}, "
                f"B.globals={globals_b._store!r}."
            )


def _check_non_paged_memory_nodivergence(mem_a: Any, mem_b: Any) -> None:
    """Raise ``TypeError`` if two non-paged memory backends have divergent cells.

    Called when at least one of the two states does not use
    ``PagedSymbolicMemory``.  A divergent cell (present in one but not the
    other, or present in both with different values) cannot be represented as
    a z3 ``If`` in a concrete-only backend — we refuse rather than silently
    keep A's value.

    If there are NO divergent cells (e.g. both backends have no cells written,
    or all written cells match), merge proceeds normally — register-only
    merges on ``FlatByteMemory``-backed states remain valid.
    """
    # Collect (addr → byte) from each backend.  We use the dict-compat shim
    # (FlatByteMemory exposes .items() → (addr, byte) pairs).
    try:
        cells_a: dict[int, Any] = {addr: byte for addr, byte in mem_a.items()}
    except Exception:
        cells_a = {}
    try:
        cells_b: dict[int, Any] = {addr: byte for addr, byte in mem_b.items()}
    except Exception:
        cells_b = {}

    all_addrs = set(cells_a) | set(cells_b)
    for addr in all_addrs:
        val_a = cells_a.get(addr)
        val_b = cells_b.get(addr)
        if val_a != val_b:
            raise TypeError(
                f"SimulationManager.merge(): cannot merge states with "
                f"divergent memory cells on a non-PagedSymbolicMemory "
                f"backend (addr=0x{addr:x}: A={val_a!r}, B={val_b!r}).  "
                f"symbex_function provides PagedSymbolicMemory-backed states "
                f"automatically."
            )


def _z3() -> Any:
    """Lazy z3 import — mirrors the domain module's pattern."""
    from ragnar_analysis_framework.symbex.domain.symbolic import _z3 as _domain_z3
    return _domain_z3()


# ----------------------------------------------------------------------
# Memory-sync helper (replaces _inject_constraints)
# ----------------------------------------------------------------------
def _pending_branches(adapter: Any, result: StepResult) -> list[tuple[Any, StepResult]]:
    """Return ``(predicate, where to go)`` for each successor of a pending fork.

    A symbolic jump or return has one successor for each known target, and one
    for every other address.
    """
    from ragnar_analysis_framework.symbex.driver import _branch_predicate

    if adapter.pending_fork is not None:
        cond, true_idx, false_idx = adapter.pending_fork
        return [
            (_branch_predicate(cond, take_true=True), StepResult(next_index=true_idx)),
            (_branch_predicate(cond, take_true=False), StepResult(next_index=false_idx)),
        ]
    if not result.choices:
        return []
    z3 = _z3()
    # Several table entries often share one target, such as the default case.
    addresses: dict[StepResult, list[Any]] = {}
    for address, successor in result.choices:
        addresses.setdefault(successor, []).append(result.target.expr == address)
    branches = [(z3.Or(*equal), successor) for successor, equal in addresses.items()]
    listed = z3.Or(*(predicate for predicate, _ in branches))
    branches.append((z3.Not(listed), StepResult(unresolved=result.unresolved)))
    return branches


def _loop_key(sim_state: "SimState") -> tuple[int, int]:
    """Return the namespaced loop-counter key for ``sim_state``.

    The per-path loop bound is keyed by ``(var_scope, index)`` rather than the
    bare IL ``index`` so that, under inter-procedural descent, a caller's loop
    at IL index N and a callee's loop at the same index N do NOT share a single
    ``loop_counter`` bucket.  ``var_scope`` is the current call frame's
    monotonic variable-namespace id (``State.push_call`` allocates a fresh one
    on every CALL, across all IL levels), so each frame gets an independent
    loop budget.

    A guard against the (unusual) case where a state has no ``var_scope``
    attribute keeps this BN-less-test-fake tolerant: it falls back to scope 0,
    reproducing the bare-index behaviour.
    """
    scope = getattr(sim_state.state, "var_scope", 0)
    return (scope, sim_state.index)


def _sync_solver_to_memory(state: "State[SymbolicValue]") -> None:
    """Sync ``state.solver`` constraints into the memory backend.

    ``state.solver`` is
    authoritative.  We read ``state.solver.constraints`` and forward them
    to the memory backend's ``set_constraints`` so the concretization
    strategy layer can resolve symbolic addresses soundly.

    Only ``PagedSymbolicMemory`` exposes ``set_constraints``; the concrete
    ``FlatByteMemory`` does not need it.  We duck-type on the method so
    the manager stays backend-agnostic.
    """
    constraints = state.solver.constraints
    setter = getattr(state.mem, "set_constraints", None)
    if setter is not None:
        setter(constraints)


# ----------------------------------------------------------------------
# Predefined merge-key constructors (merge heuristics)
#
# Each returns a Callable[[SimState], Any] for SimulationManager.merge(
# merge_key=...).  ALL of them append the var_scope guard so divergent-
# scope states are never fused — see the merge() docstring for why
# (MLIL/HLIL variables are keyed by (var_scope, name); fusing divergent
# scopes would strand one side's variables under a key the other never
# reads).  Callers pick the GROUPING policy; soundness is preserved.
# ----------------------------------------------------------------------
def _var_scope_guard(ss: "SimState") -> Any:
    """The call-stack-identity + scope tuple every merge key must include.

    Returns a tuple encoding (a) the current state's var_scope, and (b) the
    full per-frame identity of every call-stack frame — including
    ``id(frame.function)``, ``frame.return_index``, and ``frame.var_scope``.

    Why all three per-frame fields are required
    -------------------------------------------
    *var_scope alone* is insufficient: two states at the same callee IL
    cursor reached from DIFFERENT call sites share identical var_scope values
    but have different ``return_index`` values.  Without ``return_index`` in
    the guard, ``merge_key_by_cursor`` and ``merge_key_by_address`` would
    give them the same key, cause ``_merge_two`` to keep only the first
    state's call_stack, and silently route the other branch to the wrong
    caller on RET.

    The guard intentionally matches the per-frame tuple used by the default
    key (``(id(frame.function), frame.return_index, frame.var_scope)``); the
    only thing ``by_cursor``/``by_address`` drop vs. the default is the
    outermost ``(id(ss.function), ss.index)`` grouping (they use the callee
    cursor or machine address for grouping) — the call-stack guard is
    identical.
    """
    cs_identity = tuple(
        (id(frame.function), frame.return_index, frame.var_scope)
        for frame in ss.state.call_stack
    )
    return (ss.state.var_scope, cs_identity)


def merge_key_default() -> Callable[["SimState"], Any]:
    """The default key: function + index + full call-stack identity + scope.

    Identical to ``merge()``'s built-in default — exposed as a named
    callable for symmetry with the other constructors.
    """

    def key(ss: "SimState") -> Any:
        cs_key = tuple(
            (id(frame.function), frame.return_index, frame.var_scope)
            for frame in ss.state.call_stack
        )
        return (id(ss.function), ss.index, cs_key, ss.state.var_scope)

    return key


def merge_key_by_cursor() -> Callable[["SimState"], Any]:
    """Group by IL cursor (function + index) only, ignoring call-stack identity.

    More aggressive than the default — two states at the same IL instruction
    fuse even if they were reached via different callers.  Still guarded by
    var_scope so divergent-scope states stay separate.  Use when you want
    join-point merging within a single function and accept that the merged
    state's call-stack is taken from the first group member.
    """

    def key(ss: "SimState") -> Any:
        return (id(ss.function), ss.index, _var_scope_guard(ss))

    return key


def merge_key_by_address() -> Callable[["SimState"], Any]:
    """Group by the machine address of the current instruction.

    Useful when several IL nodes share one machine address (multi-µop
    expansion) and you want to merge at machine-instruction granularity.
    Falls back to (id(fn), index) when no address is available (BN-less
    fakes).  Guarded by var_scope.
    """
    from ragnar_analysis_framework.symbex.sim_techniques import _state_address

    def key(ss: "SimState") -> Any:
        addr = _state_address(ss)
        cursor = addr if addr is not None else (id(ss.function), ss.index)
        return (cursor, _var_scope_guard(ss))

    return key


__all__ = [
    "SimState",
    "SimulationManager",
    "_sync_solver_to_memory",
    "merge_key_default",
    "merge_key_by_cursor",
    "merge_key_by_address",
]
