"""Symbolic execution worklist driver.

This module composes the core building blocks
(`Engine`, `LLILAdapter`, `MLILAdapter`, `SymbolicDomain`) into a path-
exploring symbex driver. The high-level idea is the same dispatch loop
the concrete `analyses.emulator` uses, with one twist: every IL `IF`
forks the current `State[SymbolicValue]` into two new states (one for
each branch) and pushes both onto a worklist along with their path
conditions. A z3 solver call prunes infeasible paths so we don't waste
budget exploring contradictions like `x == 1 ∧ x == 2`.

Why a separate driver (not just a richer engine)
-------------------------------------------------

`core.engine.Engine` is intentionally IL-agnostic and *path-oblivious*
— it walks one instruction stream until RET or step budget. Adding
multi-path semantics natively would tangle the engine's contract with
solver concerns the other domains (concrete, taint) don't care about.
Instead, path exploration is implemented in the driver, which uses a thin
adapter wrapper (`_SymbexAdapter`) to intercept `IF` instructions
*before* the engine sees their result. The driver pulls the branch
condition out of the wrapper's `pending_fork` attribute and creates
two new `PathState`s with updated `path_condition`s. Every other
instruction is handed off to the inner LLIL/MLIL adapter unchanged.

Path-explosion guards
---------------------

Three hard limits keep the run bounded:

* `max_depth` — number of forks taken along a single path. Caps the
  IF-chain depth a single state explores. Hitting this counts as
  "budget exhausted" for that path and the state is discarded.
* `max_loop_iters` — how many times any one IL instruction index can
  be revisited along a single path. Loops that exceed this are halted
  (loop bound). Per-path counter, not global.
* `fork_budget` — total forks allowed across the *whole* run. Forks
  beyond the budget cause the current state to be marked exhausted
  without enqueueing its successors. This is the global circuit
  breaker against fan-out from symbolic conditions.

Each guard is its own counter on `SymbexReport` so consumers can see
*which* limit clipped the exploration. None of them are fatal — the
driver returns a `SymbexReport` with whatever completed cleanly, plus
the counts of pruned / exhausted paths.

Out of scope
------------

* **Concolic mixing** — pre-seeding some registers with
  concrete values while leaving others symbolic (see ``concolic.py``).

Symbolic memory writes
----------------------

This driver now seeds ``state.mem`` with a
:class:`~ragnar_analysis_framework.symbex.memory.paged.PagedSymbolicMemory`
(unless the caller already supplied a symbolic backend via ``seed_state``).
A symbolic value spilled to a **concrete** stack slot therefore keeps its
z3 link across the store/load round-trip.  ``FlatByteMemory`` cannot do this:
it raises ``NotImplementedError`` (``SymbolicDomain.value_to_bytes`` can't
serialise a symbolic value).

Before each step the driver syncs the current path condition from
``state.solver.constraints`` into the memory backend via
``_sync_solver_to_memory(state)`` (in ``symbex.sim_manager``) so the
``ConcretizationStrategy`` layer can resolve a genuinely-symbolic *address*
soundly (eval for reads, any for writes).  ``state.solver`` is the
authoritative constraint store.

A ``NotImplementedError`` catch in the SimulationManager step loop is a
safety net for a misconfigured run (a bytes-only backend forced under
``SymbolicDomain``).  In the default configuration (PagedSymbolicMemory)
it never fires; if it does fire, ``symbex_function`` in ``symbex.driver`` re-raises the error
(fail-fast).
* **Interprocedural symbex with summaries.** Procedure summaries from
  `core.procedures` work because they go through the inner adapter
  unchanged; the wrapper only intercepts `IF`. Cross-function symbex
  via call_target also works (the engine's call_target mechanism
  inside the inner adapter still applies). The wrapper doesn't try to
  do anything cleverer than that.

Import-time policy
------------------

This module is importable without `binaryninja`. It is **also** importable
without `z3-solver` installed — the z3 import is lazily routed through
`symbex.domain.symbolic._z3`, so just `from ... import symbex_function`
succeeds in a stripped-down venv. Method calls that need the solver
(`PathCondition.conjoin`, `_is_feasible`) trigger the real import and
raise the standard install-hint error if z3 is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from ragnar_analysis_framework.symbex.domain.symbolic import (
    SymbolicDomain,
    SymbolicValue,
    _z3,
)
from ragnar_analysis_framework.core.arch import prepare_entry, stack_top
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex.memory.concretization import OnUnderconstrained
from ragnar_analysis_framework.core.memory.flat import FlatByteMemory
from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
from ragnar_analysis_framework.core.procedures import ProcedureRegistry
from ragnar_analysis_framework.core.state import CallFrame, State

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]
    from ragnar_analysis_framework.symbex.run_types import RunBudgets
    from ragnar_analysis_framework.symbex.sim_manager import SimulationManager


# ----------------------------------------------------------------------
# Logging shim — match the lazy pattern used across the package.
# ----------------------------------------------------------------------
def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr."""
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _log_debug(msg: str) -> None:
    """Route debug logs through BN's logger if available, else drop."""
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        return


# ----------------------------------------------------------------------
# Path condition — a boolean z3 expression accumulated along a path.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PathCondition:
    """Boolean z3 expression accumulating constraints along a path.

    `expr is None` means "trivially True" — the empty path condition
    before any branch has been taken. Once the driver forks at an IF
    we either conjoin the branch predicate (true branch) or its
    negation (false branch) onto the parent's expression.

    Frozen / immutable so child paths can share a parent's condition
    until they need to conjoin a new term. The new term produces a
    fresh `PathCondition` rather than mutating the parent; this avoids
    aliasing bugs where two child paths would end up sharing a mutable
    z3 `And` node.
    """

    expr: Any = None  # z3 BoolRef, or None for "trivially True"

    def conjoin(self, predicate: Any) -> "PathCondition":
        """Return a new PathCondition with `predicate` AND'd in.

        `predicate` is a z3 BoolRef (already a boolean, not a BitVec).
        Callers that have a BitVec compare result handy must wrap it
        themselves (`predicate != 0`) — the symbex driver does that in
        `_branch_predicate`.
        """
        if self.expr is None:
            return PathCondition(predicate)
        z3 = _z3()
        return PathCondition(z3.And(self.expr, predicate))


# ----------------------------------------------------------------------
# Per-path state — one entry in the worklist.
# ----------------------------------------------------------------------
@dataclass
class PathState:
    """A point in the symbolic state space.

    Attributes:
        state: The `State[SymbolicValue]` for this path. Domain
            instance is shared (immutable), but registers / memory /
            call_stack are owned by this `PathState`.
        function: The IL function (LLIL or MLIL) currently being
            walked. Swaps to the callee on a `CALL` step.
        index: Current IL instruction index inside `function`.
        path_condition: Accumulated z3 boolean expression for this
            path. `expr is None` until the first IF fork.
        depth: How many forks have been taken to reach this path.
            Counted up at each fork, checked against `max_depth`.
        loop_counter: Per-instruction-index visit count for this
            path. Used for the loop bound: if any one index is
            visited more than `max_loop_iters` times the path is
            halted as "budget exhausted".
    """

    state: State[SymbolicValue]
    function: Any
    index: int
    path_condition: PathCondition
    depth: int
    loop_counter: dict[int, int] = field(default_factory=dict)


# ----------------------------------------------------------------------
# Result types — completed paths + budget counters.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CompletedPath:
    """A path that terminated cleanly (RET with empty call stack).

    Holds the final state plus the path condition so callers can
    inspect "what concrete inputs lead here" by handing
    `path_condition.expr` to a fresh z3 Solver.
    """

    final_state: State[SymbolicValue]
    path_condition: PathCondition


@dataclass
class SymbexReport:
    """Outcome of `symbex_function`.

    Attributes:
        completed_paths: Paths that reached a clean RET (the engine's
            call_stack was empty when RET fired). Each entry holds
            both the final state and the path condition that got
            there.
        pruned_paths: How many forks the z3 solver rejected as
            infeasible (e.g. `x == 1 ∧ x == 2`). Counts each unsat
            successor, not each fork — a fork that produces two
            successors of which one is unsat increments by 1.
        budget_exhausted_paths: Paths halted by `max_depth`,
            `max_loop_iters`, or `fork_budget`. The driver does NOT
            distinguish *which* limit fired in this field; turn on
            debug logging to see per-event messages.
        fork_count: Total number of forks the driver took
            (irrespective of whether either successor was pruned).
            Useful as a load metric independent of the final path
            counts.
        steps_executed: Sum of adapter `step()` calls across all
            explored paths. Loose upper bound on solver work.
        errored_paths: Number of states that raised an unexpected
            exception during stepping.  Under normal operation with
            ``PagedSymbolicMemory`` this is zero; a non-zero value
            indicates an adapter bug or unsupported IL opcode.
            ``symbex_function`` re-raises the first such exception
            (fail-fast) after populating
            this field so callers that catch exceptions also see the
            count.
        unconstrained_paths: Paths dropped because a symbolic *address*
            had no path constraint anchoring it to a region (a free
            pointer z3 could only resolve via ``model_completion``).
            Distinct from ``pruned_paths`` (z3-infeasible path
            conditions) and ``budget_exhausted_paths`` (depth/loop/fork
            limits): these paths are *feasible* but resolve a pointer the
            analysis refuses to fabricate.  Populated when the run opts into
            the ``prune`` underconstrained-pointer policy
            (``on_underconstrained="prune"``); under the default ``warn``
            policy the path completes instead and this stays zero.
        suspect_lifts: Instructions that ran and that BN is known to lift
            wrongly, with a count for each.
        incomplete_paths: Paths that went to an address without known code.  They
            are not in ``completed_paths``.
        skipped_calls: Calls and jumps whose target did not run and has no
            summary, with a count for each.  Paths that went through one are
            incomplete.
    """

    completed_paths: list[CompletedPath] = field(default_factory=list)
    pruned_paths: int = 0
    budget_exhausted_paths: int = 0
    fork_count: int = 0
    steps_executed: int = 0
    errored_paths: int = 0
    unconstrained_paths: int = 0
    incomplete_paths: int = 0
    skipped_calls: dict[str, int] = field(default_factory=dict)
    suspect_lifts: dict[str, int] = field(default_factory=dict)


def _only_value(state: "State[SymbolicValue]", value: SymbolicValue) -> Optional[int]:
    """Return the value if the constraints of the path allow only one."""
    values = state.solver.eval(value.expr, 2)
    return values[0] if len(values) == 1 else None


# ----------------------------------------------------------------------
# Adapter wrapper — intercepts IF, STORE, LOAD with symbolic addresses.
# ----------------------------------------------------------------------
class _SymbexAdapter:
    """Wraps an inner LLIL/MLIL/HLIL adapter; intercepts ``IF`` and
    symbolic-address ``STORE``/``LOAD`` instructions.

    The wrapper's ``step()`` checks whether the instruction at
    ``(function, index)`` is an ``IF``. If so, it evaluates the condition
    through the inner adapter's ``_eval``, stashes
    ``(symbolic_cond, true_idx, false_idx)`` on ``self.pending_fork``,
    and returns a no-op ``StepResult`` so the driver knows to fork
    *before* the engine moves the index. For everything else (SET_REG,
    CALL, RET, GOTO, ...) it delegates to the inner adapter's ``step``
    unchanged.

    **Symbolic-address routing (option B)**

    For ``LLIL_STORE`` / ``MLIL_STORE`` (LLIL/MLIL) and ``HLIL_ASSIGN``
    with an ``HLIL_DEREF`` dest (HLIL) where the address evaluates to a
    genuinely-symbolic value (``domain.try_concretize`` returns ``None``),
    the wrapper intercepts the store *before* delegating to the inner
    adapter.  It calls ``mem.store_value_at_expr(addr_expr, value, size,
    domain)`` (which uses the ``any`` strategy to pin the address) and
    stashes the returned pin constraints on ``self.pending_constraints``.
    The driver reads ``pending_constraints`` after every step and conjoins
    them into the path's ``path_condition`` — the soundness guarantee that
    every future access of the same symbolic address lands on the same cell.

    For ``LLIL_LOAD`` / ``MLIL_LOAD`` / ``HLIL_DEREF`` nodes that appear
    as *sub-expressions* (e.g. inside ``SET_REG``/``SET_VAR``/
    ``HLIL_ASSIGN`` on the RHS, or inside ``HLIL_ASSIGN`` on the LHS for
    the value), the inner adapter's visitor would return ``undef`` when the
    address is symbolic.  To intercept without touching the inner adapter's
    code, we **monkey-patch** the inner adapter's load visitor bound methods
    at construction time with a shared ``_make_load_intercept`` closure.
    The inner adapter's ``_eval`` dispatch routes through
    ``getattr(self, "visit_llil_load")``, so our replacement is called
    automatically.  HLIL uses ``visit_hlil_deref`` for the same pattern.

    ``pending_fork`` and ``pending_constraints`` are both reset to ``None``
    / empty at the start of every step so stale state from a prior step
    never leaks through.

    The wrapper does **not** implement ``_VisitorAdapter`` — it only
    needs the ``step()`` method the engine and the driver call.
    """

    # Recognised IF opcodes across IL levels. Listed explicitly
    # rather than substring-matching so a future MLIL_LIFT_IF or
    # similar doesn't silently slip through.
    _IF_OPS = frozenset({"LLIL_IF", "MLIL_IF", "HLIL_IF"})

    # LLIL/MLIL STORE opcodes for symbolic-address interception in step().
    # HLIL stores are HLIL_ASSIGN-with-HLIL_DEREF-dest; handled separately.
    _STORE_OPS = frozenset({"LLIL_STORE", "MLIL_STORE"})

    # HLIL structured-loop opcodes that are intercepted for fork-on-
    # back-edge behaviour.
    # HLIL_DO_WHILE: empirically validated on branchy/_main (body precedes
    #   the node; body_start = min(body_child_idxs); exit = node+1).
    # HLIL_WHILE / HLIL_FOR: NOT included — their post-loop exit index
    #   cannot be safely approximated as node+1 for header-style loops
    #   (the node IS the header; the body follows it, and the real join
    #   point is beyond the body). Forking on a guessed exit would
    #   silently misroute paths. These fall through to the warn-once scan
    #   and then to the inner adapter's degrade stub. WHILE/FOR forking
    #   is not validated.
    # HLIL_SWITCH: excluded — multi-way fan-out is not implemented.
    _HLIL_LOOP_OPS = frozenset({"HLIL_DO_WHILE"})

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        # `pending_fork`: set to a `(cond_symbolic, true_idx, false_idx)`
        # tuple after an IF step. The driver consumes this; `None`
        # means "the last step was not a fork".
        self.pending_fork: Optional[tuple[SymbolicValue, int, int]] = None
        # The manager forks when a jump or return has a symbolic target.
        inner.driver_decides = True
        inner.solve_target = _only_value
        # `pending_constraints`: pin constraints from an any-store on a
        # symbolic address. The driver conjoins them into the path's
        # path_condition after each step. Empty list means no constraints
        # were emitted this step.
        self.pending_constraints: list[Any] = []
        # `unconstrained_count`: number of paths dropped because a symbolic
        # address was underconstrained (the ``prune`` policy raised
        # ``UnderconstrainedPointerError`` while resolving it).  ``step()``
        # catches that error, increments this, and re-raises so the manager
        # routes the offending state to ``errored`` (terminating the path);
        # ``symbex_function`` reads this count into
        # ``SymbexReport.unconstrained_paths`` and treats those errored states
        # as expected (not re-raised).
        self.unconstrained_count: int = 0
        # Monkey-patch the inner adapter's LOAD visitors so symbolic-address
        # loads route through the strategy layer instead of returning undef.
        # The inner adapter's _eval dispatches via getattr(self, "visit_*")
        # so replacing the bound methods on the instance is the correct seam.
        self._install_load_intercepts()

    def note_unresolved(self, name: str) -> None:
        """Record a feasible target without known code."""
        self._inner.note_unresolved(name)

    def _make_load_intercept(self, op_label: str) -> Any:
        """Return a replacement load-visitor closure for *op_label*.

        Shared factory so LLIL, MLIL, and HLIL (which spells load as
        ``HLIL_DEREF``) all use identical logic with no duplication.

        ``op_label`` is used only for log messages (e.g. ``"llil_load"``,
        ``"mlil_load"``, ``"hlil_deref"``).

        The returned closure:

        * Evaluates the address sub-expression (``inst.src`` for LLIL/MLIL
          LOAD and HLIL DEREF — all three have the same field layout for
          the address operand).
        * Fast path: if ``try_concretize`` yields a concrete int, calls
          ``state.load(concrete_addr, inst.size)`` directly.  We avoid
          calling the original (now-replaced) visitor here to prevent a
          double-``_eval`` cycle: the original bound method would call
          ``self._inner._eval(state, inst.src)`` again, which dispatches
          through ``getattr(self._inner, "visit_*")`` — now pointing at our
          replacement — so calling ``orig_visitor`` would re-evaluate the
          address and potentially recurse.
        * Symbolic path: calls ``mem.load_value_at_expr`` via the memory
          backend's read strategy (``eval`` by default — no pin needed for
          reads).  Appends any returned extra constraints to
          ``self.pending_constraints``.
        """
        adapter = self  # captured by closure

        def _load_visitor(state, inst, index):
            addr = self._inner._eval(state, inst.src)
            if addr is None:
                _log_warn(
                    f"_SymbexAdapter.visit_{op_label}: "
                    f"address eval returned None; returning undef({inst.size})"
                )
                return state.domain.undef(inst.size)
            # Concrete fast path — replicate the two lines from the original
            # visitor (try_concretize → state.load) without re-dispatching.
            concrete_addr = state.domain.try_concretize(addr)
            if concrete_addr is not None:
                return state.load(concrete_addr, inst.size)
            # Genuinely-symbolic address: route through the strategy layer.
            _reject_possible_mmio(state, addr, inst.size)
            load_fn = getattr(state.mem, "load_value_at_expr", None)
            if load_fn is None:
                _log_debug(
                    f"_SymbexAdapter.visit_{op_label}: symbolic address at "
                    f"index {index}; backend has no load_value_at_expr; "
                    f"returning undef({inst.size})"
                )
                return state.domain.undef(inst.size)
            addr_expr = _value_expr_from(addr)
            if addr_expr is None:
                _log_debug(
                    f"_SymbexAdapter.visit_{op_label}: symbolic address at "
                    f"index {index} has no z3 expr; returning undef({inst.size})"
                )
                return state.domain.undef(inst.size)
            from ragnar_analysis_framework.core.arch import endianness_of
            value, extra = load_fn(
                addr_expr, inst.size, state.domain,
                endianness=endianness_of(state),
            )
            if extra:
                adapter.pending_constraints.extend(extra)
            if value is None:
                return state.domain.undef(inst.size)
            return value

        return _load_visitor

    def _install_load_intercepts(self) -> None:
        """Monkey-patch the inner adapter's LOAD visitors for symbolic addresses.

        Replaces ``visit_llil_load``, ``visit_mlil_load``, and
        ``visit_hlil_deref`` on the inner adapter *instance* (not the class)
        so the inner adapter's ``_eval`` dispatch (via ``getattr(self,
        "visit_*")``) automatically routes symbolic-address loads through the
        strategy layer.  Concrete addresses go through a direct
        ``state.load(concrete_addr, size)`` call (avoiding a double-``_eval``
        cycle that would occur if we delegated to the replaced original).

        LLIL: ``visit_llil_load`` (the address is ``inst.src``)
        MLIL: ``visit_mlil_load`` (the address is ``inst.src``)
        HLIL: ``visit_hlil_deref`` (the address is ``inst.src``; same layout)

        Thread safety: each ``_SymbexAdapter`` owns one inner adapter;
        the patch is set once at construction — no per-step mutation.

        Discovery note: if you are reading ``LLILAdapter.visit_llil_load``,
        ``MLILAdapter.visit_mlil_load``, or ``HLILAdapter.visit_hlil_deref``
        and wondering why they aren't called for symbolic addresses — this is
        why.  ``_SymbexAdapter._install_load_intercepts`` replaces them on the
        adapter instance at construction time for symbolic-address routing.
        """
        # Patch LLIL load if the inner adapter has one.
        if hasattr(self._inner, "visit_llil_load"):
            self._inner.visit_llil_load = self._make_load_intercept("llil_load")
        # Patch MLIL load if the inner adapter has one.
        if hasattr(self._inner, "visit_mlil_load"):
            self._inner.visit_mlil_load = self._make_load_intercept("mlil_load")
        # Patch HLIL deref (HLIL's spelling of a memory load) if present.
        if hasattr(self._inner, "visit_hlil_deref"):
            self._inner.visit_hlil_deref = self._make_load_intercept("hlil_deref")

    def _concrete_store(
        self, state: State[SymbolicValue], addr: int, instruction: Any, index: int
    ) -> StepResult:
        """Store to an address the caller has already evaluated."""
        value = self._inner._eval(state, instruction.src)
        if value is None:
            _log_warn(
                f"_SymbexAdapter: STORE at index {index} skipped "
                f"(source evaluated to None)"
            )
        else:
            state.store(addr, value, instruction.size)
        return StepResult()

    def _symbolic_store(
        self,
        state: State[SymbolicValue],
        addr_expr: Any,
        src_inst: Any,
        size: int,
        index: int,
        op_label: str,
    ) -> bool:
        """Resolve + pin a symbolic store address, then eval src, then store.

        The ordering here is load-bearing.  A single IL
        instruction that LOADs from and STOREs to the SAME symbolic address
        (e.g. ``*p += 1``) must see the store's address pin BEFORE the LOAD on
        the RHS resolves, or the load and store may land on DIFFERENT concrete
        cells.  ``store_value_at_expr`` resolves-and-stores in one call, which
        evaluates the source value *outside* this method (wrong order); instead
        we:

        1. Resolve the store address via the write strategy (``any`` by
           default) to obtain the chosen concrete cell + the ``addr == chosen``
           pin — WITHOUT storing yet.
        2. Inject the pin into ``state.mem``'s constraint set
           (``set_constraints(current + pin)``) so a concurrent LOAD via
           ``src`` (routed through the monkey-patched load visitor, which reads
           ``state.mem._ctx``) resolves the SAME symbolic address to the SAME
           cell.
        3. Evaluate ``src`` (may trigger that LOAD).
        4. Store the value at the already-chosen concrete cell.

        Returns ``True`` if the store was owned here (caller returns early),
        ``False`` if the address was unsatisfiable / the backend lacks the
        strategy seam (caller falls through to the inner adapter).
        """
        # Backend must expose the strategy seam (PagedSymbolicMemory does).
        resolve_ctx = getattr(state.mem, "_ctx", None)
        write_strategy = getattr(state.mem, "write_strategy", None)
        store_value = getattr(state.mem, "store_value", None)
        set_constraints = getattr(state.mem, "set_constraints", None)
        if (
            resolve_ctx is None
            or write_strategy is None
            or store_value is None
            or set_constraints is None
        ):
            _log_debug(
                f"_SymbexAdapter: {op_label} STORE at index {index} symbolic "
                f"addr but backend lacks strategy seam; falling through "
                f"to inner (no-op store)"
            )
            return False

        # (1) Resolve the store address FIRST — get the chosen cell + pin,
        # without committing the value yet.
        resolution = write_strategy.resolve(addr_expr, size, resolve_ctx)
        if not resolution.addresses:
            _log_debug(
                f"_SymbexAdapter: {op_label} STORE at index {index} symbolic "
                f"addr unsatisfiable under path constraints; no-op store"
            )
            # Address was unsatisfiable: nothing to store, no pin to fold.
            # Owned here (do not double-handle via the inner adapter).
            return True
        chosen = resolution.addresses[0]
        pin_constraints = list(resolution.constraints)

        # (2) Inject the pin into the memory backend's constraint set BEFORE
        # evaluating src, so a concurrent LOAD on the same symbolic address
        # (via the monkey-patched load visitor, which reads state.mem._ctx)
        # resolves to the SAME concrete cell.  This is the coherence fix.
        prior_constraints = list(getattr(resolve_ctx, "constraints", []))
        set_constraints(prior_constraints + pin_constraints)

        # (3) Evaluate the source value — may trigger a LOAD that now sees
        # the store pin and therefore resolves to `chosen` as well.
        value = self._inner._eval(state, src_inst)
        if value is None:
            # Restore the prior constraints (we did not actually store) and
            # fall through to the inner adapter unchanged.
            set_constraints(prior_constraints)
            _log_debug(
                f"_SymbexAdapter: {op_label} STORE at index {index} "
                f"src eval returned None; falling through"
            )
            return False

        # (4) Store the value at the already-resolved concrete cell. Thread
        # endianness so a multi-byte symbolic-address store lays bytes out the
        # same way the concrete-address path does on a BE target.
        from ragnar_analysis_framework.core.arch import endianness_of
        store_value(chosen, value, size, state.domain, endianness_of(state))
        self.pending_constraints.extend(pin_constraints)
        _log_debug(
            f"_SymbexAdapter: symbolic-address {op_label} STORE at index "
            f"{index}; pinned (load+store coherent on same address)"
        )
        return True

    def step(
        self,
        state: State[SymbolicValue],
        function: Any,
        index: int,
    ) -> StepResult:
        """Step one instruction, mapping the underconstrained-pointer policy.

        Thin wrapper over :meth:`_step_impl` that catches
        :class:`UnderconstrainedPointerError` (raised by the ``prune`` policy
        when a symbolic LOAD/STORE address has no anchoring constraint).  On
        catch it increments ``self.unconstrained_count`` and re-raises so the
        SimulationManager routes the offending state to ``errored`` (dropping
        the path); ``symbex_function`` reads the count into
        ``SymbexReport.unconstrained_paths`` and treats those errored states as
        expected rather than fatal.  Every other exception propagates unchanged
        (fail-fast).
        """
        from ragnar_analysis_framework.symbex.memory.concretization import (
            UnderconstrainedPointerError,
        )

        try:
            return self._step_impl(state, function, index)
        except UnderconstrainedPointerError:
            self.unconstrained_count += 1
            raise

    def _step_impl(
        self,
        state: State[SymbolicValue],
        function: Any,
        index: int,
    ) -> StepResult:
        """Forward to inner adapter; intercept IF and symbolic-address STOREs.

        On an IF: evaluate the condition (returns a SymbolicValue),
        record the fork on ``pending_fork``, and return a default
        StepResult. The driver checks ``pending_fork`` *after* every
        step and, when set, forks the path state instead of advancing
        normally.

        On a STORE with a genuinely-symbolic address: evaluate the address
        and value operands via the inner adapter's ``_eval``, call
        ``mem.store_value_at_expr`` (``any`` strategy — pins the address),
        and stash the returned pin constraints on ``self.pending_constraints``.
        The driver conjoins them into the path's ``path_condition`` after the
        step so every future access of the same symbolic address lands on the
        same cell.  A concrete address falls through to the inner adapter's
        ``visit_llil_store`` / ``visit_mlil_store`` unchanged.

        On anything else: pass through to the inner adapter so the
        normal Engine contract is preserved (RET, CALL, SET_REG, ...).
        Symbolic-address LOADs are intercepted transparently via the
        monkey-patched ``visit_llil_load`` / ``visit_mlil_load`` /
        ``visit_hlil_deref`` bound methods installed at construction
        (``_install_load_intercepts``).

        HLIL stores (``HLIL_ASSIGN`` with ``HLIL_DEREF`` dest) are also
        intercepted here when the dest address is symbolic, and the any-store
        pin is folded into ``pending_constraints`` exactly as for LLIL/MLIL
        stores.
        """
        self.pending_fork = None
        self.pending_constraints = []
        try:
            instruction = function[index]
        except (IndexError, KeyError, TypeError):
            # Mirror the engine's defensive "signal return on bad
            # index" behaviour. The driver maps this to a completed
            # path (clean RET) if the call stack is empty.
            return StepResult(is_return=True)
        op = getattr(getattr(instruction, "operation", None), "name", None)
        if op in self._IF_OPS or op in self._STORE_OPS:
            # The inner adapter does not see these instructions.
            self._inner.check_lift(state, function, index, instruction)
        if isinstance(op, str) and op in self._IF_OPS:
            cond = self._inner._eval(state, instruction.condition)
            # For HLIL_IF, .true and .false are HLIL_BLOCK operands (not
            # plain ints). Resolve them to flat instruction indices via the
            # HLIL helpers. For LLIL_IF / MLIL_IF they are already ints.
            if op == "HLIL_IF":
                from ragnar_analysis_framework.core.il_adapter.hlil import (
                    _branch_start,
                    _join_point,
                )
                true_raw = getattr(instruction, "true", None)
                false_raw = getattr(instruction, "false", None)
                # Empty arm (BN emits `if (cond) {} else {...}`) -> None.
                # BOTH arms fall back to the join point, never index + 1:
                # for an empty true arm, index + 1 is the first else-body
                # instruction, so the true edge would wrongly fork into the
                # else body. _join_point is the merge index past both arms.
                true_resolved = _branch_start(true_raw)
                true_idx = (
                    true_resolved
                    if true_resolved is not None
                    else _join_point(instruction)
                )
                false_resolved = _branch_start(false_raw)
                false_idx = (
                    false_resolved
                    if false_resolved is not None
                    else _join_point(instruction)
                )
            else:
                true_idx = int(getattr(instruction, "true", 0))
                false_idx = int(getattr(instruction, "false", 0))
            if cond is None:
                # If the condition couldn't even be evaluated as a
                # value, we can't decide the fork. Fall back to taking
                # the True edge (matches the inner adapter's existing
                # behaviour) and warn — this should be rare under
                # SymbolicDomain because every Domain op produces a
                # value.
                _log_warn(
                    f"_SymbexAdapter: IF at index {index} condition "
                    f"evaluated to None; falling through to True edge"
                )
                return StepResult(next_index=true_idx)
            # A condition that folds to a constant has one successor.  Forking
            # on it would spend the depth and fork budgets on loops that do not
            # depend on the input, such as printing a string.
            concrete = state.domain.try_concretize(cond)
            if concrete is not None:
                return StepResult(next_index=true_idx if concrete else false_idx)
            self.pending_fork = (cond, true_idx, false_idx)
            return StepResult()

        # Symbolic-address STORE interception (option B) — LLIL / MLIL.
        #
        # LLIL_STORE / MLIL_STORE are always top-level statements (not
        # sub-expressions), so intercepting them here in step() is correct.
        # If the address is concrete, store here.  Delegating would evaluate the
        # destination again, and a destination loaded from a device consumes
        # its input each time.
        # If the address is genuinely symbolic, we own the whole store:
        # resolve via the any strategy (which pins the address), perform
        # the store on state.mem, extend self.pending_constraints with the
        # pin(s), and return StepResult() — the driver reads
        # pending_constraints after the step and conjoins them into the
        # path's path_condition.
        #
        # Coherence note: the store address is resolved and pinned BEFORE the
        # source value is evaluated (see ``_symbolic_store``).  This guarantees
        # that an instruction which both LOADs from and STOREs to the SAME
        # symbolic address (e.g. ``*p += 1``) resolves both accesses to the
        # SAME concrete cell — the LOAD on the RHS, routed through the
        # monkey-patched load visitor, sees the store pin already injected into
        # ``state.mem``'s constraint set.
        #
        # ``.extend()`` (inside ``_symbolic_store``) rather than ``= list(...)``
        # so a single instruction that emits multiple pins accumulates all of
        # them rather than losing earlier ones.
        if isinstance(op, str) and op in self._STORE_OPS:
            addr = self._inner._eval(state, instruction.dest)
            if addr is not None:
                concrete_addr = state.domain.try_concretize(addr)
                if concrete_addr is not None:
                    result = self._concrete_store(state, concrete_addr, instruction, index)
                    self._inner.update_base(state)
                    return result
                # Genuinely-symbolic address — route through strategy.
                _reject_possible_mmio(state, addr, instruction.size)
                addr_expr = _value_expr_from(addr)
                if addr_expr is not None:
                    if self._symbolic_store(
                        state,
                        addr_expr,
                        instruction.src,
                        instruction.size,
                        index,
                        "LLIL/MLIL",
                    ):
                        self._inner.update_base(state)
                        return StepResult()
                else:
                    _log_debug(
                        f"_SymbexAdapter: STORE at index {index} "
                        f"has symbolic addr but no z3 expr; "
                        f"falling through to inner (no-op store)"
                    )
            # Operand eval failure: fall through to the inner adapter's STORE
            # handler, which skips the store with a warning.

        # Symbolic-address STORE interception (option B) — HLIL.
        #
        # HLIL spells a memory store as HLIL_ASSIGN where inst.dest is an
        # HLIL_DEREF node (address-of the destination cell).  The inner
        # adapter's visit_hlil_assign already handles the concrete path
        # (try_concretize → state.store); we intercept here when the DEREF's
        # address is genuinely symbolic so the any-strategy pin reaches the
        # path condition.
        #
        # We detect the pattern BEFORE delegating to the inner adapter so we
        # can return StepResult() early (preventing the inner adapter's
        # no-op-on-symbolic-addr branch from swallowing the store silently).
        if isinstance(op, str) and op == "HLIL_ASSIGN":
            dest = getattr(instruction, "dest", None)
            dest_op = getattr(getattr(dest, "operation", None), "name", "")
            if dest_op == "HLIL_DEREF":
                addr_sub = getattr(dest, "src", None)
                if addr_sub is not None:
                    addr = self._inner._eval(state, addr_sub)
                    if addr is not None:
                        concrete_addr = state.domain.try_concretize(addr)
                        if concrete_addr is not None:
                            return self._concrete_store(
                                state, concrete_addr, instruction, index
                            )
                        _reject_possible_mmio(state, addr, instruction.size)
                        addr_expr = _value_expr_from(addr)
                        if addr_expr is not None:
                            if self._symbolic_store(
                                state,
                                addr_expr,
                                instruction.src,
                                instruction.size,
                                index,
                                "HLIL_ASSIGN/DEREF",
                            ):
                                return StepResult()
            # All other HLIL_ASSIGN variants (HLIL_VAR dest, array index,
            # operand-eval failure): fall through to the
            # inner adapter's visit_hlil_assign unchanged.

        # HLIL_DO_WHILE back-edge forking (empirically validated).
        #
        # Body precedes the node in the flat list; body_start = min of all
        # valid body-child instr_index values; exit = node.instr_index + 1.
        # Validated on branchy/_main (body at 7-11, node at 12, exit=13).
        #
        # HLIL_WHILE / HLIL_FOR are NOT in _HLIL_LOOP_OPS and fall through
        # to the inner adapter's degrade stub after the warn-once scan fires.
        if isinstance(op, str) and op in self._HLIL_LOOP_OPS:
            from ragnar_analysis_framework.core.il_adapter.hlil import (
                _collect_valid_idxs,
            )
            cond = self._inner._eval(state, instruction.condition)
            body = getattr(instruction, "body", None)
            body_start: Optional[int] = None
            if body is not None:
                body_idxs = _collect_valid_idxs(body)
                if body_idxs:
                    body_start = min(body_idxs)
            # Exit is always the instruction immediately after the loop node.
            exit_idx = index + 1
            if cond is None:
                _log_warn(
                    f"_SymbexAdapter: {op} at index {index} condition "
                    f"evaluated to None; falling through to exit edge"
                )
                return StepResult(next_index=exit_idx)
            if body_start is None:
                # Degenerate loop with no valid body indices — forking
                # on a self-referential continue would make zero progress.
                # Take only the exit edge; the loop_counter still bounds
                # us but being explicit is safer.
                _log_debug(
                    f"_SymbexAdapter: {op} at index {index} has no valid "
                    f"body indices; skipping continue-fork, taking exit only"
                )
                return StepResult(next_index=exit_idx)
            # Fork: (cond_true=continue, cond_false=exit). Matches
            # HLILAdapter.visit_hlil_do_while: truth=True -> back-edge.
            self.pending_fork = (cond, body_start, exit_idx)
            return StepResult()

        return self._inner.step(state, function, index)


# ----------------------------------------------------------------------
# Path-state utilities.
# ----------------------------------------------------------------------
def _clone_state(state: State[SymbolicValue]) -> State[SymbolicValue]:
    """Snapshot `state` for an outgoing fork.

    Shares the same `bv` and `domain` (both intended to be immutable
    from the engine's perspective) but copies the per-state mutable
    pieces: `regs`, `mem`, `call_stack`, `curr_function` / `curr_index`,
    and all registered plugins (via ``state.clone_plugins``).

    `dict.copy()` is enough for `regs` because its values are immutable
    (`SymbolicValue` is a frozen dataclass).  Memory is cloned via
    ``state.mem.copy()`` — a backend-type-preserving snapshot (not a dict
    round-trip).  This is the correct path so that a future
    ``PagedSymbolicMemory`` backend is not silently downgraded to a
    ``FlatByteMemory`` on every fork.  `call_stack` is a list of
    `CallFrame` dataclasses; we rebuild it to avoid aliasing.

    ``state.clone_plugins(cloned)`` clones the PluginHub: each
    plugin's ``clone(new_state)`` hook produces an independent copy so
    mutations in one fork's ``solver`` / ``globals`` / ``posix`` are
    invisible to sibling forks.
    """
    cloned: State[SymbolicValue] = State(bv=state.bv, domain=state.domain)
    cloned.regs = dict(state.regs)
    cloned.mem = state.mem.copy()
    cloned.call_stack = [
        CallFrame(
            function=f.function,
            return_index=f.return_index,
            var_scope=f.var_scope,
            return_address=f.return_address,
            tail_calls=f.tail_calls,
        )
        for f in state.call_stack
    ]
    cloned.curr_function = state.curr_function
    cloned.curr_index = state.curr_index
    # Preserve the variable-namespace cursor + monotonic allocator so a
    # forked path keeps reading/writing the same per-frame variable map as
    # its parent and continues handing out fresh scopes on future calls.
    cloned.var_scope = state.var_scope
    cloned._var_scope_counter = state._var_scope_counter
    cloned.tail_calls = state.tail_calls
    # Clone all registered plugins — each plugin gets an independent copy
    # so forked states don't share mutable solver/globals/posix state.
    state.clone_plugins(cloned)
    return cloned


def _branch_predicate(cond: SymbolicValue, *, take_true: bool) -> Any:
    """Build a z3 BoolRef predicate for one branch of an IF.

    `cond` is the SymbolicValue returned by evaluating the IF
    condition (a 1-byte BitVec carrying 0 or 1 — see
    `SymbolicDomain._wrap_bool`). The True branch is taken iff
    `cond.expr != 0`; the False branch iff `cond.expr == 0`.

    We do the comparison in z3 BoolRef space rather than carrying
    BitVecs through `path_condition` so the solver doesn't have to
    re-interpret 8-bit-zero vs 8-bit-one as truth values at every
    check.
    """
    z3 = _z3()
    zero = z3.BitVecVal(0, cond.expr.size())
    if take_true:
        return cond.expr != zero
    return cond.expr == zero



def _reject_possible_mmio(state: State[SymbolicValue], addr: Any, size: int) -> None:
    """Raise if the symbolic address ``addr`` can reach a mapped device.

    The strategy layer reads and writes memory directly, so such an access would
    silently miss the device.  Raising ends the path as ``errored`` instead.
    """
    plugin = state._plugins.get("mmio")
    expr = _value_expr_from(addr)
    if plugin is None or expr is None:
        return
    from ragnar_analysis_framework.core.sim.mmio import MMIOAccessError

    z3 = _z3()
    # Widen so that `addr + size` cannot wrap around.
    wide = z3.ZeroExt(8, expr)
    for device in plugin.devices:  # type: ignore[attr-defined]
        overlaps = z3.And(
            z3.ULT(wide, device.base + device.size), z3.UGT(wide + size, device.base)
        )
        if state.solver.satisfiable(extra=[overlaps]):
            raise MMIOAccessError(
                f"symbolic {size}-byte access may reach the device at {device.base:#x}; "
                f"constrain the address"
            )


def _value_expr_from(value: Any) -> Any:
    """Extract a raw z3 ``BitVecRef`` from a domain value, or ``None``.

    Handles ``SymbolicValue`` (``.expr``) and ``ConcolicValue`` (``.symbolic``).
    Returns ``None`` if neither attribute holds an expression.  Used by the
    symbolic-address STORE/LOAD intercepts in ``_SymbexAdapter`` to unwrap the
    address value before passing it to the strategy layer, which expects a raw
    z3 expression (not a wrapper).
    """
    expr = getattr(value, "expr", None)
    if expr is not None:
        return expr
    expr = getattr(value, "symbolic", None)
    if expr is not None:
        return expr
    return None


def _concrete_sp_value(state: State[SymbolicValue]) -> Optional[int]:
    """Return the concrete stack-pointer value if one is set, else ``None``.

    Finds the register by the arch's ``stack_pointer`` name, falling back to
    ``rsp`` / ``sp``, and concretizes it through the domain.  Used to derive the ``region_hint`` for the
    ``USE_HINT`` underconstrained-pointer policy.
    """
    arch = getattr(state.bv, "arch", None)
    sp_name = getattr(arch, "stack_pointer", None)
    if not (isinstance(sp_name, str) and sp_name):
        regs = getattr(arch, "regs", None)
        sp_name = None
        if regs is not None:
            for candidate in ("rsp", "sp"):
                try:
                    if candidate in regs:
                        sp_name = candidate
                        break
                except TypeError:
                    pass
    if sp_name is None or sp_name not in state.regs:
        return None
    return state.domain.try_concretize(state.regs[sp_name])


def _configure_underconstrained_policy(
    state: State[SymbolicValue],
    on_underconstrained: "OnUnderconstrained | str | None",
) -> None:
    """Wire the underconstrained-pointer policy onto ``state.mem``.

    * Resolves ``on_underconstrained`` (``OnUnderconstrained``, its string
      value, or ``None`` → the driver default ``warn``) and sets it on the
      backend's read AND write strategies so both symbolic LOADs and STOREs
      honour it.
    * Derives a ``region_hint`` from the concrete stack pointer (a window one
      simulated stack-size below sp up to the stack top) and sets it on the
      strategies so the ``USE_HINT`` policy biases a free pointer into the
      stack region rather than the fabricated 0x0.

    Backends without the strategy seam (e.g. a plain ``FlatByteMemory`` forced
    by a caller) are a no-op — the policy only applies to symbolic-address
    resolution, which those backends do not perform.

    Default rationale (why the default is not "prune"): the
    underconstrained DETECTION flags any expression whose top-level z3 decl is
    not a model-assigned variable — which includes structured ``base + offset``
    accesses off an *uninitialized* register (a very common, legitimate pattern
    during inter-procedural LLIL descent, e.g. reading a not-yet-seeded frame
    slot).  Pruning all of those by default silently collapses the descent path
    space (the ``branchy`` test fixture loses most of its paths).  We therefore
    default to ``warn`` (log and proceed) and
    make ``prune`` / ``use_hint`` opt-in via the ``on_underconstrained``
    argument.  A future refinement could narrow the detection to bare free-leaf
    pointers (``num_args() == 0``) and then safely flip the default to prune.
    """
    if on_underconstrained is None:
        policy = OnUnderconstrained.WARN
    elif isinstance(on_underconstrained, OnUnderconstrained):
        policy = on_underconstrained
    else:
        # Accept the string value (e.g. "warn") for ergonomic call sites.
        policy = OnUnderconstrained(str(on_underconstrained))

    strategies = [
        getattr(state.mem, attr, None)
        for attr in ("read_strategy", "write_strategy")
    ]
    strategies = [s for s in strategies if s is not None]
    if not strategies:
        # Backend has no strategy seam (e.g. FlatByteMemory) — policy N/A.
        return
    for strat in strategies:
        strat.on_underconstrained = policy

    # Region hint derived from the seeded stack pointer: the window from one
    # simulated stack-size below sp up to the stack ceiling.  Set on the
    # strategy (survives the driver's per-step set_constraints re-sync) so the
    # USE_HINT policy biases a free pointer into the stack region.  Only set
    # when a concrete sp is available.
    sp_val = _concrete_sp_value(state)
    if sp_val is None:
        return
    top = stack_top(state)
    # Window: one simulated stack-frame budget below sp, up to the ceiling.
    # 1 MiB matches a generous default stack size and is large enough that a
    # biased free pointer lands in addressable stack space.
    _STACK_WINDOW = 0x10_0000
    lo = max(0, sp_val - _STACK_WINDOW)
    hi = top if top > sp_val else sp_val + 1
    if hi <= lo:
        hi = lo + 1
    for strat in strategies:
        strat.region_hint = (lo, hi)


def _is_feasible_state(state: State[SymbolicValue]) -> bool:
    """Return True if the constraints in ``state.solver`` are satisfiable.

    Delegates to ``state.solver.satisfiable()``, which now reuses a
    persistent z3 Solver across calls (incremental — see SolverPlugin).
    An empty constraint set is trivially feasible and short-circuits before
    any z3 access so concrete-only states pay no solver cost.
    """
    if not state.solver.constraints:
        return True
    return state.solver.satisfiable()


def _path_condition_from_state(state: State[SymbolicValue]) -> PathCondition:
    """Build a ``PathCondition`` from ``state.solver.constraints``.

    This is the bridge: ``state.solver`` is the authoritative constraint
    accumulator, but ``CompletedPath.path_condition`` must be a
    ``PathCondition`` so existing test assertions (``p.path_condition.expr
    is not None``) keep passing.

    We reconstruct a ``PathCondition`` from the solver's constraint list:
    * Empty list → ``PathCondition(None)`` (trivially True).
    * One constraint → ``PathCondition(constraint)``.
    * Multiple constraints → ``PathCondition(z3.And(*constraints))``.

    AST-shape note: ``PathCondition.conjoin`` builds a left-nested
    ``And(And(a, b), c)`` tree; ``z3.And(*constraints)`` produces a flat
    ``And(a, b, c)`` node.  Satisfiability is identical — z3 normalises both
    before solving.  No caller inspects the internal structure of the And node.
    """
    constraints = state.solver.constraints
    if not constraints:
        return PathCondition(None)
    if len(constraints) == 1:
        return PathCondition(constraints[0])
    z3 = _z3()
    return PathCondition(z3.And(*constraints))


# ----------------------------------------------------------------------
# Top-level driver.
# ----------------------------------------------------------------------
def build_strict_simulation_manager(
    function: Any,
    state: State[SymbolicValue],
    *,
    budgets: RunBudgets,
    registry: ProcedureRegistry | None = None,
    start_index: int = 0,
) -> SimulationManager:
    """Build the bounded LLIL manager for an explicitly seeded function-level run.

    Terminal dispositions other than findings are counters, not retained states.
    Use ``progress_snapshot()`` for counts and ``strict_run.diagnostics`` for causes.
    """
    from ragnar_analysis_framework.core.il_adapter.strict_llil import StrictLLILAdapter
    from ragnar_analysis_framework.symbex.sim_manager import SimState, SimulationManager
    from ragnar_analysis_framework.symbex.strict_run import StrictRun

    run = StrictRun(budgets)
    adapter = StrictLLILAdapter(registry=registry, symbolic_branches=True,
                                resolve_address=run.resolve_address)
    llil = getattr(function, "low_level_il", function)
    if llil is None:
        raise ValueError("selected function has no LLIL")
    if start_index < 0 or start_index >= len(llil):
        raise ValueError("strict start index must select an LLIL instruction")
    state.curr_function = llil
    state.curr_index = start_index
    return SimulationManager(
        [SimState(state, llil, start_index, 0)], adapter, fork_budget=budgets.max_forks,
        max_loop_iters=budgets.max_loop_iters, max_depth=budgets.max_depth, _strict_run=run,
    )


def symbex_function(
    bv: "BinaryView",
    function: "Function",
    *,
    max_depth: int = 64,
    max_loop_iters: int = 32,
    fork_budget: int = 256,
    il_level: ILLevel = ILLevel.LLIL,
    registry: Optional[ProcedureRegistry] = None,
    seed_state: Optional[State[SymbolicValue]] = None,
    on_underconstrained: "OnUnderconstrained | str | None" = None,
    sound_mode: bool = False,
) -> SymbexReport:
    """Symbolic-execute `function` and return a report of all paths.

    The driver builds a `State[SymbolicValue]` (with every register
    starting as `domain.undef(size)` lazily), wraps the appropriate
    LLIL/MLIL adapter in a `_SymbexAdapter`, and walks a worklist of
    `PathState`s until it's empty. Each path either:

    * **Completes** — reaches a RET with empty call stack, contributing
      a `CompletedPath` to `report.completed_paths`.
    * **Forks** — hits an IF; the driver creates two successors with
      conjoined path conditions and z3-prunes any that are unsat.
    * **Is exhausted** — hits one of `max_depth`, `max_loop_iters`, or
      `fork_budget`; the path is dropped and
      `report.budget_exhausted_paths` increments.

    Arguments:
        bv: BN BinaryView (or a test fake exposing `arch.regs`).
        function: BN Function to explore, or any IL-shaped fake.
        max_depth: Max number of forks along any single path.
        max_loop_iters: Max revisits of any one IL index per path.
        fork_budget: Total forks across the whole run.
        il_level: LLIL, MLIL, or HLIL. HLIL forks on HLIL_IF and
            HLIL_DO_WHILE back-edges (both empirically validated).
            HLIL_WHILE / HLIL_FOR forking is not validated (the
            post-loop join index cannot be safely approximated without
            a BN fixture); HLIL_SWITCH multi-way fan-out is not implemented.
            A one-time warning is emitted for functions containing
            WHILE, FOR, or SWITCH ops.
        registry: Procedure-summary registry forwarded to the inner
            adapter. `None` uses the default (libc summaries).
        seed_state: Optional pre-built initial state. Useful for
            concolic mode where callers want to seed concrete
            registers before exploration. `None` builds a fresh
            `State[SymbolicValue]` with empty regs/memory.
        sound_mode: When True, the auto-upgraded PagedSymbolicMemory pins
            symbolic-address READS with AnyStrategy (addr == chosen) instead
            of the cheaper-but-unsound EvalStrategy default, so a later read
            of the same symbolic address resolves to the same cell.  Writes
            are pinned in both modes.  Ignored when seed_state already
            carries a non-default memory backend (the caller owns it).

    Returns:
        A `SymbexReport` with completed paths, prune / exhaustion
        counts, fork count, and total steps executed.

    Implementation note:
        This function is now a thin wrapper over ``SimulationManager``.
        The worklist loop, fork/prune/budget mechanics, and state routing
        all live in ``symbex.sim_manager.SimulationManager._step_one``.
        The public signature and return type (``SymbexReport``) are
        unchanged so all existing callers and tests continue to work.
    """
    from ragnar_analysis_framework.symbex.sim_manager import (
        SimState,
        SimulationManager,
    )

    if seed_state is None:
        state: State[SymbolicValue] = State(bv=bv, domain=SymbolicDomain())
    else:
        state = seed_state

    # Opt the run into the symbolic memory backend.  A fresh State
    # defaults to FlatByteMemory (the concrete backend), which cannot hold a
    # symbolic value — storing one raises NotImplementedError.  Upgrade to
    # PagedSymbolicMemory so a symbolic value through a concrete stack slot
    # round-trips.  We only upgrade when the backend is still the default
    # FlatByteMemory: a caller who deliberately wired a different backend
    # (e.g. a pre-populated PagedSymbolicMemory in seed_state) keeps theirs.
    if isinstance(state.mem, FlatByteMemory):
        upgraded = PagedSymbolicMemory(sound_mode=sound_mode)
        # Preserve any concrete bytes already seeded (e.g. data segments a
        # caller pre-loaded into the flat backend) so nothing is lost.
        for addr, byte in state.mem.items():
            upgraded[addr] = byte
        state.mem = upgraded
    elif sound_mode and isinstance(state.mem, PagedSymbolicMemory):
        # Caller supplied a PagedSymbolicMemory but asked for sound reads:
        # honor the request by switching the read strategy in place rather
        # than silently ignoring sound_mode.  (A caller who pre-set a custom
        # read_strategy is overridden here — sound_mode is explicit intent.)
        from ragnar_analysis_framework.symbex.memory.concretization import AnyStrategy

        state.mem.sound_mode = True
        state.mem.read_strategy = AnyStrategy()

    # Seed a concrete stack pointer so PUSH/POP land on concrete byte-map keys
    # and stack-relative loads/stores fold to concrete addresses.  A state built
    # via call_state / state_setup_entry already carries one, which is kept.
    prepare_entry(state, function)

    # Underconstrained-pointer policy.
    # A symbolic address with no path constraint anchoring it is fabricated by
    # z3 model_completion (typically 0x0).  ``on_underconstrained`` selects what
    # the driver does: ``warn`` (default — log and proceed), ``prune`` (refuse and count as unconstrained), or
    # ``use_hint`` (bias into the seeded-sp stack window).  The default is warn
    # rather than prune to avoid pruning legitimate structured ``base+offset``
    # accesses off uninitialised registers during descent (see
    # _configure_underconstrained_policy for the full rationale).
    _configure_underconstrained_policy(state, on_underconstrained)

    inner, il_function = build_adapter_and_il(function, il_level, registry)
    adapter = _SymbexAdapter(inner)

    # Warn once if the HLIL function contains ops the symbolic driver does
    # not yet fork on. HLIL_DO_WHILE is handled (empirically validated);
    # HLIL_WHILE / HLIL_FOR are NOT forked (exit-target cannot be safely
    # approximated as node+1 for header-style loops without a fixture to
    # validate against); HLIL_SWITCH multi-way fan-out is not implemented.
    if il_level is ILLevel.HLIL:
        _HLIL_UNFORKED_OPS = frozenset(
            {"HLIL_WHILE", "HLIL_FOR", "HLIL_SWITCH"}
        )
        for _inst in il_function:
            _op = getattr(getattr(_inst, "operation", None), "name", "")
            if _op in _HLIL_UNFORKED_OPS:
                if _op == "HLIL_SWITCH":
                    _log_warn(
                        "symbex_function: HLIL_SWITCH multi-way forking is not "
                        "yet implemented; switch-case paths may be under-reported. "
                        "Use ILLevel.LLIL or MLIL for switch-heavy functions."
                    )
                else:
                    _log_warn(
                        f"symbex_function: {_op} loop forking is not yet "
                        "validated — the post-loop exit index cannot be safely "
                        "approximated without a BN fixture; paths through this "
                        "loop may be under-reported. Use ILLevel.LLIL or MLIL."
                    )
                break  # warn once per call, on the first unforked op seen

    # Seed the initial SimState.  curr_function / curr_index are kept in
    # sync so the inner adapter sees the correct index when evaluating
    # sub-expressions.
    state.curr_function = il_function
    state.curr_index = 0
    initial = SimState(
        state=state,
        function=il_function,
        index=0,
        depth=0,
        loop_counter={},
    )

    # Build and run the SimulationManager.  The manager is the authoritative
    # driver; we project its stashes back into a SymbexReport when done.
    simgr = SimulationManager(
        initial_states=[initial],
        adapter=adapter,
        fork_budget=fork_budget,
        max_loop_iters=max_loop_iters,
        max_depth=max_depth,
    )
    # DFS order (LIFO) matches the original deque.pop() behaviour.
    # We install DFS explicitly so the active list is processed in the
    # correct order without techniques interfering with internal budget
    # guards.
    from ragnar_analysis_framework.symbex.sim_techniques import DFS as _DFS
    simgr.use_technique(_DFS())
    simgr.run()

    # Project stashes → SymbexReport (preserve exact shape).
    report = SymbexReport()

    # deadended → completed_paths.  Each SimState in deadended has its
    # constraints in state.solver.  Reconstruct a PathCondition from them
    # so CompletedPath.path_condition.expr is not None for non-trivial paths
    # (back-compat with tests that assert path_condition.expr is not None).
    for sim_state in simgr.stashes["deadended"]:
        report.completed_paths.append(
            CompletedPath(
                final_state=sim_state.state,
                path_condition=_path_condition_from_state(sim_state.state),
            )
        )

    # unsat stash size → pruned_paths counter.
    report.pruned_paths = len(simgr.stashes["unsat"])

    # Manager counters → report counters.
    report.budget_exhausted_paths = simgr.budget_exhausted_count
    report.fork_count = simgr.fork_count
    report.steps_executed = simgr.steps_executed

    # Underconstrained-pointer drops: the ``prune`` policy raised
    # UnderconstrainedPointerError while resolving a free symbolic address; the
    # adapter counted each one and re-raised, so the manager routed those
    # states to ``errored``.  Map the adapter's count to the public counter and
    # treat those errored states as expected (NOT fatal).

    report.unconstrained_paths = adapter.unconstrained_count
    report.incomplete_paths = len(simgr.stashes["unconstrained"])
    report.skipped_calls = simgr.skipped_calls
    report.suspect_lifts = simgr.suspect_lifts

    # Errored states: populate the public counter, then re-raise on a *real*
    # error (fail-fast).  With PagedSymbolicMemory the
    # NotImplementedError path never fires, so errored is normally empty.  Under
    # the prune policy, errored may contain underconstrained-pointer drops —
    # those are expected and accounted for via unconstrained_paths, so they are
    # excluded from errored_paths and never re-raised.  Any remaining errored
    # state is a genuine adapter bug / unsupported IL; restore fail-fast by
    # re-raising so callers see the error rather than a silently-incomplete
    # SymbexReport.
    errored = simgr.stashes["errored"]
    real_errored = len(errored) - adapter.unconstrained_count
    report.errored_paths = max(0, real_errored)
    if real_errored > 0:
        real_exc = _select_real_error(errored, simgr._last_exception)
        if real_exc is not None:
            raise real_exc

    return report


def _select_real_error(
    errored_states: "list[Any]", last_exception: Optional[Exception]
) -> Optional[Exception]:
    """Pick a GENUINE (non-underconstrained) error to re-raise, or ``None``.

    Scans the errored states' attached ``_step_error`` exceptions rather than
    trusting a single last-write-wins ``last_exception``: under the ``prune``
    policy an ``UnderconstrainedPointerError`` from a LATER path can overwrite
    the recorded exception and mask a real adapter bug that errored on an
    EARLIER path.  Falls back to ``last_exception`` only when it is itself a
    real (non-underconstrained) error.
    """
    from ragnar_analysis_framework.symbex.memory.concretization import (
        UnderconstrainedPointerError,
    )

    for st in errored_states:
        exc = getattr(st, "_step_error", None)
        if exc is not None and not isinstance(exc, UnderconstrainedPointerError):
            return exc
    if last_exception is not None and not isinstance(
        last_exception, UnderconstrainedPointerError
    ):
        return last_exception
    return None


__all__ = [
    "CompletedPath",
    "OnUnderconstrained",
    "PathCondition",
    "PathState",
    "SymbexReport",
    "_branch_predicate",
    "_clone_state",
    "_is_feasible_state",
    "_path_condition_from_state",
    "build_strict_simulation_manager",
    "symbex_function",
]
