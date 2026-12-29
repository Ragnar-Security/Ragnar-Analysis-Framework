"""SolverPlugin — angr-style ``state.solver`` façade over z3.

The solver façade wraps z3 with an angr-style ergonomic surface:

  state.solver.BVS("x", 32)          # new symbolic bitvector
  state.solver.BVV(42, 32)           # concrete bitvector (z3 BitVecVal)
  state.solver.add(expr != 0)        # accumulate a constraint
  state.solver.satisfiable()         # True/False via z3
  state.solver.check(control=control)  # bounded check with explicit solver status
  state.solver.eval(expr, cast_to=int|bytes)   # solve for one value
  state.solver.eval_upto(expr, n)    # solve for up to n distinct values
  state.solver.eval_one(expr)        # solve for exactly one value (or raises)
  state.solver.constraints           # the accumulated list of z3 BoolRefs

Integration with the symbex driver
----------------------------------
``state.solver`` IS the path condition.  Branch
predicates are added to the cloned child state's solver at fork time via
``state.solver.add(predicate)``; the constraint list is forwarded to the
memory backend via ``_sync_solver_to_memory(state)`` in ``sim_manager.py``
before each step.

The driver does not overwrite the constraint list each step.
``set_constraints``
is retained here as a public plugin method for callers that need to seed
constraints wholesale; the driver no longer calls it.

``_is_feasible_state(state)`` in ``analyses/symbex.py`` reads from
``state.solver.constraints`` to check path feasibility.

Each plugin reuses a persistent solver. ``check`` can scope a timeout to
one query and account for it in a budget shared across states.

Cloning
-------
On a symbex fork ``plugin.clone(new_state)`` is called.  The clone
receives a *copy* of the constraint list at the moment of forking (COW
semantics — each branch builds its own list going forward).  The parent
and the child share no mutable references.

BN-less / lazy z3
-----------------
``z3-solver`` is optional.  Top-level import of this module succeeds
without z3.  Methods that need z3 call ``_z3()`` lazily (the same
pattern used throughout ``core/domain/symbolic.py`` et al.).  A
concrete-only state that never calls ``.solver`` never pays z3 costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional

from ragnar_analysis_framework.core.sim.plugins import StatePlugin


def _z3() -> Any:
    """Lazy z3 import — local copy so solver.py has no dep on symbex domain.

    This mirrors the identical helper in ``symbex.domain.symbolic``.
    Keeping a copy here means ``core/sim/solver.py`` (which STAYS in core)
    does not import from ``symbex/`` and the cut-line between core and the
    symbex sub-package stays clean.
    """
    try:
        import z3  # type: ignore[import-not-found]

        return z3
    except ImportError as exc:
        raise ImportError(
            "SolverPlugin requires z3-solver. Install with: "
            "`uv sync --extra symbex`"
        ) from exc


class SolverStatus(str, Enum):
    SAT = "sat"
    UNSAT = "unsat"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SolverResult:
    status: SolverStatus
    reason_unknown: str | None = None
    model: Any | None = None


class SolverQueryBudgetExceeded(RuntimeError):
    """A requested solver check would exceed its query budget."""


class SolverQueryControl:
    """Count controlled backend checks across one or more solver plugins.

    ``max_queries=0`` allows no checks. ``timeout_ms=0`` disables the
    per-query timeout.
    """

    def __init__(self, max_queries: int, timeout_ms: int) -> None:
        self.max_queries = max_queries
        self.timeout_ms = timeout_ms
        self._queries = 0

    @property
    def queries(self) -> int:
        return self._queries


class SolverPlugin(StatePlugin):
    """Ergonomic z3 solver façade attached as ``state.solver``.

    Attributes
    ----------
    _constraints : list[Any]
        Accumulated z3 ``BoolRef`` conjuncts — the path condition for
        this state.  Starts empty (trivially True).  Added to by
        ``add(constraint)``.

    Notes on ``eval`` semantics
    ---------------------------
    ``eval(expr, n=1, cast_to=int)`` returns a list of up to ``n``
    distinct concrete solutions.  ``cast_to=bytes`` converts each int
    result to a big-endian ``bytes`` object whose length is
    ``ceil(expr.size() / 8)`` — so non-byte-aligned widths (e.g. 12-bit)
    are zero-padded to the next whole byte in the high bits.  A 1-bit
    expression maps to a 1-byte result.  ``eval_one`` enforces uniqueness:
    it raises ``ValueError`` if the expression is unsatisfiable OR if it
    has more than one satisfying value under the accumulated constraints.

    Incremental solver
    ------------------
    A persistent ``z3.Solver`` is built lazily and reused across
    ``satisfiable``/``eval`` calls on the same path (incremental — learned
    lemmas survive between calls).  ``satisfiable(extra=[...])`` and
    the enumeration loop in ``eval`` use ``push()/pop()`` to scope temporary
    assertions so the permanent constraint set is never mutated.  ``clone()``
    never copies the live z3 Solver — the child starts with ``_solver=None``
    and lazily rebuilds its own from the copied constraint list, keeping
    sibling forks independent.
    """

    def __init__(self) -> None:
        self._constraints: List[Any] = []
        self._revision = 0
        # Persistent z3.Solver, built lazily on first need.  None means
        # "not yet built" — _get_solver constructs it from _constraints.
        # The solver mirrors _constraints; add() keeps it in sync once
        # built.  set_constraints() drops it so the next _get_solver()
        # rebuilds from the new list.  clone() never copies this object —
        # a cloned plugin starts with _solver=None and lazily rebuilds its
        # own, keeping forks independent (a z3 Solver is mutable; push/pop
        # on a shared instance would corrupt sibling forks).
        self._solver: Optional[Any] = None

    # ------------------------------------------------------------------
    # StatePlugin protocol
    # ------------------------------------------------------------------
    def set_state(self, state: Any) -> None:
        """Store a back-reference to the owning ``State``."""
        self._state = state

    def _get_solver(self) -> Any:
        """Return the persistent z3.Solver, building it from _constraints if needed.

        The solver mirrors _constraints.  Once built, add() keeps it in sync, so
        a rebuild only happens on first use or after set_constraints() drops it.
        Rebuild-from-list is deterministic (the list is ordered) and keeps clones
        independent: a forked plugin starts with _solver=None and builds its own.
        """
        if self._solver is None:
            z3 = _z3()
            self._solver = z3.Solver()
            for c in self._constraints:
                self._solver.add(c)
        return self._solver

    def clone(self, new_state: Any) -> "SolverPlugin":
        """Return an independent copy (COW constraint list; solver NOT shared).

        The child copies the constraint list and starts with no live solver —
        it lazily rebuilds its own from the list on first use.  We never copy
        the parent's z3.Solver object: a z3 Solver is mutable and push/pop on a
        shared instance would corrupt sibling forks.  Rebuild-on-first-use is
        cheap relative to the solving the fork will do.
        """
        child = SolverPlugin()
        child._constraints = list(self._constraints)  # shallow copy; BoolRefs are immutable
        child._revision = self._revision
        child._solver = None  # independent, lazily rebuilt
        child.set_state(new_state)
        return child

    # ------------------------------------------------------------------
    # Constraint accumulation
    # ------------------------------------------------------------------
    @property
    def constraints(self) -> List[Any]:
        """The accumulated path constraints (z3 ``BoolRef`` list).

        **Do not mutate the returned list.**  The persistent ``_solver``
        object is built to mirror ``_constraints`` incrementally: ``add()``
        appends to both simultaneously, and ``set_constraints()`` replaces
        the list and drops the cached solver so it rebuilds cleanly.
        Mutating the returned list directly (e.g. ``solver.constraints.append(c)``
        or ``solver.constraints.clear()``) drifts the list away from the
        cached ``z3.Solver`` and produces wrong satisfiability results.
        Always use ``add()`` or ``set_constraints()`` to modify constraints.
        """
        return self._constraints

    @property
    def revision(self) -> int:
        """Revision of the permanent constraints, local to this plugin."""
        return self._revision

    def add(self, constraint: Any) -> None:
        """Append a z3 ``BoolRef`` to the accumulated constraint set.

        Calling this with the same constraint multiple times is harmless
        (z3 tolerates duplicate constraints in a Solver).  Also updates the
        live persistent solver (if already built) so it stays in sync.
        """
        self._constraints.append(constraint)
        self._revision += 1
        if self._solver is not None:
            self._solver.add(constraint)

    def set_constraints(self, constraints: List[Any]) -> None:
        """Replace the accumulated constraint list wholesale and drop the live solver.

        Retained as a public API for callers that need to seed constraints
        in bulk (e.g. tests, memory backend forwarding).  The driver
        does not call this method — it uses ``add()`` per-constraint
        so mid-step additions are never silently discarded.

        Dropping the solver (rather than reset()) keeps the rebuild path simple
        and deterministic — the next _get_solver() rebuilds from the new list.

        Use with care: calling this discards any constraints previously
        added via ``add()``.  Prefer ``add()`` for incremental constraint
        accumulation.
        """
        self._constraints = list(constraints)
        self._solver = None
        self._revision += 1

    # ------------------------------------------------------------------
    # Satisfiability
    # ------------------------------------------------------------------
    def check(self, *, control: SolverQueryControl, with_model: bool = False) -> SolverResult:
        """Check the permanent constraints once, with an optional SAT model."""
        if control.queries >= control.max_queries:
            raise SolverQueryBudgetExceeded(
                f"Solver query budget exhausted ({control.max_queries} checks)"
            )

        z3 = _z3()
        solver = self._get_solver()
        try:
            solver.set(timeout=control.timeout_ms)
            control._queries += 1
            status = solver.check()
            if status == z3.sat:
                return SolverResult(SolverStatus.SAT, model=solver.model() if with_model else None)
            if status == z3.unsat:
                return SolverResult(SolverStatus.UNSAT)
            return SolverResult(SolverStatus.UNKNOWN, reason_unknown=solver.reason_unknown())
        finally:
            solver.set(timeout=0)

    def satisfiable(self, extra: Optional[List[Any]] = None) -> bool:
        """Return ``True`` if the accumulated constraints are satisfiable.

        ``extra`` allows temporary assumptions that are NOT added to the
        permanent constraint list — angr's ``satisfiable(extra=[...])``
        pattern, for example
        ``s.solver.satisfiable(extra=[s.ret_value == 1])``.

        Reuses the persistent z3 Solver (incremental — learned lemmas are
        retained across calls).  Extra assumptions are scoped via
        push()/pop() so the permanent constraint set is unchanged.
        """
        z3 = _z3()
        solver = self._get_solver()
        if not extra:
            return solver.check() == z3.sat
        # Temporary assumptions: push/assert/check/pop so the permanent
        # constraint set is unchanged across calls (angr satisfiable(extra=)).
        solver.push()
        try:
            for c in extra:
                solver.add(c)
            return solver.check() == z3.sat
        finally:
            solver.pop()

    # ------------------------------------------------------------------
    # Bitvector constructors
    # ------------------------------------------------------------------
    def BVS(self, name: str, bits: int) -> Any:
        """Return a fresh z3 ``BitVec`` (symbolic variable).

        ``bits`` is the width in **bits** (angr convention), for example
        ``state.solver.BVS("password", 16)`` for a 2-byte
        symbolic value.
        """
        z3 = _z3()
        return z3.BitVec(name, bits)

    def BVV(self, value: int, bits: int) -> Any:
        """Return a z3 ``BitVecVal`` (concrete bitvector literal).

        ``bits`` is the width in bits.
        """
        z3 = _z3()
        return z3.BitVecVal(value, bits)

    # ------------------------------------------------------------------
    # Model extraction
    # ------------------------------------------------------------------
    def eval(
        self,
        expr: Any,
        n: int = 1,
        *,
        cast_to: type = int,
    ) -> list[Any]:
        """Return up to ``n`` concrete solutions for ``expr``.

        Builds a fresh solver seeded with the accumulated constraints,
        then enumerates distinct models via ``expr != prev`` exclusions.

        Parameters
        ----------
        expr : z3 BitVecRef
            The expression to evaluate.
        n : int
            Maximum number of solutions.  Defaults to 1.
        cast_to : type
            ``int`` (default) — return Python ints.
            ``bytes`` — return ``bytes`` objects, big-endian, width
            ``ceil(expr.size() / 8)`` bytes.  Non-byte-aligned widths
            (e.g. a 12-bit value) are zero-padded in the high bits.

        Returns
        -------
        list
            At most ``n`` solutions; fewer if the constraint set allows
            fewer distinct values.  Empty list means unsatisfiable.
        """
        z3 = _z3()
        solver = self._get_solver()
        results: list[Any] = []
        solver.push()
        try:
            while len(results) < n:
                if solver.check() != z3.sat:
                    break
                model = solver.model()
                val_expr = model.eval(expr, model_completion=True)
                val_int = val_expr.as_long()
                results.append(val_int)
                # Exclude this value for the next iteration.
                solver.add(expr != z3.BitVecVal(val_int, expr.size()))
        finally:
            solver.pop()
        if cast_to is bytes:
            # ceil(bits / 8) so non-byte-aligned widths (e.g. 12-bit) don't
            # OverflowError and 1-bit values produce a 1-byte result.
            byte_width = max(1, (expr.size() + 7) // 8)
            return [v.to_bytes(byte_width, "big") for v in results]
        return results

    def eval_bytes(self, values: Any) -> bytes:
        """Return one-byte symbolic ``values`` as bytes, all from one model.

        Evaluating bytes one at a time can mix values from different solutions.
        Raises ``ValueError`` when the constraints are unsatisfiable.
        """
        exprs = [getattr(value, "expr", value) for value in values]
        if not exprs:
            return b""
        joined = exprs[0] if len(exprs) == 1 else _z3().Concat(*exprs)
        solutions = self.eval(joined, cast_to=bytes)
        if not solutions:
            raise ValueError("eval_bytes: the constraints are unsatisfiable")
        return solutions[0]

    def eval_upto(self, expr: Any, n: int, *, cast_to: type = int) -> list[Any]:
        """Alias for ``eval(expr, n=n, cast_to=cast_to)``.

        Provided for angr naming parity (``state.solver.eval_upto``).
        """
        return self.eval(expr, n=n, cast_to=cast_to)

    def eval_one(self, expr: Any, *, cast_to: type = int) -> Any:
        """Return the unique concrete solution for ``expr``, or raise.

        Unlike ``eval(expr, n=1)`` — which returns the *first* model value
        regardless of how many solutions exist — ``eval_one`` enforces
        that the expression has **exactly one** satisfying value under the
        accumulated constraints.  It requests two solutions: if zero are
        found the constraint set is unsatisfiable; if two are found the
        expression is under-constrained (multiple valid values).  Either
        case raises ``ValueError`` so callers are never silently handed an
        arbitrary choice.

        Raises
        ------
        ValueError
            When the constraint set is unsatisfiable (no solution), or
            when the expression has more than one satisfying value.
        """
        results = self.eval(expr, n=2, cast_to=cast_to)
        if not results:
            raise ValueError(
                "state.solver.eval_one: constraint set is unsatisfiable "
                f"(no solution for {expr!r})"
            )
        if len(results) > 1:
            raise ValueError(
                "state.solver.eval_one: expression is under-constrained "
                f"— at least {len(results)} solutions exist for {expr!r}; "
                "use eval(expr, n=N) to enumerate them"
            )
        return results[0]

    def model_values(self, exprs: "List[Any]") -> "Optional[dict[Any, int]]":
        """Solve once and return a concrete int for EVERY expr from ONE model.

        Unlike calling ``eval(e, n=1)`` per expression — which does a
        separate solve per call — ``model_values`` issues a single
        ``solver.check()`` and reads all expressions from that one model.
        This guarantees the returned values are **jointly consistent**: they
        all satisfy the constraint set simultaneously.

        This is the correct primitive for coupled multi-variable extraction
        (e.g. concolic negation-solve where seeds are constrained together).
        Per-seed ``eval()`` calls may return values from different models and
        are NOT jointly consistent in general.

        Parameters
        ----------
        exprs : list of z3 BitVecRef
            Expressions to evaluate.  All must be evaluable from a single
            model (typically free variables in the constraint set).

        Returns
        -------
        dict mapping each expr → int, or ``None`` when unsatisfiable.
        """
        z3 = _z3()
        solver = self._get_solver()
        if solver.check() != z3.sat:
            return None
        model = solver.model()
        return {
            expr: model.eval(expr, model_completion=True).as_long()
            for expr in exprs
        }

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"SolverPlugin(constraints={len(self._constraints)}, "
            f"satisfiable=<lazy>)"
        )


__all__ = [
    "SolverPlugin",
    "SolverQueryBudgetExceeded",
    "SolverQueryControl",
    "SolverResult",
    "SolverStatus",
]
