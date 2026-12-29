"""Concretization strategies — resolve a symbolic *address* to concrete int(s).

This is the framework's analogue of angr's ``SimConcretizationStrategy``.
``PagedSymbolicMemory`` (``paged.py``) holds concrete-or-symbolic *bytes*; this
module decides **where** a genuinely-symbolic *address* lands when it can't be
folded to a constant by the ``try_concretize`` fast path.

The strategy layer is **solver-aware**: it resolves an address against the
owning path's accumulated constraints.  Those constraints are owned by
``state.solver`` and arrive here as a plain list of z3 ``BoolRef`` objects
injected by the symbex driver before each step.  A small ``ConstraintContext``
wrapper carries that list (plus a fresh ``z3.Solver`` built on demand).

Constraint injection
--------------------
The constraint set reaches the memory model by **injection**:
``PagedSymbolicMemory.set_constraints([...])`` is called by the symbex driver
with the current ``PathCondition``'s conjuncts before stepping a path.  The
fast path (``try_concretize`` → an ``int``) never touches the solver, so a
purely-concrete-address run pays zero solver cost and needs no injection.

Strategy semantics (defaults: ``any`` for stores, ``eval`` for reads)
----------------------------------------------------------------------------
``eval``  — one model-satisfying address.  Cheap; sound for *reads* (we read
            whatever that one address holds).  Unsound as a *store* default
            because it doesn't pin the address, so a later read of the same
            symbolic address could resolve elsewhere.
``any``   — one model-satisfying address **plus** an emitted constraint
            ``addr_expr == chosen`` that the driver folds into the path
            condition, pinning every future access of that address.  This is
            the sound *store* default.
``max`` / ``min`` — the extreme satisfiable address (array-bounds reasoning).
``all``   — up to ``limit`` distinct satisfiable addresses (small-table
            multiplexing); the caller forks/merges over them.

Resolution result
-----------------
Every strategy returns a ``Resolution``: the list of concrete addresses it
chose, plus an optional list of z3 ``BoolRef`` constraints to add to the path
condition (only ``any`` populates this today).  Keeping the emitted constraints
*on the result* — rather than mutating a solver in place — keeps the strategy
pure and lets the driver decide whether/how to fold them into the path.

BN-less importability
---------------------
No ``binaryninja`` import.  z3 is lazily imported through
``symbex.domain.symbolic._z3`` exactly as the rest of the symbolic stack does, so
this module imports cleanly in a venv without the ``symbex`` extra; only the
*resolve* methods (which need a solver) trigger the real import.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from ragnar_analysis_framework.symbex.domain.symbolic import _z3


# ----------------------------------------------------------------------
# Underconstrained-pointer policy.
# ----------------------------------------------------------------------
class UnderconstrainedPointerError(Exception):
    """Raised when an address expression has no constraint anchoring it.

    The ``prune`` policy raises this from ``_model_value`` when z3 fabricated
    the address via ``model_completion`` (the expression is a free symbolic
    variable with no path constraint binding it to a region).  The symbex
    driver (``analyses.symbex.symbex_function``) catches it and maps it to the
    ``unconstrained_paths`` counter on ``SymbexReport`` — a path artifact
    distinct from ``infeasible``/``pruned``.

    ``addr_expr`` and ``fabricated`` are carried for diagnostics: the z3
    expression that was underconstrained and the (arbitrary) value z3
    model_completion fabricated for it.  The symbex driver
    (``symbex.driver.symbex_function``) catches it and maps it to the
    ``unconstrained_paths`` counter on ``SymbexReport``.
    """

    def __init__(self, addr_expr: Any, fabricated: int) -> None:
        self.addr_expr = addr_expr
        self.fabricated = fabricated
        super().__init__(
            f"underconstrained pointer {addr_expr!r}: no path constraint "
            f"anchors it; z3 model_completion fabricated {fabricated:#x}"
        )


class OnUnderconstrained(enum.Enum):
    """Policy for a genuinely-underconstrained address expression.

    * ``WARN`` — log a warning and return the
      fabricated value as-is.  The default so direct strategy users (and
      existing tests) see no behaviour change.
    * ``PRUNE`` — raise :class:`UnderconstrainedPointerError` so the driver can
      drop the path and count it under ``unconstrained_paths``.  The symbex
      driver opts into this.
    * ``USE_HINT`` — bias the address into the ``ConstraintContext.region_hint``
      window (derived from the seeded stack pointer) instead of using the
      fabricated 0x0.  Falls back to ``WARN`` semantics when no hint is set.
    """

    WARN = "warn"
    PRUNE = "prune"
    USE_HINT = "use_hint"


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the lazy-import shim used across ``core/`` so this module stays
    importable without ``binaryninja``.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


# ----------------------------------------------------------------------
# Constraint context — the injected path constraints + on-demand solver.
# ----------------------------------------------------------------------
@dataclass
class ConstraintContext:
    """The path constraints a strategy resolves an address against.

    ``constraints`` is a list of z3 ``BoolRef`` conjuncts (the current
    ``PathCondition`` flattened).  Empty means "no constraints yet" —
    trivially feasible, and the strategy is free to pick any model.

    This is the seam between the solver and the strategies.  Keeping the
    indirection in one tiny dataclass means a change of source touches only
    ``new_solver`` / ``constraints``, not every strategy.

    ``region_hint`` carries an optional ``(lo, hi)`` address window for the
    ``USE_HINT`` underconstrained-pointer policy.  The symbex driver derives it
    from the seeded stack pointer so a genuinely-free pointer is biased into a
    plausible region instead of the fabricated ``0x0``.  ``None`` means no hint
    is available (``USE_HINT`` then degrades to ``WARN`` semantics).

    Note: the memory backend rebuilds its ``ConstraintContext`` on every
    ``set_constraints`` call (the driver re-syncs the path condition each
    step), so a hint set here would not survive between steps.  The
    *authoritative* hint therefore lives on the strategy
    (``ConcretizationStrategy.region_hint``), which the driver sets once; this
    field is a per-call convenience that ``_bias_to_hint`` falls back to when
    the strategy's own hint is unset.
    """

    constraints: List[Any] = field(default_factory=list)
    region_hint: Optional[Tuple[int, int]] = None

    def new_solver(self) -> Any:
        """Return a fresh z3 ``Solver`` seeded with the path constraints.

        A new solver per call mirrors ``analyses/symbex.py::_is_feasible``
        (which also builds a fresh solver per check).  Strategies that add
        extra assertions (e.g. ``addr_expr == candidate``) push/pop on this
        solver, leaving the injected constraint list untouched.
        """
        z3 = _z3()
        solver = z3.Solver()
        for c in self.constraints:
            solver.add(c)
        return solver


# ----------------------------------------------------------------------
# Resolution result — chosen addresses + constraints to fold back.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Resolution:
    """The outcome of resolving a symbolic address.

    ``addresses`` — the concrete int address(es) the strategy chose.  Empty
        means the address was unsatisfiable under the path constraints (the
        caller should treat the access as unreachable / degrade to undef).
    ``constraints`` — z3 ``BoolRef`` terms the strategy wants folded into the
        path condition.  Only ``any`` populates this (the ``addr == chosen``
        pin); ``eval``/``max``/``min``/``all`` leave it empty because they do
        not narrow the address for future accesses.
    """

    addresses: List[int] = field(default_factory=list)
    constraints: List[Any] = field(default_factory=list)


# ----------------------------------------------------------------------
# Strategy base + concrete strategies.
# ----------------------------------------------------------------------
class ConcretizationStrategy:
    """Base class — resolve a symbolic address expression to concrete int(s).

    Subclasses implement ``resolve(addr_expr, size, ctx)`` where:

    * ``addr_expr`` is the z3 ``BitVecRef`` for the address (already a raw z3
      expression, not a ``SymbolicValue`` wrapper — the memory model unwraps
      ``.expr`` before calling so strategies stay z3-only and easy to test).
    * ``size`` is the access width in bytes (unused by most strategies today,
      but carried so a future strategy can reason about the accessed range).
    * ``ctx`` is the ``ConstraintContext`` carrying the path constraints.

    The base ``resolve`` raises ``NotImplementedError``; this is the plugin
    seam.  A custom strategy subclasses this.
    """

    #: Stable identifier used in logs / registry lookups.
    name: str = "base"

    #: Policy for a genuinely-underconstrained address (see
    #: :class:`OnUnderconstrained`).  Default ``WARN`` only logs; this is the
    #: behaviour for direct strategy users; the symbex driver flips this to
    #: ``PRUNE`` on the memory model's strategies.
    on_underconstrained: OnUnderconstrained = OnUnderconstrained.WARN

    #: Optional ``(lo, hi)`` address window for the ``USE_HINT`` policy.  Lives
    #: on the strategy (not the per-step ``ConstraintContext``) so it survives
    #: the driver's per-step ``set_constraints`` re-sync.  ``None`` → no hint.
    region_hint: Optional[Tuple[int, int]] = None

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        raise NotImplementedError(
            "ConcretizationStrategy is abstract; use eval/any/max/min/all"
        )

    # -- shared helpers -------------------------------------------------
    def _model_value(
        self,
        solver: Any,
        addr_expr: Any,
        ctx: Optional[ConstraintContext] = None,
    ) -> Optional[int]:
        """Return one satisfying int for ``addr_expr``, or ``None`` if unsat.

        ``solver`` is assumed already seeded with the path constraints; we
        check sat and read the model.  A model that doesn't assign
        ``addr_expr`` (z3 leaves it a "don't care") is filled with 0 by
        ``model_completion=True`` so we always get a concrete int when sat.

        **Underconstrained-pointer detection:** when z3 uses
        ``model_completion`` to fabricate a value (the address expression is
        entirely unconstrained — a free symbolic variable with no path
        constraint anchoring it to a region), the chosen address (often 0x0)
        is *arbitrary* and probably not the intended target.  We detect this
        by checking whether the model actually assigned ``addr_expr``
        (its declaration appears in ``model.decls()``).

        **Policy.**  On detection we
        dispatch on ``self.on_underconstrained``:

        * ``WARN`` — log a warning and return the fabricated value as-is
          (the warning is kept as defence-in-depth in every
          policy branch).
        * ``PRUNE`` — raise :class:`UnderconstrainedPointerError` so the driver
          drops the path and counts it under ``unconstrained_paths``.
        * ``USE_HINT`` — bias the address into ``ctx.region_hint`` (the seeded
          stack-pointer window) when one is available; otherwise fall back to
          the fabricated value (``WARN`` semantics).
        """
        z3 = _z3()
        if solver.check() != z3.sat:
            return None
        model = solver.model()
        # Check whether the model actually assigned addr_expr or fabricated it.
        # model[decl] returns None for a "don't care" variable; we try to
        # find the expression's declaration in the model's declarations list.
        try:
            decls = model.decls()
            addr_name = getattr(addr_expr, "decl", lambda: None)()
            addr_assigned = addr_name is not None and addr_name in decls
        except Exception:
            # Defensive: compound expressions (e.g. Add(x, y)) don't have a
            # single decl; treat them as assigned (the solver DID constrain
            # the result via the constituent variables).
            addr_assigned = True

        val = model.eval(addr_expr, model_completion=True)
        result = val.as_long()

        if addr_assigned:
            return result

        # --- Underconstrained pointer: warn (always) then apply policy. ---
        _log_warn(
            f"ConcretizationStrategy._model_value: address expression "
            f"{addr_expr!r} is UNDERCONSTRAINED — no path constraint "
            f"anchors it to a specific region; z3 model_completion "
            f"fabricated the value {result:#x} (likely 0x0).  This "
            f"may produce unsound or surprising memory accesses.  "
            f"Policy={self.on_underconstrained.value}."
        )

        if self.on_underconstrained is OnUnderconstrained.PRUNE:
            raise UnderconstrainedPointerError(addr_expr, result)

        if self.on_underconstrained is OnUnderconstrained.USE_HINT:
            hinted = self._bias_to_hint(addr_expr, ctx)
            if hinted is not None:
                return hinted
            # No usable hint — degrade to WARN semantics (return fabricated).

        return result

    def _bias_to_hint(
        self, addr_expr: Any, ctx: Optional[ConstraintContext]
    ) -> Optional[int]:
        """Resolve ``addr_expr`` biased into the region hint, or ``None``.

        The hint is taken from ``self.region_hint`` (the authoritative,
        driver-set window that survives per-step ``set_constraints``), falling
        back to ``ctx.region_hint`` for direct callers that set it on the
        context.  Adds ``lo <= addr < hi`` (unsigned) to a fresh solver and
        re-solves so the fabricated address lands in the hinted window instead
        of 0x0.  Returns ``None`` when no hint is set or the window is
        unsatisfiable under the path constraints (caller degrades to the
        fabricated value).
        """
        hint = self.region_hint
        if hint is None and ctx is not None:
            hint = ctx.region_hint
        if hint is None:
            return None
        lo, hi = hint
        if ctx is None:
            return None
        z3 = _z3()
        solver = ctx.new_solver()
        bits = addr_expr.size()
        solver.add(z3.UGE(addr_expr, z3.BitVecVal(lo, bits)))
        solver.add(z3.ULT(addr_expr, z3.BitVecVal(hi, bits)))
        if solver.check() != z3.sat:
            return None
        model = solver.model()
        return model.eval(addr_expr, model_completion=True).as_long()


class EvalStrategy(ConcretizationStrategy):
    """``eval`` — one model-satisfying address.  Default for **reads**.

    Picks whatever address the solver's model assigns.  Adds no constraint,
    so it does not pin the symbolic address for later accesses — which is why
    it is the read default (cheap, sound for "read what's there") but the
    wrong store default (a later read could resolve elsewhere).
    """

    name = "eval"

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        solver = ctx.new_solver()
        chosen = self._model_value(solver, addr_expr, ctx)
        if chosen is None:
            return Resolution(addresses=[], constraints=[])
        return Resolution(addresses=[chosen], constraints=[])


class AnyStrategy(ConcretizationStrategy):
    """``any`` — one address + a pin constraint.  Default for **stores**.

    Picks one satisfying address (like ``eval``) but additionally emits
    ``addr_expr == chosen`` for the caller to fold into the path condition.
    That pin makes every subsequent access of the same symbolic address land
    on the same concrete cell — the soundness property a store needs.
    """

    name = "any"

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        z3 = _z3()
        solver = ctx.new_solver()
        chosen = self._model_value(solver, addr_expr, ctx)
        if chosen is None:
            return Resolution(addresses=[], constraints=[])
        pin = addr_expr == z3.BitVecVal(chosen, addr_expr.size())
        return Resolution(addresses=[chosen], constraints=[pin])


class MinStrategy(ConcretizationStrategy):
    """``min`` — the smallest (unsigned) satisfiable address.

    Useful for array lower-bound reasoning.  Implemented by an unsigned
    binary search over the address space, each probe an incremental solver
    check ``addr_expr <= mid``.  Adds no pin constraint (it reports a bound,
    it does not commit the access to it).
    """

    name = "min"

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        chosen = _search_extreme(addr_expr, ctx, want_min=True)
        if chosen is None:
            return Resolution(addresses=[], constraints=[])
        return Resolution(addresses=[chosen], constraints=[])


class MaxStrategy(ConcretizationStrategy):
    """``max`` — the largest (unsigned) satisfiable address.

    The upper-bound dual of ``min`` (array upper-bound reasoning).  Same
    unsigned binary search, opposite direction.  Adds no pin constraint.
    """

    name = "max"

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        chosen = _search_extreme(addr_expr, ctx, want_min=False)
        if chosen is None:
            return Resolution(addresses=[], constraints=[])
        return Resolution(addresses=[chosen], constraints=[])


class AllStrategy(ConcretizationStrategy):
    """``all`` — up to ``limit`` distinct satisfiable addresses (multiplexed).

    Enumerates satisfying addresses by repeatedly solving and excluding the
    last model (``addr_expr != prev``) until either the address is exhausted
    or ``limit`` is reached.  The caller (memory model / driver) forks or
    multiplexes the access over the returned addresses.

    Adds no pin constraint on the ``Resolution`` itself — when the caller
    multiplexes, *each* fork pins its own address; ``all`` just enumerates the
    candidate set.  ``limit`` bounds fan-out the way ``fork_budget`` bounds the
    symbex worklist.
    """

    name = "all"

    def __init__(self, limit: int = 256) -> None:
        # Default cap mirrors the symbex driver's ``fork_budget`` default so a
        # table-multiplex can't out-fan-out the path explosion guard.
        self.limit = limit

    def resolve(
        self, addr_expr: Any, size: int, ctx: ConstraintContext
    ) -> Resolution:
        z3 = _z3()
        solver = ctx.new_solver()
        found: List[int] = []
        while len(found) < self.limit:
            if solver.check() != z3.sat:
                break
            model = solver.model()
            val = model.eval(addr_expr, model_completion=True).as_long()
            found.append(val)
            # Exclude this address and look for another.
            solver.add(addr_expr != z3.BitVecVal(val, addr_expr.size()))
        return Resolution(addresses=found, constraints=[])


# ----------------------------------------------------------------------
# Shared min/max binary search.
# ----------------------------------------------------------------------
def _search_extreme(
    addr_expr: Any, ctx: ConstraintContext, *, want_min: bool
) -> Optional[int]:
    """Unsigned binary search for the min (or max) satisfiable address.

    Returns ``None`` if the address is unsatisfiable under the constraints.

    The search is an unsigned bisection over ``[0, 2**bits - 1]``.  Each probe
    asks the solver whether a model exists with ``addr_expr`` in the lower (for
    ``min``) or upper (for ``max``) half, using z3's unsigned comparators
    (``ULE`` / ``UGE``) so addresses are ordered as raw bit-patterns, not
    two's-complement signed values.  ``O(bits)`` solver checks — 64 for a
    64-bit address — which is acceptable for the bounds use case.
    """
    z3 = _z3()
    base = ctx.new_solver()
    # First, is the address satisfiable at all?
    if base.check() != z3.sat:
        return None
    bits = addr_expr.size()
    lo = 0
    hi = (1 << bits) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        base.push()
        if want_min:
            # Is there a model with addr <= mid?  If so the answer is in
            # [lo, mid]; else it's in [mid+1, hi].
            base.add(z3.ULE(addr_expr, z3.BitVecVal(mid, bits)))
            sat = base.check() == z3.sat
            base.pop()
            if sat:
                hi = mid
            else:
                lo = mid + 1
        else:
            # Is there a model with addr >= mid+1?  If so the answer is in
            # [mid+1, hi]; else it's in [lo, mid].
            base.add(z3.UGE(addr_expr, z3.BitVecVal(mid + 1, bits)))
            sat = base.check() == z3.sat
            base.pop()
            if sat:
                lo = mid + 1
            else:
                hi = mid
    return lo


# ----------------------------------------------------------------------
# Registry — name → strategy instance, for driver/factory lookup.
# ----------------------------------------------------------------------
def make_strategy(
    name: str,
    *,
    on_underconstrained: Optional[OnUnderconstrained] = None,
    region_hint: Optional[Tuple[int, int]] = None,
    **kwargs: Any,
) -> ConcretizationStrategy:
    """Construct a strategy by its angr-style name.

    Recognised names: ``eval``, ``any``, ``min``, ``max``, ``all``.
    ``all`` accepts ``limit=`` (max addresses to enumerate).  Raises
    ``ValueError`` on an unknown name so a typo fails loudly rather than
    silently degrading the memory model's soundness.

    ``on_underconstrained`` (optional) sets the underconstrained-pointer policy
    on the constructed strategy; when omitted the class default (``WARN``) is
    kept.  ``region_hint`` (optional) sets the ``USE_HINT`` window.
    """
    table = {
        "eval": EvalStrategy,
        "any": AnyStrategy,
        "min": MinStrategy,
        "max": MaxStrategy,
        "all": AllStrategy,
    }
    try:
        cls = table[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown concretization strategy {name!r}; "
            f"choose from {sorted(table)}"
        ) from exc
    if cls is AllStrategy:
        strat: ConcretizationStrategy = cls(**kwargs)
    else:
        strat = cls()
    if on_underconstrained is not None:
        strat.on_underconstrained = on_underconstrained
    if region_hint is not None:
        strat.region_hint = region_hint
    return strat


__all__ = [
    "ConstraintContext",
    "Resolution",
    "ConcretizationStrategy",
    "EvalStrategy",
    "AnyStrategy",
    "MinStrategy",
    "MaxStrategy",
    "AllStrategy",
    "OnUnderconstrained",
    "UnderconstrainedPointerError",
    "make_strategy",
]
