"""Concolic execution driver — iterative deepening on a concrete trace.

Concolic execution mixes concrete and symbolic semantics: every value
flows concretely (the engine takes the concrete-decided branch at each
`IF`, so we always have a single feasible path through the program at
any moment), but tainted inputs *also* carry a z3 BitVec "shadow" via
`ConcolicDomain`. The shadow tracks the symbolic constraint each
branch imposes on the inputs, accumulating into a per-path
`PathCondition`. After one path completes, we pick a branch from the
trace, negate its constraint, and ask z3 for new concrete inputs that
would have made that branch go the *other* way — then restart with
those inputs. Repeat until either `max_iterations` is hit or every
branch has been flipped.

This is the canonical DART / SAGE skeleton, intentionally simpler than
either:

* No generational search / depth-first prioritisation. We negate one
  branch per iteration in order from deepest to shallowest. Newer
  paths overwrite the seed values monotonically; older paths only
  re-run if their inputs are still candidates.
* No procedure summaries beyond what the underlying engine already
  has. The summary infrastructure (`core.procedures`) strips the
  symbolic shadow off the result — that's consistent with the
  taint-stripping treatment of summary returns.
* No symbolic memory. Stores serialize the concrete component; loads
  come back with `symbolic=None`. Same caveat that
  `SymbolicDomain.value_to_bytes` documents.

How it differs from the symbex driver
-------------------------------------

Symbex forks at every undecidable `IF`: each branch becomes a
new `PathState` in the worklist, and z3 prunes unsat successors. The
worklist can fan out to many paths from one symbex call.

Concolic execution follows the *concrete* branch at every `IF` — there's
no forking inside one iteration. The IF still produces a useful
artifact: the symbolic shadow of the branch condition gets conjoined
to the path condition (if either operand was symbolic). After the
single path completes, the driver picks one accumulated branch,
*negates* it, asks z3 for a model satisfying the prefix + negation,
and restarts the run with the model's concrete values plugged into
each `ConcolicSeed.register`. This is iterative deepening, one new
path per iteration.

The two drivers share infrastructure: both reuse the IL-adapter
dispatch (`build_adapter_and_il`), both clone `State` at fork points,
both treat `value_to_bytes`-on-symbolic as a no-op store. Where symbex
keeps a single `SymbexReport.completed_paths` accumulated across all
forks, concolic keeps one `ConcolicPath` per iteration and stops when a
negation is unsat.

Why concolic stays standalone (not folded onto SimulationManager)
-----------------------------------------------------------------
``SimulationManager`` is a multi-path forking worklist with named stashes
and ``ExplorationTechnique`` hooks.  The concolic driver is a different
shape: ONE concrete path per iteration (no forking, no stashes) plus
iterative deepening that negates a single trace branch and RESTARTS from a
fresh seeded state.  Expressing that on simgr would either run a one-state
manager whose stash/technique machinery is dead weight, or re-encode the
restart-from-seed loop as a technique that owns the whole run (a technique
in name only).  Both add code without removing any.  We therefore keep the
driver standalone and share only what is genuinely common: model
extraction now goes through ``SolverPlugin`` (see ``_solve_for_negation``)
so there is exactly one "constraints -> model" implementation in the
codebase.  If a future need arises to fork WITHIN a concolic iteration,
revisit folding onto simgr at that point.

All logging goes through `binaryninja.log_*`
when BN is available, falling back to stderr in CI / unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from ragnar_analysis_framework.symbex.domain.concolic import (
    ConcolicDomain,
    ConcolicValue,
)
from ragnar_analysis_framework.symbex.domain.symbolic import _z3
from ragnar_analysis_framework.core.arch import prepare_entry
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.procedures import ProcedureRegistry
from ragnar_analysis_framework.core.state import State

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]


# ----------------------------------------------------------------------
# Logging shims — match the lazy pattern used elsewhere.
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
# Public API types.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ConcolicSeed:
    """Initial concrete + symbolic binding for a register.

    Each seed says: at function entry, register `register` holds a
    value whose concrete component is `concrete_value` and whose
    symbolic shadow is a free z3 BitVec named `symbolic_name`. The
    driver will iteratively negate branches that depend on
    `symbolic_name` and ask z3 for fresh `concrete_value` candidates.

    `size` defaults to 8 bytes (matching most 64-bit-arg registers
    BN's typical x86-64 / aarch64 calling conventions populate); pass
    a smaller size for narrower-width inputs.
    """

    register: str
    symbolic_name: str
    concrete_value: int
    size: int = 8


@dataclass
class ConcolicPath:
    """One discovered path through the function.

    Attributes:
        seeds: Mapping from `ConcolicSeed.register` to the concrete int
            that was used as that register's seed value on this run.
            For the initial iteration this matches the caller's
            `ConcolicSeed.concrete_value`s exactly; subsequent
            iterations record z3's model-suggested replacements.
        path_condition: z3 boolean expression accumulated across every
            `IF` whose condition had a symbolic shadow on this run.
            `None` means "no symbolic IFs were encountered" — the path
            is fully concrete and there is no input vector to negate.
        completed: True if the run terminated via a clean RET (empty
            call stack); False if it was guarded out by `max_loop_iters`
            or hit some other halting condition. False completions
            still contribute to the report so callers can see budget
            exhaustion. A path that ends in a jump or return to an address
            without known code is not completed either.
        skipped_calls: Calls and jumps on this path whose target did not run
            and has no summary, with a count for each.
        final_state: The `State[ConcolicValue]` at termination. Useful
            for spot-checking register / memory contents after the run.
    """

    seeds: dict[str, int]
    path_condition: Any  # z3 BoolRef or None
    completed: bool
    final_state: State[ConcolicValue]
    skipped_calls: dict[str, int] = field(default_factory=dict)


@dataclass
class ConcolicReport:
    """Outcome of `concolic_function`.

    Attributes:
        paths: List of paths discovered, in iteration order.
        iterations_run: How many full driver iterations executed. May
            be less than `max_iterations` if every accumulated branch
            negation was unsat (no more reachable paths) or if there
            were no symbolic branches on the most recent path.
        forks_pruned_unsat: Count of negation attempts that returned
            `unsat`. When the driver picks a branch from the trace and
            asks z3 for inputs that flip it, z3 may say "no such
            inputs" — the branch is forced by the prefix constraints.
            Each such rejection bumps this counter.
        unimplemented: Opcodes that were skipped, with a count for each.
        unmodeled_intrinsics: Intrinsics without a model, with a count.
        suspect_lifts: Instructions that ran and that BN is known to lift
            wrongly, with a count for each.
    """

    paths: list[ConcolicPath] = field(default_factory=list)
    iterations_run: int = 0
    forks_pruned_unsat: int = 0
    unimplemented: dict[str, int] = field(default_factory=dict)
    unmodeled_intrinsics: dict[str, int] = field(default_factory=dict)
    suspect_lifts: dict[str, int] = field(default_factory=dict)


# ----------------------------------------------------------------------
# Internal types for the per-run trace.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _TraceEntry:
    """One branch taken during a single concolic run.

    `predicate` is the z3 BoolRef predicate that was satisfied to take
    this branch (i.e. `cond.symbolic != 0` for a true edge, `==0` for
    a false edge). We store the *taken* predicate; negation is done
    by `z3.Not(predicate)` when the driver decides to flip this branch.

    `prefix_predicates` is the list of all PRIOR branch predicates
    along this trace. Combined with `z3.Not(predicate)`, that's the
    new query for z3 when we negate at this depth.
    """

    predicate: Any  # z3 BoolRef
    prefix_predicates: tuple[Any, ...]  # all branches taken BEFORE this one


# ----------------------------------------------------------------------
# Adapter wrapper — intercepts IF, follows the concrete branch, and
# records the symbolic shadow for the path condition.
# ----------------------------------------------------------------------
class _ConcolicAdapter:
    """Wraps an inner LLIL/MLIL adapter.

    On a non-IF instruction: forwards to the inner adapter unchanged.

    On an `IF`: evaluates the condition via the inner adapter's
    `_eval`, reads the concrete component to decide which branch to
    take (this is the concolic essence — concrete drives flow), and
    publishes the (predicate, target_index) on `pending_branch` for the
    driver to record into the trace. The wrapper itself returns a
    `StepResult(next_index=target)` so the engine can advance directly
    (no fork — concolic takes one branch).

    The recorded predicate is in z3 BoolRef space (`cond.symbolic != 0`
    or `cond.symbolic == 0`). The driver builds the path condition by
    AND'ing these together in `_TraceEntry.prefix_predicates`.

    When the IF condition has no symbolic shadow (`cond.symbolic is
    None`), the wrapper still advances on the concrete branch but
    skips publishing a trace entry — there's no useful symbolic
    constraint to record because the condition is fully concrete and
    cannot be flipped by changing inputs.

    Recognised IF opcodes are the same set the symbex wrapper uses
    (`LLIL_IF`, `MLIL_IF`); listed explicitly so a future MLIL_LIFT_IF
    or similar doesn't silently slip through.
    """

    _IF_OPS = frozenset({"LLIL_IF", "MLIL_IF", "HLIL_IF"})

    # HLIL structured-loop opcodes that are intercepted to follow the
    # concrete back-edge decision and record the symbolic trace entry.
    # Only HLIL_DO_WHILE is included — empirically validated on
    # branchy/_main. HLIL_WHILE / HLIL_FOR are excluded: their post-loop
    # exit index cannot be safely approximated as node+1 for header-style
    # loops; using a guessed target would silently misroute paths. They
    # fall through to the inner adapter's degrade stub after the warn-once
    # scan fires. HLIL_SWITCH is excluded (no multi-way fan-out).
    _HLIL_LOOP_OPS = frozenset({"HLIL_DO_WHILE"})

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        # Per-step output: (predicate_z3_bool, was_symbolic) or None.
        # The driver reads this after each step to extend the trace.
        # We carry `was_symbolic` so the driver doesn't try to negate
        # a purely-concrete branch (no symbolic shadow → nothing to
        # ask z3 about).
        self.pending_branch: Optional[tuple[Any, bool]] = None

    def step(
        self,
        state: State[ConcolicValue],
        function: Any,
        index: int,
    ) -> StepResult:
        self.pending_branch = None
        try:
            instruction = function[index]
        except (IndexError, KeyError, TypeError):
            # Same defensive behaviour as the symbex wrapper: signal
            # return on a bad index so the driver can pop or complete.
            return StepResult(is_return=True)
        op = getattr(getattr(instruction, "operation", None), "name", None)
        if isinstance(op, str) and op in self._IF_OPS:
            # The inner adapter does not see this instruction.
            self._inner.check_lift(state, function, index, instruction)
            cond = self._inner._eval(state, instruction.condition)
            # For HLIL_IF, .true and .false are HLIL_BLOCK operands (not
            # plain ints). Resolve them to flat instruction indices.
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
                # instruction, so the true edge would wrongly run the else
                # body. _join_point is the merge index past both arms.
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
                # value, follow the True edge (matches the inner
                # adapter's existing behaviour) and warn. This is
                # *very* rare — ConcolicDomain doesn't return None
                # from any op.
                _log_warn(
                    f"_ConcolicAdapter: IF at index {index} condition "
                    f"evaluated to None; falling through to True edge"
                )
                return StepResult(next_index=true_idx)
            take_true = bool(cond.concrete)
            target_idx = true_idx if take_true else false_idx
            if cond.symbolic is not None:
                # Build the z3 BoolRef predicate that was satisfied
                # to take this branch. The driver records this so a
                # future iteration can negate it via z3.Not.
                z3 = _z3()
                zero = z3.BitVecVal(0, cond.symbolic.size())
                predicate = (
                    cond.symbolic != zero if take_true else cond.symbolic == zero
                )
                self.pending_branch = (predicate, True)
            else:
                # Purely-concrete IF: no shadow to record. The branch
                # still happens (concrete drives flow), but the
                # iterative-deepening loop has nothing it can flip.
                self.pending_branch = (None, False)
            return StepResult(next_index=target_idx)

        # HLIL_DO_WHILE back-edge: follow the concrete branch and record
        # the symbolic trace entry (if any shadow is present).
        #
        # Concolic never forks — concrete drives flow. But the loop
        # condition may carry a symbolic shadow from a seed register; if
        # so we record a _TraceEntry for the iterative-deepening loop to
        # flip in a later iteration.
        #
        # HLIL_WHILE / HLIL_FOR are NOT in _HLIL_LOOP_OPS; they fall
        # through to the inner adapter's degrade stub after the warn-once
        # scan fires (see concolic_function below).
        if isinstance(op, str) and op in self._HLIL_LOOP_OPS:
            from ragnar_analysis_framework.core.il_adapter.hlil import (
                _collect_valid_idxs,
            )
            cond = self._inner._eval(state, instruction.condition)
            if cond is None:
                _log_warn(
                    f"_ConcolicAdapter: {op} at index {index} condition "
                    f"evaluated to None; falling through to exit edge"
                )
                return StepResult(next_index=index + 1)
            # Resolve targets.
            body = getattr(instruction, "body", None)
            body_start: Optional[int] = None
            if body is not None:
                body_idxs = _collect_valid_idxs(body)
                if body_idxs:
                    body_start = min(body_idxs)
            exit_idx = index + 1
            if body_start is None:
                # Degenerate loop with no valid body indices — taking the
                # concrete continue edge would make zero progress (same
                # index). Take the exit edge and skip trace recording.
                _log_debug(
                    f"_ConcolicAdapter: {op} at index {index} has no valid "
                    f"body indices; taking exit edge only"
                )
                return StepResult(next_index=exit_idx)
            # Concrete decision drives flow (concolic essence).
            take_continue = bool(cond.concrete)
            target_idx = body_start if take_continue else exit_idx
            if cond.symbolic is not None:
                z3 = _z3()
                zero = z3.BitVecVal(0, cond.symbolic.size())
                predicate = (
                    cond.symbolic != zero if take_continue
                    else cond.symbolic == zero
                )
                self.pending_branch = (predicate, True)
            else:
                self.pending_branch = (None, False)
            return StepResult(next_index=target_idx)

        result = self._inner.step(state, function, index)
        target = result.target
        if target is not None and target.symbolic is not None:
            # Record the jump or return target that was taken, so that a later
            # iteration can ask for a different one.
            self.pending_branch = (target.symbolic == target.concrete, True)
        return result


# ----------------------------------------------------------------------
# Initial-state construction.
#
# Unlike the symbex driver, concolic doesn't fork mid-run — there is
# no `_clone_state` helper here. Each iteration is a full restart from
# the seeded initial state, so we just build that state fresh per
# iteration with whatever concrete values z3 returned for this run.
# Sharing the symbex clone helper across modules would buy nothing.
# ----------------------------------------------------------------------
def _build_initial_state(
    bv: Any,
    domain: ConcolicDomain,
    seeds: list[ConcolicSeed],
    seed_overrides: Optional[dict[str, int]] = None,
    function: Any = None,
) -> tuple[State[ConcolicValue], dict[str, int]]:
    """Construct a `State[ConcolicValue]` with seeded registers.

    For each `ConcolicSeed`:
      * The concrete component is taken from `seed_overrides[reg]`
        when present (the z3-solved value from a prior iteration), or
        from `seed.concrete_value` otherwise.
      * The symbolic shadow is `z3.BitVec(seed.symbolic_name, size*8)`
        — note we reuse the same symbolic name across iterations so
        the accumulated trace predicates stay solvable by reference to
        a stable variable name.

    Returns `(state, seeds_used)` where `seeds_used` is a fresh dict
    mapping register name → the concrete int we plugged in. Callers
    record this on each `ConcolicPath` so the report shows what input
    vector reached the path.
    """
    z3 = _z3()
    state: State[ConcolicValue] = State(bv=bv, domain=domain)
    seeds_used: dict[str, int] = {}
    for seed in seeds:
        concrete = (
            seed_overrides[seed.register]
            if seed_overrides is not None and seed.register in seed_overrides
            else seed.concrete_value
        )
        # Mask the concrete value to the seed width so an overly-large
        # solver answer doesn't smuggle through as a wider int.
        mask = (1 << (seed.size * 8)) - 1
        concrete_masked = concrete & mask
        value = ConcolicValue(
            concrete=concrete_masked,
            symbolic=z3.BitVec(seed.symbolic_name, seed.size * 8),
            size=seed.size,
        )
        # `set_reg` also seeds the parts of the register, such as `edi` in `rdi`.
        state.set_reg(seed.register, value)
        seeds_used[seed.register] = concrete_masked
    prepare_entry(state, function)
    return state, seeds_used


# ----------------------------------------------------------------------
# Per-iteration runner.
# ----------------------------------------------------------------------
def _run_one_path(
    state: State[ConcolicValue],
    il_function: Any,
    adapter: _ConcolicAdapter,
    *,
    max_loop_iters: int,
) -> tuple[bool, list[_TraceEntry]]:
    """Walk one concrete path through `il_function`.

    Returns `(completed, trace)`:

    * `completed` — True if the run ended on a clean RET (empty call
      stack); False if the loop bound was hit, or if a jump or return left
      the known code.
    * `trace` — ordered list of `_TraceEntry`s for every IF whose
      condition had a symbolic shadow. Concrete-only IFs are skipped.

    The loop here is a slimmed-down version of `symbex_function`'s
    main loop: no fork branch, since concolic always follows the
    concrete edge. CALL pushes a frame and swaps the function; RET
    pops a frame or completes when empty. The wrapper's
    `pending_branch` is checked after each step to record symbolic
    IFs.
    """
    trace: list[_TraceEntry] = []
    loop_counter: dict[int, int] = {}
    current_function = il_function
    state.curr_function = current_function
    state.curr_index = 0
    index = 0

    while True:
        visits = loop_counter.get(index, 0) + 1
        loop_counter[index] = visits
        if visits > max_loop_iters:
            _log_debug(
                f"concolic: loop bound hit at index {index} "
                f"(visits={visits}); halting path"
            )
            return False, trace

        state.curr_function = current_function
        state.curr_index = index

        try:
            result = adapter.step(state, current_function, index)
        except NotImplementedError as exc:
            # Mirrors symbex: a symbolic-store NotImplementedError is
            # swallowed (the store is a no-op) and we keep moving.
            # ConcolicDomain.value_to_bytes doesn't actually raise (it
            # drops the shadow silently), so this branch is defensive
            # against a future domain that does.
            _log_warn(
                f"concolic: store-time exception at index {index}: "
                f"{exc}; treating as no-op"
            )
            index += 1
            continue

        # Record the branch *before* honouring the StepResult's
        # next_index: pending_branch is paired with the IF that
        # produced it (the wrapper resets it at the start of every
        # step). Concrete-only IFs publish `(None, False)` and we
        # don't add a trace entry for those.
        if adapter.pending_branch is not None:
            predicate, was_symbolic = adapter.pending_branch
            if was_symbolic:
                prefix = tuple(entry.predicate for entry in trace)
                trace.append(_TraceEntry(predicate=predicate, prefix_predicates=prefix))

        if result.call_target is not None:
            result.enter_callee(state, index)
            current_function = result.call_target
            index = result.next_index or 0
            continue

        if result.is_return:
            frame = state.pop_call()
            if frame is None:
                return result.unresolved is None, trace
            current_function = frame.function
            index = frame.return_index if result.next_index is None else result.next_index
            continue

        if result.next_index is not None:
            index = result.next_index
            continue

        if result.unresolved is not None:
            return False, trace

        index += 1


# ----------------------------------------------------------------------
# Iterative-deepening loop helpers.
# ----------------------------------------------------------------------
def _build_path_condition(trace: list[_TraceEntry]) -> Any:
    """AND together every taken predicate into one z3 BoolRef.

    `None` if the trace is empty (no symbolic IFs encountered). We do
    not pre-wrap in `And(*preds)` for a single-element trace — z3
    is fine with bare BoolRefs in `solver.add(...)`, and keeping the
    expression shape minimal makes test assertions readable.
    """
    if not trace:
        return None
    z3 = _z3()
    preds = [entry.predicate for entry in trace]
    if len(preds) == 1:
        return preds[0]
    return z3.And(*preds)


def _solve_for_negation(
    trace: list[_TraceEntry],
    depth_to_flip: int,
    seeds: list[ConcolicSeed],
) -> Optional[dict[str, int]]:
    """Ask z3 for inputs that flip the branch at `depth_to_flip`.

    Builds a throwaway ``SolverPlugin`` (the single "constraints -> model"
    path in the codebase — see the module docstring's standalone note),
    seeds it with the prefix predicates plus ``Not(branch)``, and reads one
    model value per seed register's symbolic variable.  Returns ``None``
    when the negation is unsat/unknown.

    `depth_to_flip` is an index into `trace`. The new query is the
    conjunction of every prefix predicate (entries 0..depth-1) plus
    the NEGATION of `trace[depth_to_flip].predicate`. If z3 finds a
    model, we extract one int per seed register's symbolic variable
    (model-completing missing vars to 0) and return that as a new
    seed-overrides dict. `None` means the negation was unsat — no
    inputs can make this branch flip given the prefix.

    Returns `None` when:
      * z3.check() returns `unsat` (no solution)
      * z3.check() returns `unknown` (timeout / undecidable; treated
        as unsat for driver simplicity)
    """
    from ragnar_analysis_framework.core.sim.solver import SolverPlugin

    z3 = _z3()
    entry = trace[depth_to_flip]
    solver = SolverPlugin()
    for prefix_pred in entry.prefix_predicates:
        solver.add(prefix_pred)
    solver.add(z3.Not(entry.predicate))
    # Build the symbolic vars for every seed FIRST so we can pass them all to
    # model_values() and extract all values from ONE model.  Using per-seed
    # solver.eval() calls would issue independent solve/model pairs and could
    # return values from different models — not jointly consistent when seeds
    # are coupled by constraints (e.g. x + y == k).
    seed_vars = [
        (seed, z3.BitVec(seed.symbolic_name, seed.size * 8)) for seed in seeds
    ]
    vals = solver.model_values([var for _, var in seed_vars])
    if vals is None:
        return None
    return {seed.register: vals.get(var, 0) for seed, var in seed_vars}


# ----------------------------------------------------------------------
# Top-level driver.
# ----------------------------------------------------------------------
def concolic_function(
    bv: "BinaryView",
    function: "Function",
    seeds: list[ConcolicSeed],
    *,
    max_iterations: int = 8,
    max_loop_iters: int = 32,
    il_level: ILLevel = ILLevel.LLIL,
    registry: Optional[ProcedureRegistry] = None,
) -> ConcolicReport:
    """Iteratively explore paths through `function` using concolic execution.

    The driver:

    1. Builds an initial `State[ConcolicValue]` with each seed's
       `concrete_value` plugged into its register; the symbolic shadow
       is a free z3 BitVec named after the seed.
    2. Runs ONE concrete path end-to-end, recording the predicate of
       every `IF` whose condition had a symbolic shadow.
    3. For the next iteration, picks the deepest unflipped branch
       from the trace, asks z3 to find inputs that satisfy the prefix
       constraints AND the negation of that branch. If z3 says sat,
       restart with the new inputs; if z3 says unsat,
       `forks_pruned_unsat += 1` and try the next-deepest branch.
    4. Stops when:
       * `max_iterations` runs have completed, OR
       * the most recent run had no symbolic branches to negate, OR
       * every branch from the latest trace has been tried and all
         negations were unsat.

    Arguments:
        bv: BN BinaryView (or a fake exposing `arch.regs`).
        function: BN Function (or an IL-shaped fake — same fall-through
            as the symbex driver via `build_adapter_and_il`).
        seeds: Initial concrete + symbolic bindings. At least one is
            required to make the concolic story interesting; with zero
            seeds the run is fully concrete and stops after one
            iteration.
        max_iterations: Cap on the number of distinct paths the driver
            explores. Each iteration runs one path end-to-end. Default
            8 — enough for a handful of branches without ballooning
            solver work.
        max_loop_iters: Per-IL-index revisit cap for a single path.
            Loops that exceed this are halted (the path is recorded
            with `completed=False`). Default 32.
        il_level: LLIL, MLIL, or HLIL. HLIL follows the concrete branch
            at HLIL_IF and HLIL_DO_WHILE back-edges (both empirically
            validated), recording symbolic trace entries for iterative
            deepening. HLIL_WHILE / HLIL_FOR are not handled (post-
            loop exit index cannot be safely approximated); HLIL_SWITCH
            multi-way fan-out is not implemented. A one-time warning is emitted
            for functions containing WHILE, FOR, or SWITCH ops.
        registry: Procedure summary registry forwarded to the inner
            adapter. `None` uses the default (libc summaries).

    Returns:
        A `ConcolicReport` listing each path discovered, the input
        vector used to reach it, and counters for iteration count and
        unsat-pruned negation attempts.

    Note on `seeds=[]`:
        An empty seed list is legal: the driver runs one fully-concrete
        path and stops. The report has one `ConcolicPath` whose
        `path_condition is None` and whose `seeds` is `{}`. This is a
        useful degenerate case for callers that want concolic
        infrastructure without actually marking any inputs symbolic.
    """
    domain = ConcolicDomain()
    inner, il_function = build_adapter_and_il(function, il_level, registry)
    adapter = _ConcolicAdapter(inner)
    report = ConcolicReport()

    # Warn once if the HLIL function contains ops the concolic driver does
    # not yet handle for iterative deepening. HLIL_DO_WHILE is handled
    # (empirically validated); HLIL_WHILE / HLIL_FOR concrete edges are
    # not followed (exit-target guessing is unsafe for header-style loops);
    # HLIL_SWITCH multi-way fan-out is not implemented.
    if il_level is ILLevel.HLIL:
        _HLIL_UNFORKED_OPS = frozenset(
            {"HLIL_WHILE", "HLIL_FOR", "HLIL_SWITCH"}
        )
        for _inst in il_function:
            _op = getattr(getattr(_inst, "operation", None), "name", "")
            if _op in _HLIL_UNFORKED_OPS:
                if _op == "HLIL_SWITCH":
                    _log_warn(
                        "concolic_function: HLIL_SWITCH multi-way fan-out is not "
                        "yet handled for iterative deepening; switch-case paths "
                        "may not be reached. Use ILLevel.LLIL or MLIL for "
                        "switch-heavy functions."
                    )
                else:
                    _log_warn(
                        f"concolic_function: {_op} loop back-edge is not yet "
                        "validated — the post-loop exit index cannot be safely "
                        "approximated without a BN fixture; loop-body paths may "
                        "not be reached. Use ILLevel.LLIL or MLIL."
                    )
                break  # warn once per call, on the first unforked op seen

    # The set of seed-override dicts we've already tried, keyed by a
    # tuple of (register, value) pairs so we don't re-run an identical
    # input vector. Each entry corresponds to one run.
    seen_seeds: set[tuple[tuple[str, int], ...]] = set()

    # Initial run uses the caller-provided concrete values; subsequent
    # iterations replace this with the model z3 returns for a flipped
    # branch.
    current_overrides: Optional[dict[str, int]] = None

    while report.iterations_run < max_iterations:
        path, trace = _run_one_iteration(
            bv=bv,
            domain=domain,
            il_function=il_function,
            adapter=adapter,
            seeds=seeds,
            seed_overrides=current_overrides,
            max_loop_iters=max_loop_iters,
        )
        seed_key = tuple(sorted(path.seeds.items()))
        if seed_key in seen_seeds:
            _log_debug(
                "concolic: seed vector already explored; "
                "stopping iterative deepening"
            )
            break
        seen_seeds.add(seed_key)

        report.paths.append(path)
        report.iterations_run += 1

        # If there were no symbolic IFs, no further input flips are
        # possible — stop.
        if not trace:
            _log_debug(
                "concolic: no symbolic branches in trace; "
                "stopping iterative deepening"
            )
            break

        # Pick the deepest unflipped branch and try to negate it.
        # If unsat, try shallower and shallower — but each unsat
        # increments the prune counter. Loop until we find a sat
        # negation, or run out of trace entries to flip.
        found_next = False
        for depth in range(len(trace) - 1, -1, -1):
            overrides = _solve_for_negation(trace, depth, seeds)
            if overrides is None:
                report.forks_pruned_unsat += 1
                continue
            current_overrides = overrides
            found_next = True
            break
        if not found_next:
            _log_debug(
                "concolic: every branch negation was unsat; "
                "stopping iterative deepening"
            )
            break

    report.unimplemented = dict(inner.unimplemented)
    report.unmodeled_intrinsics = dict(inner.unmodeled_intrinsics)
    report.suspect_lifts = dict(inner.suspect_lifts)
    return report


def _run_one_iteration(
    *,
    bv: Any,
    domain: ConcolicDomain,
    il_function: Any,
    adapter: _ConcolicAdapter,
    seeds: list[ConcolicSeed],
    seed_overrides: Optional[dict[str, int]],
    max_loop_iters: int,
) -> tuple[ConcolicPath, list[_TraceEntry]]:
    """One iteration: build state, run path, package into a ConcolicPath.

    Internal helper so `concolic_function` reads top-down without
    nested state plumbing. Returns the path AND the raw trace, because
    the driver needs the trace (with z3 predicates) to decide what to
    negate for the next iteration — the path itself only exposes the
    combined `path_condition`.
    """
    run_state, seeds_used = _build_initial_state(
        bv, domain, seeds, seed_overrides, il_function
    )
    # The adapter is shared by all iterations, but each path has its own calls.
    adapter._inner.skipped_calls.clear()
    completed, trace = _run_one_path(
        run_state,
        il_function,
        adapter,
        max_loop_iters=max_loop_iters,
    )
    path = ConcolicPath(
        seeds=seeds_used,
        path_condition=_build_path_condition(trace),
        completed=completed,
        final_state=run_state,
        skipped_calls=dict(adapter._inner.skipped_calls),
    )
    return path, trace


__all__ = [
    "ConcolicPath",
    "ConcolicReport",
    "ConcolicSeed",
    "concolic_function",
]
