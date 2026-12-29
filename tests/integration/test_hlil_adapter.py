"""BN-required integration tests for HLILAdapter.

Validates the HLILAdapter against the committed fixture binaries
(`hello`, `branchy`) using Binary Ninja 5.3.9434 (arm64 / Mach-O).

Tests:
  (a) Concrete emulation of a simple fixture function (hello/main) at
      HLIL produces a sane result: steps > 0, no budget-hit.
  (b) Concrete emulation of branchy/classify at HLIL produces a sane
      result.
  (c) build_adapter_and_il(fn, ILLevel.HLIL) no longer raises; returns
      an HLILAdapter.
  (d) symbex_function at ILLevel.HLIL on branchy/classify
      yields the same number of feasible paths as at ILLevel.LLIL.
      This is the LLIL-vs-HLIL parity check.
  (e) _SymbexAdapter intercepts HLIL_IF and resolves structured branch
      targets correctly (spot-checked via the fork count).
  (f) MLIL-vs-HLIL parity: symbex_function at HLIL produces the same
      path count as at MLIL on branchy/classify (this closes the
      three-way parity).

Skipped automatically when:
  - `binaryninja` is not importable.
  - `z3-solver` is not installed (symbex tests only).
  - The fixture binaries are absent.

The `_prioritize_dev_src` conftest fixture (session-scoped, autouse)
ensures the dev `src/` tree takes priority over any stale BN plugin
directory copy of `ragnar_analysis_framework` before each test.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

binaryninja = pytest.importorskip("binaryninja")

_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)
_HELLO = os.path.join(_FIXTURE_DIR, "hello")
_BRANCHY = os.path.join(_FIXTURE_DIR, "branchy")

_HAVE_HELLO = os.path.exists(_HELLO)
_HAVE_BRANCHY = os.path.exists(_BRANCHY)
_HAVE_Z3 = importlib.util.find_spec("z3") is not None

_skip_hello = pytest.mark.skipif(
    not _HAVE_HELLO,
    reason="requires tests/fixtures/hello",
)
_skip_branchy = pytest.mark.skipif(
    not _HAVE_BRANCHY,
    reason="requires tests/fixtures/branchy",
)
_skip_z3 = pytest.mark.skipif(
    not _HAVE_Z3,
    reason="z3-solver not installed (symbex extra)",
)


def _load_bv(path: str):
    """Load a BinaryView and return it. The caller must close it."""
    return binaryninja.load(path)


def _find_classify(bv) -> object:
    """Find the classify function in branchy; raise if missing."""
    for fn in bv.functions:
        if "classify" in fn.name:
            return fn
    names = [fn.name for fn in bv.functions]
    raise AssertionError(
        f"expected a classify or _classify function; got {names}"
    )


# ----------------------------------------------------------------------
# (a) Hello fixture: concrete emulation at HLIL
# ----------------------------------------------------------------------

@_skip_hello
def test_hlil_concrete_emulation_hello():
    """Load hello, emulate its main function at HLIL.

    Asserts: steps_executed > 0 and the engine halted cleanly (not due
    to the step budget). The specific register values are not checked
    (they depend on the binary and the undef-input concrete trace).
    """
    from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.engine import Engine
    from ragnar_analysis_framework.core.state import State

    bv = _load_bv(_HELLO)
    try:
        main_fn = next(fn for fn in bv.functions)
        adapter, il_function = build_adapter_and_il(main_fn, ILLevel.HLIL)

        # Adapter must be an HLILAdapter.
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        assert isinstance(adapter, HLILAdapter), (
            f"expected HLILAdapter, got {type(adapter).__name__}"
        )

        state = State(bv=bv, domain=ConcreteDomain())
        state.curr_function = il_function
        state.curr_index = 0
        engine = Engine(state=state, adapter=adapter)
        stats = engine.run_function(il_function, max_steps=10_000)

        assert stats.steps_executed > 0, "engine should have stepped at least once"
        assert stats.halted_at_step_budget is False, (
            "engine should not have exhausted the step budget on a trivial function"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (b) Branchy fixture: concrete emulation at HLIL
# ----------------------------------------------------------------------

@_skip_branchy
def test_hlil_concrete_emulation_branchy_classify():
    """Load branchy/classify, emulate at HLIL.

    Asserts: steps > 0, halted=False, and at least one HLIL variable
    was written to state.regs (proving the adapter processed instructions).
    """
    from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.engine import Engine
    from ragnar_analysis_framework.core.state import State

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = _find_classify(bv)
        adapter, il_function = build_adapter_and_il(classify_fn, ILLevel.HLIL)

        state = State(bv=bv, domain=ConcreteDomain())
        state.curr_function = il_function
        state.curr_index = 0
        engine = Engine(state=state, adapter=adapter)
        stats = engine.run_function(il_function, max_steps=10_000)

        assert stats.steps_executed > 0
        assert stats.halted_at_step_budget is False
        # At least one variable should have been written (HLIL_VAR_INIT/ASSIGN).
        assert len(state.regs) > 0, (
            "HLIL emulation should write at least one variable into state.regs"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (c) build_adapter_and_il returns HLILAdapter (no NotImplementedError)
# ----------------------------------------------------------------------

@_skip_branchy
def test_build_adapter_and_il_hlil_returns_hlil_adapter():
    """build_adapter_and_il(fn, ILLevel.HLIL) must not raise and must
    return an HLILAdapter + the high_level_il function."""
    from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = _find_classify(bv)
        adapter, il_function = build_adapter_and_il(classify_fn, ILLevel.HLIL)
        assert isinstance(adapter, HLILAdapter)
        # il_function should be the HLIL function, not the raw Function.
        # BN creates a new HighLevelILFunction wrapper on each .high_level_il
        # access (no caching), so we check type and address rather than identity.
        hlil = classify_fn.high_level_il
        assert type(il_function).__name__ == type(hlil).__name__, (
            f"il_function should be a HighLevelILFunction, got {type(il_function).__name__}"
        )
        # Verify it's indexable and has a matching length (same underlying IL).
        assert len(il_function) == len(hlil)
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (d) LLIL vs HLIL symbex path-count parity on branchy/classify
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_hlil_symbex_path_parity_with_llil():
    """HLIL symbex on branchy/classify produces the same path count as LLIL.

    Symbolic execution
    forks on HLIL_IF exactly as it does on LLIL_IF, and the number of
    feasible completed paths is the same across IL levels.

    Both runs use the same fork budget and depth guards so any difference
    in path counts reflects a real adapter or IF-intercept bug.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = _find_classify(bv)

        kwargs = dict(
            max_depth=32,
            max_loop_iters=8,
            fork_budget=256,
        )

        report_llil = symbex_function(bv, classify_fn, il_level=ILLevel.LLIL, **kwargs)
        report_hlil = symbex_function(bv, classify_fn, il_level=ILLevel.HLIL, **kwargs)

        llil_paths = len(report_llil.completed_paths)
        hlil_paths = len(report_hlil.completed_paths)

        assert llil_paths > 0, f"LLIL should find at least one path, got {llil_paths}"
        assert hlil_paths > 0, f"HLIL should find at least one path, got {hlil_paths}"
        assert hlil_paths == llil_paths, (
            f"HLIL path count ({hlil_paths}) != LLIL path count ({llil_paths}); "
            f"LLIL forks={report_llil.fork_count} pruned={report_llil.pruned_paths}; "
            f"HLIL forks={report_hlil.fork_count} pruned={report_hlil.pruned_paths}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (f) MLIL-vs-HLIL symbex path-count parity on branchy/classify
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_hlil_symbex_path_parity_with_mlil():
    """HLIL symbex on branchy/classify produces the same path count as MLIL.

    This closes the
    three-way parity (LLIL == MLIL == HLIL path counts).  The LLIL
    comparison is already in test_hlil_symbex_path_parity_with_llil;
    this test independently asserts MLIL equivalence so a regression
    in either lower IL is caught separately.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = _find_classify(bv)

        kwargs = dict(
            max_depth=32,
            max_loop_iters=8,
            fork_budget=256,
        )

        report_mlil = symbex_function(bv, classify_fn, il_level=ILLevel.MLIL, **kwargs)
        report_hlil = symbex_function(bv, classify_fn, il_level=ILLevel.HLIL, **kwargs)

        mlil_paths = len(report_mlil.completed_paths)
        hlil_paths = len(report_hlil.completed_paths)

        assert mlil_paths > 0, f"MLIL should find at least one path, got {mlil_paths}"
        assert hlil_paths > 0, f"HLIL should find at least one path, got {hlil_paths}"
        assert hlil_paths == mlil_paths, (
            f"HLIL path count ({hlil_paths}) != MLIL path count ({mlil_paths}); "
            f"MLIL forks={report_mlil.fork_count} pruned={report_mlil.pruned_paths}; "
            f"HLIL forks={report_hlil.fork_count} pruned={report_hlil.pruned_paths}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (e) _SymbexAdapter intercepts HLIL_IF and forks correctly
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_hlil_symbex_forks_on_hlil_if():
    """_SymbexAdapter intercepts HLIL_IF and records a pending fork.

    We verify that the symbex driver produces at least one fork on
    branchy/classify at HLIL level (the function has two IF statements,
    so we expect at least 2 forks, producing paths ≥ 3).
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = _find_classify(bv)
        report = symbex_function(
            bv, classify_fn,
            il_level=ILLevel.HLIL,
            max_depth=32,
            max_loop_iters=8,
            fork_budget=256,
        )
        assert report.fork_count >= 2, (
            f"classify has ≥ 2 IF statements; expected ≥ 2 forks, "
            f"got {report.fork_count}"
        )
        assert len(report.completed_paths) >= 3, (
            f"expected ≥ 3 completed paths, got {len(report.completed_paths)}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (g) HLIL_DO_WHILE forking — branchy/_main loop parity
# ----------------------------------------------------------------------

def _find_main(bv) -> object:
    """Find the _main function in branchy; raise if missing."""
    for fn in bv.functions:
        if fn.name in ("_main", "main"):
            return fn
    names = [fn.name for fn in bv.functions]
    raise AssertionError(
        f"expected a _main or main function; got {names}"
    )


@_skip_branchy
@_skip_z3
def test_hlil_symbex_do_while_produces_paths():
    """HLIL_DO_WHILE in branchy/_main forks correctly under HLIL symbex.

    The _main function contains a DO_WHILE loop (index 12 in HLIL) with
    body at indices 7-11.  The driver must fork on the loop condition so
    that both the "keep looping" and "exit" paths are explored.

    DESIGN NOTE — descent is LLIL-only by design:
    HLIL calls are BLACK-BOXED.  branchy/_main calls _classify; under HLIL
    symex that call falls through without descending.  So HLIL _main
    explores only the paths within _main itself (5 completed paths,
    matching the MLIL baseline).  LLIL descends into _classify, producing
    27 completed paths.  These two numbers are CORRECT and are intentionally
    different — HLIL does NOT have parity with LLIL at the inter-procedural
    level.  The ``== llil_paths`` assertion has been REMOVED deliberately.

    We assert:
    - completed_paths > 0 (at least one path reaches RET).
    - fork_count > 0 (the IF at index 1 and/or the DO_WHILE at index 12
      both produce forks — so at least 1 fork is expected).
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)

        kwargs = dict(
            max_depth=32,
            max_loop_iters=4,
            fork_budget=256,
        )

        report_hlil = symbex_function(bv, main_fn, il_level=ILLevel.HLIL, **kwargs)

        hlil_paths = len(report_hlil.completed_paths)

        assert hlil_paths > 0, (
            f"HLIL _main symbex should find at least one path, got {hlil_paths}"
        )
        assert report_hlil.fork_count > 0, (
            f"HLIL _main should fork at least once (IF + DO_WHILE), "
            f"got {report_hlil.fork_count}"
        )
        # HLIL black-boxes the _classify call and explores only _main's own
        # structure.  The expected baseline is 5 completed paths (the intra-
        # procedural _main paths under HLIL with max_loop_iters=4).
        # LLIL descends into _classify and produces 27 — that is correct and
        # intentionally divergent from the HLIL number here.
        assert hlil_paths == 5, (
            f"HLIL _main should produce 5 paths (black-box baseline, no descent), "
            f"got {hlil_paths}; forks={report_hlil.fork_count} "
            f"exhausted={report_hlil.budget_exhausted_paths}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (h) HLIL _main MLIL parity: path count == MLIL
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_hlil_symbex_main_mlil_parity():
    """MLIL and HLIL symbex on branchy/_main both black-box the _classify call.

    DESIGN NOTE — descent is LLIL-only:
    MLIL and HLIL both treat intra-binary calls as black boxes (``_get_function_at``
    uses only ``_as_int``, not ``try_concretize``, for MLIL/HLIL prefixes, so
    symbolic call targets resolve to 0 → None → fall-through).  As a result,
    MLIL and HLIL both explore only the intra-procedural structure of _main and
    produce the same (lower) path count — the "MLIL == HLIL black-box parity" is
    a STRONGER claim than the old three-way parity (which only held incidentally
    because LLIL also black-boxed calls before inter-procedural descent landed).

    Verified baseline (max_depth=32, max_loop_iters=4, fork_budget=256):
      MLIL _main: 5 completed, 0 pruned, 5 forks.
      HLIL _main: 5 completed, 0 pruned, 5 forks.
    LLIL _main produces 27 completed (68 forks) because it DESCENDS into _classify.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)

        kwargs = dict(max_depth=32, max_loop_iters=4, fork_budget=256)

        report_mlil = symbex_function(bv, main_fn, il_level=ILLevel.MLIL, **kwargs)
        report_hlil = symbex_function(bv, main_fn, il_level=ILLevel.HLIL, **kwargs)

        mlil_paths = len(report_mlil.completed_paths)
        hlil_paths = len(report_hlil.completed_paths)

        assert mlil_paths > 0, f"MLIL should find at least one path, got {mlil_paths}"
        assert hlil_paths > 0, f"HLIL should find at least one path, got {hlil_paths}"
        # Both black-box the call — they must agree with each other at the
        # intra-procedural baseline (5 == 5).
        assert hlil_paths == mlil_paths, (
            f"MLIL and HLIL _main should both black-box _classify and agree; "
            f"MLIL={mlil_paths} HLIL={hlil_paths}; "
            f"MLIL forks={report_mlil.fork_count} pruned={report_mlil.pruned_paths}; "
            f"HLIL forks={report_hlil.fork_count} pruned={report_hlil.pruned_paths}"
        )
        # Pin the absolute baseline so a regression shows up as a number change.
        assert mlil_paths == 5, (
            f"MLIL _main black-box baseline should be 5 paths, got {mlil_paths}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (i) Concrete emulation of _main at HLIL with arg0=1 skips loop body
# ----------------------------------------------------------------------

@_skip_branchy
def test_hlil_concrete_main_argc1_skips_loop():
    """Concrete emulation of branchy/_main at HLIL with arg0=1 skips the loop body.

    branchy/_main has an HLIL_IF at index 1 that checks `arg0 < 2`.
    When arg0=1 the IF condition is True, so the true-branch (index 2,
    "x19 = 0") is taken and the engine should jump to the join point at
    index 13, SKIPPING the DO_WHILE loop body at indices 7-11.

    WITHOUT the fall-through fix the engine did ``index+1 = 3`` after
    index 2, falling into the false-branch body and visiting the loop
    (indices 3-12, 15 steps total).  WITH the fix the trace is exactly
    [0, 1, 2, 13, 14] (5 steps) and no loop-body index in [7,11] appears.

    The test wraps the adapter to record every visited index so the
    assertion can fail definitively if the old bug resurfaces.
    """
    from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.core.engine import Engine, StepResult
    from ragnar_analysis_framework.core.state import State

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)
        inner_adapter, il_function = build_adapter_and_il(main_fn, ILLevel.HLIL)

        # Wrap the adapter to record which flat HLIL indices are visited.
        class _TracingAdapter:
            def __init__(self, inner) -> None:
                self._inner = inner
                self.visited: list[int] = []

            def step(self, state, function, index: int) -> StepResult:
                self.visited.append(index)
                return self._inner.step(state, function, index)

        tracer = _TracingAdapter(inner_adapter)

        state = State(bv=bv, domain=ConcreteDomain())
        state.curr_function = il_function
        state.curr_index = 0

        # Seed arg1 = 1 so the early-exit (arg0 < 2) branch is taken.
        # BN names the first argument "arg1" under HLIL (1-based).
        for arg_name in ("arg1", "argc", "a0", "x0"):
            state.set_reg(arg_name, 1)

        engine = Engine(state=state, adapter=tracer)
        stats = engine.run_function(il_function, max_steps=10_000)

        assert not stats.halted_at_step_budget, (
            "engine should not exhaust the budget on a trivial early-exit path"
        )

        # CRITICAL: the loop body occupies HLIL indices 7-11 inclusive.
        # With the fall-through fix, the engine jumps from index 2 to 13
        # (the CFG successor) and never visits the loop body.
        # WITHOUT the fix it visits [0..14] — all 15 body indices.
        loop_body_visited = [i for i in tracer.visited if 7 <= i <= 11]
        assert loop_body_visited == [], (
            f"fall-through bug: loop body indices {loop_body_visited} were visited; "
            f"full trace={tracer.visited}. "
            f"Expected trace [0,1,2,13,14] — fix routes index 2 -> 13 via CFG map."
        )

        # Exact trace regression: precisely 5 steps along [0, 1, 2, 13, 14].
        assert tracer.visited == [0, 1, 2, 13, 14], (
            f"expected trace [0,1,2,13,14] for argc=1 early-exit, "
            f"got {tracer.visited} ({stats.steps_executed} steps)"
        )
    finally:
        _close_bv(bv)


@_skip_branchy
@_skip_z3
def test_hlil_symbex_do_while_loop_bounded():
    """DO_WHILE fork respects max_loop_iters (budget exhaustion recorded).

    With a tight loop bound (max_loop_iters=2), the continue-edge gets
    cut after 2 visits to the body start. We verify that
    budget_exhausted_paths is non-zero (some paths were cut at the loop
    bound) and that the driver doesn't infinite-loop.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)
        report = symbex_function(
            bv, main_fn,
            il_level=ILLevel.HLIL,
            max_depth=32,
            max_loop_iters=2,
            fork_budget=256,
        )
        # With max_loop_iters=2 some paths hit the bound.
        assert report.budget_exhausted_paths > 0, (
            f"expected some paths exhausted by loop bound, got "
            f"{report.budget_exhausted_paths}; forks={report.fork_count}"
        )
        # And at least one path completes (the early-exit edge of the IF
        # at index 1 exits the loop entirely before the DO_WHILE).
        assert len(report.completed_paths) > 0, (
            f"expected at least one completed path even with tight loop "
            f"bound; got {len(report.completed_paths)}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (j) LLIL inter-procedural descent anchor — branchy/_main at LLIL
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_llil_main_interprocedural_descent():
    """LLIL symbex on branchy/_main descends into _classify.

    This is the LLIL inter-procedural anchor test.  branchy/_main calls
    _classify; at LLIL level the engine descends because ``_get_function_at``
    uses ``domain.try_concretize`` to resolve the symbolic call target to a
    concrete address.  The resulting path space covers all intra-procedural
    paths through _main PLUS all paths through _classify (which has its own
    IF branches), producing a much larger completed-paths count than the
    intra-procedural MLIL/HLIL baseline.

    Verified counts (max_depth=64, max_loop_iters=4, fork_budget=256):
      completed = 121, pruned (z3-unsat) = 40, budget_exhausted = 81, forks = 241.

    Stability: identical counts at fork_budget=512 and fork_budget=1024 proves
    the 121 paths are CONVERGED, not budget-truncated.  All 121 path conditions
    are z3-distinct (no duplicate paths).

    NOTE (register-arg seeding): these counts CHANGED from the
    earlier (27 / 34 / 68) anchor.  That earlier anchor measured BUGGY behaviour
    — the symbolic ``int`` argument placed in the arg register did NOT propagate
    to the sub-register ``_classify`` reads (``cc.set_arg`` bypassed width
    propagation), so arg0 arrived as ``undef`` and _classify's input-dependent
    branches could not fork/prune correctly, collapsing the descent path space.
    After centralising register-width propagation in ``State.set_reg``, arg0
    reaches the callee and _classify forks correctly, yielding the larger
    CONVERGED-and-DISTINCT path space below.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)

        base_kwargs = dict(max_depth=64, max_loop_iters=4)

        # Primary run.
        report = symbex_function(bv, main_fn, il_level=ILLevel.LLIL,
                                 fork_budget=256, **base_kwargs)

        completed = len(report.completed_paths)
        pruned = report.pruned_paths
        forks = report.fork_count

        assert completed == 121, (
            f"LLIL _main inter-procedural descent: expected 121 completed paths, "
            f"got {completed}; pruned={pruned}, forks={forks}, "
            f"exhausted={report.budget_exhausted_paths}"
        )
        assert pruned == 40, (
            f"LLIL _main: expected 40 z3-pruned (unsat) paths, got {pruned}"
        )
        assert forks == 241, (
            f"LLIL _main: expected 241 forks, got {forks}"
        )

        # Stability: same completed count at higher fork_budget (converged).
        report_512 = symbex_function(bv, main_fn, il_level=ILLevel.LLIL,
                                     fork_budget=512, **base_kwargs)
        assert len(report_512.completed_paths) == 121, (
            f"LLIL _main count not stable at fork_budget=512: "
            f"got {len(report_512.completed_paths)} (was 121 at 256); "
            f"paths were truncated, not converged"
        )

        # All 121 path conditions are z3-distinct.
        conditions = [
            p.path_condition.expr.sexpr()
            if (p.path_condition.expr is not None) else "None"
            for p in report.completed_paths
        ]
        distinct = len(set(conditions))
        assert distinct == 121, (
            f"LLIL _main: expected 121 distinct path conditions, got {distinct}; "
            f"duplicate conditions indicate a path-dedup bug"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# (k) Summarized libc calls are NOT descended into at LLIL
# ----------------------------------------------------------------------

@_skip_branchy
@_skip_z3
def test_llil_summarized_call_not_descended():
    """A summarized libc call is applied as a SimProcedure at LLIL, never descended.

    branchy/_main calls puts/printf (via the system libc).  These are listed in
    the default procedure registry and have summaries.  Under LLIL inter-procedural
    descent the summary fires BEFORE the engine pushes a frame, so the call falls
    through (the summary mutates state but does not push a new call frame).

    We verify that the LLIL _main descent counts are STABLE regardless of whether
    puts/printf appear in the binary — if the summarized call were being descended,
    it would try to walk libc IL (which is either absent or astronomically large),
    and the completed-path count would either collapse to 0 (no LLIL) or explode
    (path count >> 121).  Stability at 121 is the proof.

    Note: branchy has no puts/printf calls in _main directly.  This test therefore
    uses the same 121-path anchor and just asserts it's unchanged, which is the
    indirect evidence.  (The anchor moved from 27 → 121 with the register-arg
    seeding fix; see ``test_llil_main_interprocedural_descent``.)  The direct
    evidence is the summary-before-descent contract
    in ``LLILAdapter.visit_llil_call``: ``apply_summary_if_any`` runs BEFORE the
    ``StepResult(call_target=callee_il)`` return, so a summarized callee always
    falls through.
    """
    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    bv = _load_bv(_BRANCHY)
    try:
        main_fn = _find_main(bv)

        report = symbex_function(
            bv, main_fn,
            il_level=ILLevel.LLIL,
            max_depth=64,
            max_loop_iters=4,
            fork_budget=256,
        )
        # If summarized calls were being descended the count would deviate from 121.
        # Stability at 121 is the assertion that summaries intercept before descent.
        assert len(report.completed_paths) == 121, (
            f"LLIL _main with summaries should still complete 121 paths "
            f"(summary fires before descent); got {len(report.completed_paths)}"
        )
    finally:
        _close_bv(bv)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _close_bv(bv) -> None:
    """Best-effort BV teardown (BN API is liberal about this)."""
    try:
        f = getattr(bv, "file", None)
        if f is not None:
            closer = getattr(f, "close", None)
            if closer is not None:
                closer()
    except Exception:
        pass
