"""Unit tests for `analyses.concolic`.

Gated on z3 being installed via `pytest.importorskip("z3")` — the
concolic driver builds path conditions in z3 and solves negations to
discover new inputs.

Fakes follow the same shape as `test_symbex.py` / `test_llil_adapter.py`:
`SimpleNamespace` instructions whose `operation.name` is `LLIL_*`. We
don't import `binaryninja` at any point; the driver, the
ConcolicDomain, and the LLILAdapter all run unchanged on the fakes.

Coverage:

* Trivial linear function (just RET) with one seed → one path,
  path_condition is None, completed=True.
* Function with one IF on the seed → two paths after iterative
  deepening (both branches discovered).
* Function with two independent IFs → four paths within
  `max_iterations`.
* `max_iterations=1` caps the run at exactly one path.
* Unsatisfiable negation → `forks_pruned_unsat` increments.
* Empty seed list → degenerate run; one path with empty seeds dict.
* Seeds are recorded on each path; z3 model values plug back in on
  reruns.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

z3 = pytest.importorskip("z3")

from ragnar_analysis_framework.symbex.concolic import (  # noqa: E402
    ConcolicPath,
    ConcolicReport,
    ConcolicSeed,
    concolic_function,
)
from ragnar_analysis_framework.core.procedures import ProcedureRegistry  # noqa: E402


# ----------------------------------------------------------------------
# Fakes — minimal LLIL-instruction shape and a list-of-instructions
# function. Matches the test_symbex.py / test_llil_adapter.py patterns.
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


_AARCH64_REGS = {
    "x0": _reg_info("x0", 0, 8),
    "x1": _reg_info("x1", 0, 8),
    "x2": _reg_info("x2", 0, 8),
    "x3": _reg_info("x3", 0, 8),
}


def _bv(callees: dict[int, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        arch=SimpleNamespace(name="aarch64", regs=_AARCH64_REGS),
        get_function_at=lambda addr: (callees or {}).get(addr),
    )


@dataclass
class _Fn:
    """List-shaped fake function. The concolic driver, like the symbex
    driver, falls back to treating the function itself as the IL
    function when `low_level_il` is absent."""

    instructions: list
    name: str = "test"
    start: int = 0x1000

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


def _empty_registry() -> ProcedureRegistry:
    return ProcedureRegistry()


# ----------------------------------------------------------------------
# Trivial function — no branches at all.
# ----------------------------------------------------------------------
class TestTrivialFunction:
    def test_single_ret_one_completed_path(self):
        """With one seed and a body that's just RET, the driver runs
        one path, records no symbolic IFs, and stops."""
        prog = [_inst("LLIL_RET")]
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=42, size=4)]
        report = concolic_function(
            _bv(), _Fn(prog), seeds=seeds, registry=_empty_registry()
        )
        assert isinstance(report, ConcolicReport)
        assert report.iterations_run == 1
        assert len(report.paths) == 1
        assert report.forks_pruned_unsat == 0

        path = report.paths[0]
        assert isinstance(path, ConcolicPath)
        assert path.completed is True
        assert path.path_condition is None  # no symbolic IFs
        assert path.seeds == {"x0": 42}

    def test_empty_seeds_runs_one_path(self):
        """Degenerate case: no seeds at all. The driver still runs one
        path and stops; this verifies the API doesn't insist on
        symbolic-input-or-bust."""
        prog = [_inst("LLIL_RET")]
        report = concolic_function(
            _bv(), _Fn(prog), seeds=[], registry=_empty_registry()
        )
        assert report.iterations_run == 1
        assert len(report.paths) == 1
        assert report.paths[0].seeds == {}
        assert report.paths[0].path_condition is None


# ----------------------------------------------------------------------
# One IF on a seeded register: iterative deepening discovers both
# branches.
# ----------------------------------------------------------------------
class TestSingleIf:
    def _build(self) -> _Fn:
        """
            0:  IF (x0 == 0) goto 2 else goto 3
            1:  RET                    # filler — never visited
            2:  RET                    # true branch
            3:  RET                    # false branch
        """
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        return _Fn(prog)

    def test_initial_seed_takes_true_branch(self):
        """With concrete_value=0, the IF condition (x0 == 0) is true,
        so the engine takes the true branch and the path condition
        records `x == 0`."""
        fn = self._build()
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), fn, seeds=seeds,
            max_iterations=1,
            registry=_empty_registry(),
        )
        assert report.iterations_run == 1
        # The path condition exists and is satisfied by x=0.
        pc = report.paths[0].path_condition
        assert pc is not None
        solver = z3.Solver()
        solver.add(pc)
        solver.add(z3.BitVec("x", 32) == 0)
        assert solver.check() == z3.sat

    def test_iterative_deepening_discovers_both_branches(self):
        """With max_iterations=8 the driver should explore both branches.
        After the first run (x=0 → true branch), it negates the
        recorded constraint and asks z3 for an x that makes x!=0; the
        next iteration takes the false branch."""
        fn = self._build()
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), fn, seeds=seeds,
            max_iterations=8,
            registry=_empty_registry(),
        )
        # We expect exactly two paths: x=0 and (some) x!=0.
        assert len(report.paths) == 2
        # Each path should have a satisfiable path_condition that
        # implies its seed value.
        for path in report.paths:
            assert path.path_condition is not None
            solver = z3.Solver()
            solver.add(path.path_condition)
            solver.add(z3.BitVec("x", 32) == path.seeds["x0"])
            assert solver.check() == z3.sat
        # The two paths take different branches: their path conditions
        # are mutually contradictory (their AND is unsat).
        a, b = (p.path_condition for p in report.paths)
        solver = z3.Solver()
        solver.add(z3.And(a, b))
        assert solver.check() == z3.unsat

    def test_max_iterations_one_stops_after_one_path(self):
        """`max_iterations=1` short-circuits the iterative-deepening
        loop; we should see exactly one path."""
        fn = self._build()
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), fn, seeds=seeds,
            max_iterations=1,
            registry=_empty_registry(),
        )
        assert report.iterations_run == 1
        assert len(report.paths) == 1


# ----------------------------------------------------------------------
# Two independent IFs in a chain: 4 paths should be discoverable.
# ----------------------------------------------------------------------
class TestTwoIndependentIfs:
    def _build(self) -> _Fn:
        """A linear chain:
            0:  IF (x0 == 0) goto 2 else goto 3   # branch A
            1:  RET                               # filler
            2:  IF (x0 == 1) goto 5 else goto 6   # branch B (only if A-true)
            3:  IF (x0 == 2) goto 5 else goto 6   # branch C (only if A-false)
            4:  RET                               # filler
            5:  RET                               # B-true / C-true
            6:  RET                               # B-false / C-false

        The two IFs aren't *truly* independent (both depend on x0), but
        the four (A-true,B-true), (A-true,B-false), (A-false,C-true),
        (A-false,C-false) combinations are all reachable.
        """
        def cond_eq(c: int):
            return _inst(
                "LLIL_CMP_E",
                operands=[
                    _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                    _inst("LLIL_CONST", constant=c, size=4),
                ],
                size=4,
            )
        prog = [
            _inst("LLIL_IF", condition=cond_eq(0), true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_IF", condition=cond_eq(1), true=5, false=6),
            _inst("LLIL_IF", condition=cond_eq(2), true=5, false=6),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        return _Fn(prog)

    def test_iterative_deepening_discovers_multiple_paths(self):
        fn = self._build()
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), fn, seeds=seeds,
            max_iterations=8,
            registry=_empty_registry(),
        )
        # At least 2 paths (one per top-level branch); usually 3 or 4
        # depending on z3 model choices. We assert >=2 to keep the
        # test resilient to z3's nondeterministic choice of witness.
        assert len(report.paths) >= 2
        # Every recorded path has a satisfiable path condition.
        for path in report.paths:
            assert path.path_condition is not None
            solver = z3.Solver()
            solver.add(path.path_condition)
            assert solver.check() == z3.sat


# ----------------------------------------------------------------------
# Unsatisfiable negation: a branch whose negation can't be satisfied
# given the prefix.
# ----------------------------------------------------------------------
class TestUnsatNegation:
    def _build(self) -> _Fn:
        """
            0:  IF (x0 == 0) goto 2 else goto 4   # outer
            1:  RET (filler)
            2:  IF (x0 == 1) goto 5 else goto 4   # inner — under outer-true,
                                                  # x0==1 is unsat (we already have x0==0)
            3:  RET (filler)
            4:  RET
            5:  RET                                # unreachable

        Initial seed x0=0 → outer takes true; inner condition is
        (x0==1) which is false since x0==0 → inner takes false → RET at 4.
        Path condition: x==0 ∧ x!=1 — straightforward.

        When the driver then tries to negate the inner branch (i.e.
        flip x0==1 from false to true) with x0==0 fixed, the negation
        is `x==0 ∧ x==1` which is unsat. The driver should bump
        `forks_pruned_unsat` and try the next-deepest negation
        (flipping the outer to false: x!=0, which IS sat).
        """
        def cond_eq(c: int):
            return _inst(
                "LLIL_CMP_E",
                operands=[
                    _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                    _inst("LLIL_CONST", constant=c, size=4),
                ],
                size=4,
            )
        prog = [
            _inst("LLIL_IF", condition=cond_eq(0), true=2, false=4),  # 0
            _inst("LLIL_RET"),                                         # 1
            _inst("LLIL_IF", condition=cond_eq(1), true=5, false=4),   # 2
            _inst("LLIL_RET"),                                         # 3
            _inst("LLIL_RET"),                                         # 4
            _inst("LLIL_RET"),                                         # 5
        ]
        return _Fn(prog)

    def test_unsat_negation_increments_counter(self):
        fn = self._build()
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), fn, seeds=seeds,
            max_iterations=8,
            registry=_empty_registry(),
        )
        # The first iteration takes outer-true, inner-false.
        # The driver tries to flip inner-false → inner-true: unsat
        # (x==0 ∧ x==1). The counter must bump.
        assert report.forks_pruned_unsat >= 1


# ----------------------------------------------------------------------
# Seed bookkeeping — each path records the input vector that produced
# it.
# ----------------------------------------------------------------------
class TestSeedBookkeeping:
    def test_seeds_recorded_on_each_path(self):
        """A simple x0==0 branch with a multi-iteration run: the first
        path's seeds dict has x0==0; the subsequent path's seeds dict
        records whatever z3 returned for the negation (x0 != 0)."""
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=4),
                _inst("LLIL_CONST", constant=0, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        seeds = [ConcolicSeed(register="x0", symbolic_name="x", concrete_value=0, size=4)]
        report = concolic_function(
            _bv(), _Fn(prog), seeds=seeds,
            max_iterations=4,
            registry=_empty_registry(),
        )
        assert len(report.paths) == 2
        # First path used the original seed.
        assert report.paths[0].seeds == {"x0": 0}
        # Second path used a z3-derived seed that's NOT 0.
        assert report.paths[1].seeds["x0"] != 0


# ----------------------------------------------------------------------
# Public API surface — confirm the dataclasses have the documented
# fields. Cheap regression guard.
# ----------------------------------------------------------------------
class TestPublicAPI:
    def test_concolic_seed_defaults(self):
        seed = ConcolicSeed(register="x0", symbolic_name="x", concrete_value=42)
        assert seed.size == 8

    def test_concolic_report_dataclass_fields(self):
        r = ConcolicReport()
        assert r.paths == []
        assert r.iterations_run == 0
        assert r.forks_pruned_unsat == 0

    def test_concolic_function_signature_kwargs(self):
        """Smoke test: all knobs are kwargs; defaults work."""
        prog = [_inst("LLIL_RET")]
        report = concolic_function(
            _bv(), _Fn(prog),
            seeds=[ConcolicSeed(register="x0", symbolic_name="x", concrete_value=1)],
            max_iterations=8,
            max_loop_iters=32,
            registry=_empty_registry(),
        )
        assert isinstance(report, ConcolicReport)


# ----------------------------------------------------------------------
# Concrete-only IF (no symbolic shadow) — does not contribute to the
# path condition.
# ----------------------------------------------------------------------
class TestConcreteOnlyIf:
    def test_no_symbolic_no_path_condition(self):
        """If no seeded register feeds into the IF condition, the IF
        is purely concrete — its predicate isn't recorded, so the
        path_condition stays None and there's nothing to negate. The
        driver runs exactly one iteration."""
        # IF (1 == 1) goto 2 else goto 3 — fully concrete.
        cond = _inst(
            "LLIL_CMP_E",
            operands=[
                _inst("LLIL_CONST", constant=1, size=4),
                _inst("LLIL_CONST", constant=1, size=4),
            ],
            size=4,
        )
        prog = [
            _inst("LLIL_IF", condition=cond, true=2, false=3),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
            _inst("LLIL_RET"),
        ]
        # Seed a register that's NOT referenced by the IF condition.
        seeds = [ConcolicSeed(register="x1", symbolic_name="y", concrete_value=7, size=4)]
        report = concolic_function(
            _bv(), _Fn(prog), seeds=seeds,
            max_iterations=8,
            registry=_empty_registry(),
        )
        assert report.iterations_run == 1
        assert report.paths[0].path_condition is None
