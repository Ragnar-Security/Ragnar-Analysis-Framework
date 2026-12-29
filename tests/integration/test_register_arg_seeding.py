"""Integration regression: register-arg seeding via ``call_state`` constrains paths.

This guards the centralised register-width propagation.  Before the fix, a symbolic
value placed in an argument register by ``CallingConvention.set_arg`` (which
``SimOS.setup_call`` / ``Factory.call_state`` use) did NOT propagate to its
overlapping sub-registers — so a callee reading the 32-bit sub-register (``edi``
on x86-64, ``w0`` on aarch64) for an ``int`` argument saw ``undef`` and every
path through it was UNCONSTRAINED (the symbex demo forked an extra path and
solved no concrete input).

After centralising propagation in ``State.set_reg``, the argument written to the
full-width register (``rdi``/``x0``) by ``cc.set_arg`` reaches the sub-register
the callee actually reads, so each path's branch on the argument is genuinely
constrained.  We prove that by exploring ``branchy/_classify`` — whose three
feasible paths correspond to ``x > 0`` / ``x < 0`` / ``x == 0`` — entirely
through the ``call_state`` seeding path (NOT a hand-written ``set_reg``), and
asserting the solved ``arg0`` values are DISTINCT per path (positive / negative
/ zero).  A regression to the old behaviour collapses these to "any value" and
the distinctness assertion fails.

Gating: ``binaryninja`` + ``z3`` required; the branchy fixture is committed.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("binaryninja")
z3 = pytest.importorskip("z3")

from ragnar_analysis_framework import ILLevel, Project  # noqa: E402
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue  # noqa: E402

_BRANCHY = os.path.join(
    os.path.dirname(__file__), os.pardir, "fixtures", "branchy"
)


@pytest.fixture(scope="module")
def branchy_proj() -> Project:
    proj = Project.from_path(_BRANCHY)
    try:
        yield proj
    finally:
        try:
            proj.bv.file.close()
        except Exception:
            pass


def _last_addr(fn) -> int:
    """Last unique machine address in the function's LLIL (explore target)."""
    addrs: list[int] = []
    try:
        for instr in fn.low_level_il.instructions:
            a = getattr(instr, "address", None)
            if a is not None and a not in addrs:
                addrs.append(a)
    except Exception:
        pass
    if not addrs:
        pytest.skip("could not collect LLIL addresses from _classify")
    return addrs[-1]


def test_call_state_register_arg_is_constrained_per_path(branchy_proj):
    """``call_state(classify, sym_arg)`` at LLIL yields per-path-distinct arg0.

    The argument is placed by ``cc.set_arg`` into the full-width arg register;
    the centralised ``State.set_reg`` propagation mirrors it down to the
    sub-register ``_classify`` reads.  We collect the solved ``arg0`` for every
    completed path and assert at least three are DISTINCT — the signature of a
    properly-constrained input flowing through the seeding path.
    """
    fn = branchy_proj.function("_classify")
    if fn is None:
        pytest.skip("no _classify function in branchy")
    addr = branchy_proj.symbol("_classify")
    assert addr is not None

    # Seed a NAMED 32-bit symbolic argument purely via call_state — this is the
    # cc.set_arg path the fix targets (NOT a manual set_reg).
    arg0 = SymbolicValue(expr=z3.BitVec("arg0", 32), size=4)
    state = branchy_proj.factory.call_state(addr, arg0, il=ILLevel.LLIL)

    simgr = branchy_proj.factory.simulation_manager(
        state,
        function=fn,
        il=ILLevel.LLIL,
        fork_budget=256,
        max_loop_iters=4,
        max_depth=64,
    )
    # Run to completion (the ``deadended`` stash holds paths that reached RET).
    simgr.run()

    paths = list(simgr.deadended)
    assert paths, f"no completed paths; stashes={simgr!r}"

    # For each completed path, solve for arg0 under that path's constraints.
    solved: list[int] = []
    constrained_paths = 0
    for s in paths:
        st = s.state
        if not st.solver.satisfiable():
            continue
        vals = st.solver.eval(arg0.expr)
        if vals:
            solved.append(int(vals[0]))
        # A path that genuinely constrains arg0 will not admit BOTH arg0=0 and
        # arg0=1 (the old unconstrained behaviour admitted any value).  We test
        # this by checking the path condition mentions arg0 at all.
        pc = getattr(st.solver, "constraints", None)
        if pc:
            joined = " ".join(c.sexpr() if hasattr(c, "sexpr") else str(c) for c in pc)
            if "arg0" in joined:
                constrained_paths += 1

    # The classic branchy/_classify story: x>0, x<0, x==0 → at least three
    # DISTINCT solved inputs once the register arg actually reaches the callee.
    distinct = set(solved)
    assert len(distinct) >= 3, (
        f"expected >=3 distinct solved arg0 values (constrained per path); "
        f"got {sorted(distinct)} from {len(paths)} paths — register-arg seeding "
        f"likely regressed to unconstrained (propagation not reaching the "
        f"sub-register the callee reads)"
    )

    # And at least three paths' conditions reference arg0 (i.e. the input
    # actually drives the branch — not undef).
    assert constrained_paths >= 3, (
        f"expected >=3 paths whose path condition mentions arg0; got "
        f"{constrained_paths}.  A path that does not mention arg0 branched on "
        f"undef, the pre-fix symptom."
    )


def test_call_state_register_arg_distinct_classes(branchy_proj):
    """The three solved classes are positive, negative, and zero.

    A sharper check than distinctness: the seeded 32-bit ``int`` argument's
    three feasible classes are ``x > 0`` (positive int32), ``x < 0`` (sign bit
    set), and ``x == 0``.  This is the documented ``symbex_demo`` story and only
    holds when the symbolic register arg reaches the comparison in the callee.
    """
    fn = branchy_proj.function("_classify")
    if fn is None:
        pytest.skip("no _classify function in branchy")
    addr = branchy_proj.symbol("_classify")

    arg0 = SymbolicValue(expr=z3.BitVec("arg0", 32), size=4)
    state = branchy_proj.factory.call_state(addr, arg0, il=ILLevel.LLIL)
    simgr = branchy_proj.factory.simulation_manager(
        state, function=fn, il=ILLevel.LLIL,
        fork_budget=256, max_loop_iters=4, max_depth=64,
    )
    simgr.run()

    completed = list(getattr(simgr, "deadended", []))
    solved: list[int] = []
    for s in completed:
        st = s.state
        if st.solver.satisfiable():
            vals = st.solver.eval(arg0.expr)
            if vals:
                solved.append(int(vals[0]) & 0xFFFFFFFF)

    if len(set(solved)) < 3:
        pytest.skip(
            f"fewer than 3 distinct solutions ({sorted(set(solved))}); "
            f"covered by the primary regression test"
        )

    def _class(v: int) -> str:
        if v == 0:
            return "zero"
        return "negative" if (v & 0x8000_0000) else "positive"

    classes = {_class(v) for v in solved}
    assert {"positive", "negative", "zero"}.issubset(classes), (
        f"expected positive/negative/zero arg0 classes; got {classes} "
        f"from solved={sorted(set(solved))}"
    )
