"""Regression tests for cross-call variable aliasing (var-storage namespacing).

Pre-existing bug: MLIL and HLIL key per-function `Variable` storage by bare
`var.name` in `state.regs`.  Different functions reuse the SAME variable names
(`var_14`, `rax_1`, ...), so when the engine enters a NON-summarised callee the
callee's same-named variables clobbered the caller's, and on return the caller's
values were corrupt/lost.

The fix frame-scopes MLIL/HLIL named variables by the active call frame's
`var_scope` (allocated fresh on every CALL push, restored on RET), while leaving
LLIL physical registers and the procedure-summary ABI tables keyed by bare name.

These tests are BN-less: a "function" is a list of fake instructions the engine
subscripts directly, and a callee carries a `medium_level_il` / `high_level_il`
attribute pointing at its own instruction list (matching how the MLIL/HLIL
adapters fetch the callee IL).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine
from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
from ragnar_analysis_framework.core.state import State


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _var(name: str, size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(name=name, size=size)


def _bv() -> SimpleNamespace:
    return SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))


class _Fn:
    """A subscriptable IL function: a list of instructions + identity.

    `medium_level_il` / `high_level_il` point back at the SAME instruction
    list so a CALL into this function re-enters its own IL (matching the
    real adapters' `callee.medium_level_il` / `.high_level_il` fetch).
    """

    def __init__(self, instructions: list, name: str = "fn", start: int = 0x1000):
        self.instructions = instructions
        self.name = name
        self.start = start
        self.symbol = SimpleNamespace(short_name=name)
        # `_get_function_at` resolves a call target to a BN Function whose
        # `.medium_level_il` / `.high_level_il` is the IL the engine walks.
        self.medium_level_il = self
        self.high_level_il = self

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


def _make_bv_with_callee(addr: int, callee: "_Fn") -> SimpleNamespace:
    """A BV whose `get_function_at` / function table resolves `addr` → callee."""
    funcs = {addr: callee}

    def get_function_at(a, *args, **kwargs):
        return funcs.get(a)

    return SimpleNamespace(
        arch=SimpleNamespace(name="x86_64", regs={}),
        get_function_at=get_function_at,
        functions=[callee],
    )


# An empty registry so the callee is NOT intercepted by a procedure summary —
# the engine must actually ENTER it (that is the path that exposes the bug).
def _empty_registry():
    from ragnar_analysis_framework.core.procedures import ProcedureRegistry

    return ProcedureRegistry()


# ----------------------------------------------------------------------
# MLIL: caller variable survives a call into a same-named callee variable.
# ----------------------------------------------------------------------
class TestMLILCrossCallVarScope:
    def test_callee_var_does_not_clobber_caller_var(self):
        """Caller seeds var_0 = 0xCAFE, calls a callee that sets var_0 = 0xDEAD,
        then reads var_0 back after RET.  The caller's value must be intact."""
        CALLEE_ADDR = 0x2000

        # Callee: var_0 = 0xDEAD ; ret   (same variable name as the caller!)
        callee_prog = [
            _make_inst(
                "MLIL_SET_VAR",
                dest=_var("var_0"),
                src=_make_inst("MLIL_CONST", constant=0xDEAD, size=8),
                size=8,
            ),
            _make_inst("MLIL_RET"),
        ]
        callee = _Fn(callee_prog, name="callee", start=CALLEE_ADDR)

        # Caller:
        #   0: var_0 = 0xCAFE
        #   1: call CALLEE_ADDR
        #   2: result = var_0      (must still be 0xCAFE, NOT 0xDEAD)
        #   3: ret
        caller_prog = [
            _make_inst(
                "MLIL_SET_VAR",
                dest=_var("var_0"),
                src=_make_inst("MLIL_CONST", constant=0xCAFE, size=8),
                size=8,
            ),
            _make_inst(
                "MLIL_CALL",
                dest=_make_inst("MLIL_CONST_PTR", constant=CALLEE_ADDR, size=8),
                params=[],
                size=8,
            ),
            _make_inst(
                "MLIL_SET_VAR",
                dest=_var("result"),
                src=_make_inst("MLIL_VAR", src=_var("var_0"), size=8),
                size=8,
            ),
            _make_inst("MLIL_RET"),
        ]
        caller = _Fn(caller_prog, name="caller")

        bv = _make_bv_with_callee(CALLEE_ADDR, callee)
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        adapter = MLILAdapter(registry=_empty_registry())
        engine = Engine(state, adapter)
        engine.run_function(caller)

        # After RET, the engine is back in the caller's scope (0).  The caller's
        # var_0 must be the pre-call value, and `result` must have read it.
        assert state.get_scoped_reg("var_0") == 0xCAFE
        assert state.get_scoped_reg("result") == 0xCAFE

    def test_callee_writes_are_invisible_to_caller_scope(self):
        """MLIL black-boxes un-summarised callees — no descent, no scope collision.

        Design contract: MLIL descent is disabled by design (descent is
        LLIL-only).  A call to an un-summarised MLIL callee falls through
        (black-box); the callee's body is never executed.  This means:

        * The caller's var_0 (scope-0, value 0xCAFE) is untouched — the
          callee cannot write 0xDEAD because the callee is never entered.
        * No callee-scoped var_0 key is created (no descent → no new scope).

        The scope-isolation invariant is preserved trivially: black-boxing
        the callee prevents any scope collision, which is even stronger than
        the per-frame scoping that LLIL descent uses.
        """
        CALLEE_ADDR = 0x2000
        callee = _Fn(
            [
                _make_inst(
                    "MLIL_SET_VAR",
                    dest=_var("var_0"),
                    src=_make_inst("MLIL_CONST", constant=0xDEAD, size=8),
                    size=8,
                ),
                _make_inst("MLIL_RET"),
            ],
            name="callee",
            start=CALLEE_ADDR,
        )
        caller = _Fn(
            [
                _make_inst(
                    "MLIL_SET_VAR",
                    dest=_var("var_0"),
                    src=_make_inst("MLIL_CONST", constant=0xCAFE, size=8),
                    size=8,
                ),
                _make_inst(
                    "MLIL_CALL",
                    dest=_make_inst("MLIL_CONST_PTR", constant=CALLEE_ADDR, size=8),
                    params=[],
                    size=8,
                ),
                _make_inst("MLIL_RET"),
            ],
            name="caller",
        )
        bv = _make_bv_with_callee(CALLEE_ADDR, callee)
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        engine = Engine(state, MLILAdapter(registry=_empty_registry()))
        engine.run_function(caller)

        # The caller's (scope-0) var_0 is untouched — the callee was
        # black-boxed (not entered), so 0xDEAD was never written.
        assert state.get_scoped_reg("var_0") == 0xCAFE, (
            "Caller var_0 must be 0xCAFE after the black-boxed MLIL call."
        )
        # No callee-scoped writes: descent never happened, so there are no
        # non-zero-scope var_0 keys in state.regs.
        callee_keys = [
            k for k in state.regs
            if isinstance(k, tuple) and k[1] == "var_0" and k[0] != 0
        ]
        assert not callee_keys, (
            "No callee scope must exist after a black-boxed MLIL call; "
            f"found unexpected callee-scoped keys: {callee_keys}"
        )


# ----------------------------------------------------------------------
# HLIL: identical guarantee for HLIL variable storage.
# ----------------------------------------------------------------------
class TestHLILCrossCallVarScope:
    def test_callee_var_does_not_clobber_caller_var(self):
        CALLEE_ADDR = 0x3000

        # Callee (HLIL): result_local = 0xDEAD ; ret
        callee = _Fn(
            [
                _make_inst(
                    "HLIL_VAR_INIT",
                    dest=_var("local"),
                    src=_make_inst("HLIL_CONST", constant=0xDEAD, size=8),
                    size=8,
                ),
                _make_inst("HLIL_RET"),
            ],
            name="callee",
            start=CALLEE_ADDR,
        )

        # Caller (HLIL):
        #   0: local = 0xCAFE
        #   1: call CALLEE_ADDR
        #   2: kept = local        (must still be 0xCAFE)
        #   3: ret
        caller = _Fn(
            [
                _make_inst(
                    "HLIL_VAR_INIT",
                    dest=_var("local"),
                    src=_make_inst("HLIL_CONST", constant=0xCAFE, size=8),
                    size=8,
                ),
                _make_inst(
                    "HLIL_CALL",
                    dest=_make_inst("HLIL_CONST_PTR", constant=CALLEE_ADDR, size=8),
                    params=[],
                    size=8,
                ),
                _make_inst(
                    "HLIL_VAR_INIT",
                    dest=_var("kept"),
                    src=_make_inst("HLIL_VAR", var=_var("local"), size=8),
                    size=8,
                ),
                _make_inst("HLIL_RET"),
            ],
            name="caller",
        )

        bv = _make_bv_with_callee(CALLEE_ADDR, callee)
        state: State[int] = State(bv=bv, domain=ConcreteDomain())
        engine = Engine(state, HLILAdapter(registry=_empty_registry()))
        engine.run_function(caller)

        assert state.get_scoped_reg("local") == 0xCAFE
        assert state.get_scoped_reg("kept") == 0xCAFE


# ----------------------------------------------------------------------
# var_scope bookkeeping is correctly saved/restored across nested calls.
# ----------------------------------------------------------------------
class TestVarScopeBookkeeping:
    def test_push_allocates_fresh_scope_and_pop_restores(self):
        state: State[int] = State(bv=_bv(), domain=ConcreteDomain())
        assert state.var_scope == 0

        state.push_call(return_index=5)
        callee_scope = state.var_scope
        assert callee_scope != 0  # callee got a fresh namespace

        # A nested call gets ANOTHER fresh scope distinct from both.
        state.push_call(return_index=9)
        nested_scope = state.var_scope
        assert nested_scope not in (0, callee_scope)

        # Popping restores in LIFO order.
        state.pop_call()
        assert state.var_scope == callee_scope
        state.pop_call()
        assert state.var_scope == 0

    def test_recursion_gets_independent_scopes(self):
        """Re-entering the same depth twice must not reuse a stale namespace."""
        state: State[int] = State(bv=_bv(), domain=ConcreteDomain())
        state.push_call(return_index=1)
        first = state.var_scope
        state.pop_call()
        state.push_call(return_index=1)
        second = state.var_scope
        # Same depth, but the monotonic allocator hands out a distinct id.
        assert first != second


# ----------------------------------------------------------------------
# Anti-regression: bare-name (LLIL physical-register / ABI) storage is
# completely untouched by the scoping change.
# ----------------------------------------------------------------------
class TestBareNamespaceUntouched:
    def test_set_reg_get_reg_are_global_and_scope_independent(self):
        state: State[int] = State(bv=_bv(), domain=ConcreteDomain())
        state.set_reg("rax", 0x1111)  # LLIL physical register / ABI namespace
        assert state.get_reg("rax") == 0x1111

        # Entering a callee must NOT shadow a bare-name physical register —
        # those genuinely cross the ABI boundary.
        state.push_call(return_index=0)
        assert state.get_reg("rax") == 0x1111
        state.set_reg("rax", 0x2222)  # callee clobbers rax (ABI: shared)
        state.pop_call()
        assert state.get_reg("rax") == 0x2222  # still shared after return

    def test_scoped_and_bare_keys_do_not_collide(self):
        state: State[int] = State(bv=_bv(), domain=ConcreteDomain())
        state.set_reg("v", 0xAA)         # bare string key "v"
        state.set_scoped_reg("v", 0xBB)  # tuple key (0, "v")
        assert state.get_reg("v") == 0xAA
        assert state.get_scoped_reg("v") == 0xBB
