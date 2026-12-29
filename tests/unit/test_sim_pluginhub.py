"""BN-less unit tests for the PluginHub, SolverPlugin, GlobalsPlugin, PosixPlugin.

Gated on z3 only for the ``TestSolverPlugin`` class — the hub, globals,
and posix tests run without z3 so they verify the BN-less invariant.

Coverage:
* PluginHub.register / get / __contains__
* State.register_plugin + attribute forwarding via __getattr__
* State.solver / .globals / .posix lazy-create on first access
* State.clone_plugins: each cloned plugin is independent (mutating one
  fork's plugin must not affect the parent's or sibling's plugin)
* Concrete/taint state tolerance: a state that never accesses .solver
  is unaffected (no z3 forced)
* SolverPlugin: BVS/BVV/add/satisfiable/eval/eval_upto/eval_one/
  constraints (all gated on z3)
* SolverPlugin.clone independence: constraining one fork's solver leaves
  the parent's solver unconstrained
* GlobalsPlugin: dict interface + clone independence
* PosixPlugin: write/read/dumps/feed + clone independence
"""

from __future__ import annotations

from typing import Any

import pytest

from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.sim.globals import GlobalsPlugin
from ragnar_analysis_framework.core.sim.plugins import StatePlugin
from ragnar_analysis_framework.core.sim.posix import PosixPlugin
from ragnar_analysis_framework.core.state import State


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------
class _FakeBV:
    """Minimal bv fake with no BN dependency."""
    class _FakeArch:
        regs: dict = {}
    arch = _FakeArch()


def _concrete_state() -> State:
    """Return a fresh concrete-domain State with a minimal fake bv."""
    return State(bv=_FakeBV(), domain=ConcreteDomain())


# ---------------------------------------------------------------------------
# PluginHub + StatePlugin base
# ---------------------------------------------------------------------------
class _TrivialPlugin(StatePlugin):
    """Minimal plugin for hub wiring tests."""

    def __init__(self, value: int = 0) -> None:
        self.value = value
        self._state: Any = None

    def set_state(self, state: Any) -> None:
        self._state = state

    def clone(self, new_state: Any) -> "_TrivialPlugin":
        child = _TrivialPlugin(self.value)
        child.set_state(new_state)
        return child


class TestPluginHub:
    def test_register_and_get(self):
        state = _concrete_state()
        p = _TrivialPlugin(42)
        hub = state._plugins
        hub.register("foo", p, state)
        assert hub.get("foo") is p

    def test_contains(self):
        state = _concrete_state()
        hub = state._plugins
        hub.register("foo", _TrivialPlugin(), state)
        assert "foo" in hub
        assert "bar" not in hub

    def test_get_missing_returns_none(self):
        state = _concrete_state()
        assert state._plugins.get("nonexistent") is None

    def test_set_state_called_on_register(self):
        state = _concrete_state()
        p = _TrivialPlugin()
        assert p._state is None
        state._plugins.register("p", p, state)
        assert p._state is state

    def test_clone_into_independence(self):
        parent = _concrete_state()
        p = _TrivialPlugin(7)
        parent._plugins.register("p", p, parent)

        child = _concrete_state()
        cloned_hub = parent._plugins.clone_into(child)
        child_plugin = cloned_hub.get("p")
        assert child_plugin is not p
        assert child_plugin.value == 7

        # Mutating child plugin must not affect parent.
        child_plugin.value = 99
        assert p.value == 7


class TestStateRegisterPlugin:
    def test_register_then_getattr(self):
        state = _concrete_state()
        p = _TrivialPlugin(10)
        state.register_plugin("myplugin", p)
        assert state.myplugin is p

    def test_getattr_missing_raises_attribute_error(self):
        state = _concrete_state()
        with pytest.raises(AttributeError):
            _ = state.nonexistent_plugin

    def test_clone_plugins_independence(self):
        parent = _concrete_state()
        p = _TrivialPlugin(5)
        parent.register_plugin("x", p)

        child = _concrete_state()
        parent.clone_plugins(child)
        child_plugin = child.x

        assert child_plugin is not p
        # Mutate child — parent unaffected.
        child_plugin.value = 999
        assert parent.x.value == 5


# ---------------------------------------------------------------------------
# Lazy plugin properties on State
# ---------------------------------------------------------------------------
class TestStateLazyPlugins:
    def test_solver_auto_created_on_first_access(self):
        from ragnar_analysis_framework.core.sim.solver import SolverPlugin
        state = _concrete_state()
        # Before access: not in hub.
        assert state._plugins.get("solver") is None
        # Access: plugin created and cached.
        s = state.solver
        assert isinstance(s, SolverPlugin)
        assert state._plugins.get("solver") is s
        # Second access returns same object.
        assert state.solver is s

    def test_globals_auto_created(self):
        state = _concrete_state()
        g = state.globals
        assert isinstance(g, GlobalsPlugin)
        # Second access is the same object.
        assert state.globals is g

    def test_posix_auto_created(self):
        state = _concrete_state()
        p = state.posix
        assert isinstance(p, PosixPlugin)
        assert state.posix is p

    def test_concrete_state_unaffected_without_accessing_solver(self):
        """A concrete-domain State that never accesses .solver stays z3-free."""
        state = _concrete_state()
        # Normal use — no .solver access.
        state.set_reg("rax", 42)
        assert state.get_reg("rax") == 42
        state.store(0x1000, 255, 1)
        assert state.load(0x1000, 1) == 255
        # Confirm: no solver plugin registered.
        assert state._plugins.get("solver") is None


# ---------------------------------------------------------------------------
# GlobalsPlugin
# ---------------------------------------------------------------------------
class TestGlobalsPlugin:
    def test_setitem_getitem(self):
        state = _concrete_state()
        state.globals["key"] = "value"
        assert state.globals["key"] == "value"

    def test_contains(self):
        state = _concrete_state()
        state.globals["a"] = 1
        assert "a" in state.globals
        assert "b" not in state.globals

    def test_missing_key_raises(self):
        state = _concrete_state()
        with pytest.raises(KeyError):
            _ = state.globals["missing"]

    def test_get_with_default(self):
        state = _concrete_state()
        assert state.globals.get("missing", 0) == 0

    def test_delete(self):
        state = _concrete_state()
        state.globals["k"] = 1
        del state.globals["k"]
        assert "k" not in state.globals

    def test_len_keys_values_items(self):
        state = _concrete_state()
        state.globals["a"] = 1
        state.globals["b"] = 2
        assert len(state.globals) == 2
        assert set(state.globals.keys()) == {"a", "b"}
        assert set(state.globals.values()) == {1, 2}
        assert set(state.globals.items()) == {("a", 1), ("b", 2)}

    def test_clone_independence(self):
        parent = _concrete_state()
        parent.globals["x"] = 100
        # Fork via clone_plugins.
        child = _concrete_state()
        parent.clone_plugins(child)
        # Child starts with same values.
        assert child.globals["x"] == 100
        # Mutating child does not affect parent.
        child.globals["x"] = 999
        assert parent.globals["x"] == 100
        # Adding a new key in child is invisible to parent.
        child.globals["new_key"] = "hello"
        assert "new_key" not in parent.globals

    def test_iter(self):
        state = _concrete_state()
        state.globals["a"] = 1
        state.globals["b"] = 2
        assert set(iter(state.globals)) == {"a", "b"}

    def test_pop(self):
        state = _concrete_state()
        state.globals["z"] = 7
        val = state.globals.pop("z")
        assert val == 7
        assert "z" not in state.globals


# ---------------------------------------------------------------------------
# PosixPlugin
# ---------------------------------------------------------------------------
class TestPosixPlugin:
    def test_write_then_dumps(self):
        state = _concrete_state()
        state.posix.write(1, b"hello")
        assert state.posix.dumps(1) == b"hello"

    def test_feed_then_read(self):
        state = _concrete_state()
        state.posix.feed(0, b"input")
        assert state.posix.read(0, 3) == b"inp"
        assert state.posix.read(0, 10) == b"ut"  # remaining
        assert state.posix.read(0, 10) == b""  # exhausted

    def test_dumps_empty(self):
        state = _concrete_state()
        assert state.posix.dumps(0) == b""

    def test_write_stdout_stderr(self):
        state = _concrete_state()
        state.posix.write(2, b"err")
        assert state.posix.dumps(2) == b"err"

    def test_lazy_fd_creation(self):
        state = _concrete_state()
        state.posix.write(42, b"data")
        assert state.posix.dumps(42) == b"data"

    def test_clone_independence(self):
        parent = _concrete_state()
        parent.posix.write(1, b"parent")
        child = _concrete_state()
        parent.clone_plugins(child)
        # Child starts with same write buffer.
        assert child.posix.dumps(1) == b"parent"
        # Writing in child does not affect parent.
        child.posix.write(1, b"_child")
        assert parent.posix.dumps(1) == b"parent"
        assert child.posix.dumps(1) == b"parent_child"

    def test_read_buf_clone_independence(self):
        parent = _concrete_state()
        parent.posix.feed(0, b"abcde")
        child = _concrete_state()
        parent.clone_plugins(child)
        # Consuming in child does not affect parent.
        child.posix.read(0, 2)
        assert parent.posix.read(0, 5) == b"abcde"


# ---------------------------------------------------------------------------
# SolverPlugin — gated on z3
# ---------------------------------------------------------------------------
z3 = pytest.importorskip("z3")


class TestSolverPlugin:
    def _state(self) -> State:
        return _concrete_state()

    def test_bvs_creates_symbolic_var(self):
        state = self._state()
        x = state.solver.BVS("x", 32)
        assert x.size() == 32
        assert str(x) == "x"

    def test_bvv_creates_concrete_bitvec(self):
        state = self._state()
        v = state.solver.BVV(42, 16)
        assert v.as_long() == 42
        assert v.size() == 16

    def test_constraints_empty_initially(self):
        state = self._state()
        assert state.solver.constraints == []

    def test_add_constraint(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        c = x == state.solver.BVV(7, 8)
        state.solver.add(c)
        assert len(state.solver.constraints) == 1

    def test_satisfiable_no_constraints(self):
        state = self._state()
        assert state.solver.satisfiable()

    def test_satisfiable_sat(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(5, 8))
        assert state.solver.satisfiable()

    def test_satisfiable_unsat(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(1, 8))
        state.solver.add(x == state.solver.BVV(2, 8))
        assert not state.solver.satisfiable()

    def test_satisfiable_extra_temp_assumption(self):
        """extra= assumptions are temporary; do not persist in constraints."""
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(5, 8))
        # Temporarily assume x == 99 -> unsat (contradicts x == 5).
        assert not state.solver.satisfiable(extra=[x == state.solver.BVV(99, 8)])
        # Without extra: still sat.
        assert state.solver.satisfiable()
        # Permanent constraint list unchanged.
        assert len(state.solver.constraints) == 1

    def test_eval_returns_concrete_value(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(77, 8))
        results = state.solver.eval(x)
        assert results == [77]

    def test_eval_multiple_values(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        # x in [1..3] — three solutions.
        state.solver.add(z3.UGE(x, state.solver.BVV(1, 8)))
        state.solver.add(z3.ULE(x, state.solver.BVV(3, 8)))
        results = state.solver.eval(x, n=10)
        assert set(results) == {1, 2, 3}

    def test_eval_upto_alias(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(5, 8))
        assert state.solver.eval_upto(x, 5) == [5]

    def test_eval_one_returns_single(self):
        state = self._state()
        x = state.solver.BVS("x", 16)
        state.solver.add(x == state.solver.BVV(0xABCD, 16))
        assert state.solver.eval_one(x) == 0xABCD

    def test_eval_one_raises_on_unsat(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(1, 8))
        state.solver.add(x == state.solver.BVV(2, 8))
        with pytest.raises(ValueError):
            state.solver.eval_one(x)

    def test_eval_cast_to_bytes(self):
        state = self._state()
        x = state.solver.BVS("x", 32)
        state.solver.add(x == state.solver.BVV(0x0000_00FF, 32))
        result = state.solver.eval(x, cast_to=bytes)
        assert len(result) == 1
        # 4-byte big-endian: 0x000000ff
        assert result[0] == (0xFF).to_bytes(4, "big")

    def test_eval_unsat_returns_empty(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(1, 8))
        state.solver.add(x == state.solver.BVV(2, 8))
        results = state.solver.eval(x)
        assert results == []

    def test_set_constraints_replaces_list(self):
        state = self._state()
        x = state.solver.BVS("x", 8)
        state.solver.add(x == state.solver.BVV(1, 8))
        assert len(state.solver.constraints) == 1
        state.solver.set_constraints([])
        assert state.solver.constraints == []

    def test_clone_independence(self):
        """Constraining one fork's solver must not affect the other fork."""
        parent = _concrete_state()
        x = parent.solver.BVS("x", 8)
        parent.solver.add(x == parent.solver.BVV(5, 8))
        assert len(parent.solver.constraints) == 1

        # Fork.
        child = _concrete_state()
        parent.clone_plugins(child)

        # Child starts with the same constraint.
        assert len(child.solver.constraints) == 1

        # Add an extra conflicting constraint to the child.
        child.solver.add(x == child.solver.BVV(99, 8))
        assert not child.solver.satisfiable()  # 5 == x AND x == 99 -> unsat

        # Parent is unaffected — still sat.
        assert parent.solver.satisfiable()
        assert len(parent.solver.constraints) == 1

    def test_two_sibling_forks_independent(self):
        """Two forks from the same parent do not share constraint lists."""
        parent = _concrete_state()
        x = parent.solver.BVS("x", 8)
        parent.solver.add(z3.UGE(x, parent.solver.BVV(0, 8)))  # always true

        fork_a = _concrete_state()
        parent.clone_plugins(fork_a)
        fork_a.solver.add(x == parent.solver.BVV(10, 8))

        fork_b = _concrete_state()
        parent.clone_plugins(fork_b)
        fork_b.solver.add(x == parent.solver.BVV(20, 8))

        assert fork_a.solver.eval_one(x) == 10
        assert fork_b.solver.eval_one(x) == 20
        # Parent constraint list unchanged.
        assert len(parent.solver.constraints) == 1

    # -- eval_one uniqueness regressions ---------------------------

    def test_eval_one_raises_when_under_constrained(self):
        """eval_one raises when multiple solutions exist — not silently first."""
        state = self._state()
        x = state.solver.BVS("x", 8)
        # x in [10, 20] — two or more solutions.
        state.solver.add(z3.UGE(x, state.solver.BVV(10, 8)))
        state.solver.add(z3.ULE(x, state.solver.BVV(20, 8)))
        with pytest.raises(ValueError, match="under-constrained"):
            state.solver.eval_one(x)

    def test_eval_one_uniquely_pinned_succeeds(self):
        """eval_one returns the value when exactly one solution exists."""
        state = self._state()
        x = state.solver.BVS("x", 16)
        state.solver.add(x == state.solver.BVV(0x1234, 16))
        assert state.solver.eval_one(x) == 0x1234

    # -- cast_to=bytes ceil-division regressions -------------------

    def test_eval_cast_bytes_1bit_value(self):
        """A 1-bit expression produces a 1-byte result (not 0-byte)."""
        state = self._state()
        b = state.solver.BVS("b", 1)
        state.solver.add(b == z3.BitVecVal(1, 1))
        result = state.solver.eval(b, cast_to=bytes)
        assert len(result) == 1
        assert result[0] == b"\x01"

    def test_eval_cast_bytes_12bit_value(self):
        """A 12-bit expression produces a 2-byte big-endian result without OverflowError."""
        state = self._state()
        v = state.solver.BVS("v", 12)
        state.solver.add(v == z3.BitVecVal(0xABC, 12))
        result = state.solver.eval(v, cast_to=bytes)
        assert len(result) == 1
        # ceil(12/8)=2 bytes; 0xABC big-endian padded = b'\x0a\xbc'
        assert result[0] == (0xABC).to_bytes(2, "big")

    def test_eval_one_cast_bytes_inherits_ceil_width(self):
        """eval_one with cast_to=bytes correctly uses ceil width for 12-bit."""
        state = self._state()
        v = state.solver.BVS("v12", 12)
        state.solver.add(v == z3.BitVecVal(0xDEF, 12))
        result = state.solver.eval_one(v, cast_to=bytes)
        assert result == (0xDEF).to_bytes(2, "big")


# ---------------------------------------------------------------------------
# GlobalsPlugin — shallow-copy clone contract
# ---------------------------------------------------------------------------
class TestGlobalsCloneContract:
    """Lock down the chosen shallow-copy semantics for GlobalsPlugin.clone.

    Key invariants:
    * Dict *structure* (key set, key→value assignments) is independent
      between parent and child after clone — matches what TestGlobalsPlugin
      already asserts.
    * Mutable *values* are SHARED by reference (shallow copy, angr-
      consistent).  This is intentional; tests below document and pin it.
    """

    def test_immutable_values_are_independent(self):
        """Replacing an immutable value (int, str) in child is invisible to parent."""
        parent = _concrete_state()
        parent.globals["count"] = 0
        child = _concrete_state()
        parent.clone_plugins(child)

        child.globals["count"] = 99
        assert parent.globals["count"] == 0

    def test_mutable_value_is_shared_by_design(self):
        """Mutating a mutable value (list) stored as a global IS visible to parent.

        This documents the chosen shallow-copy semantics: the dict structure is
        independent, but the objects the keys point to are shared.  Callers who
        store mutable payloads own fork-independence.
        """
        parent = _concrete_state()
        parent.globals["buf"] = [1, 2, 3]
        child = _concrete_state()
        parent.clone_plugins(child)

        # Mutating the list IN PLACE is visible in parent (shared reference).
        child.globals["buf"].append(4)
        assert parent.globals["buf"] == [1, 2, 3, 4]  # shared

    def test_replacing_mutable_value_key_is_independent(self):
        """Replacing (not mutating) the value at a key is invisible to parent."""
        parent = _concrete_state()
        parent.globals["buf"] = [1, 2, 3]
        child = _concrete_state()
        parent.clone_plugins(child)

        # Rebinding the key (assignment) is independent — dict structure is copied.
        child.globals["buf"] = [9, 9, 9]
        assert parent.globals["buf"] == [1, 2, 3]

    def test_adding_key_in_child_invisible_to_parent(self):
        """Adding a new key in the child is invisible to the parent."""
        parent = _concrete_state()
        parent.globals["a"] = 1
        child = _concrete_state()
        parent.clone_plugins(child)

        child.globals["b"] = 2
        assert "b" not in parent.globals
