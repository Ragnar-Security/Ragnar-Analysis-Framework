"""Predefined merge-key callables group states correctly and never fuse
divergent var_scope states or divergent call-stack return_index."""
from __future__ import annotations

from types import SimpleNamespace

from ragnar_analysis_framework.symbex.sim_manager import (
    SimState,
    merge_key_by_address,
    merge_key_by_cursor,
    merge_key_default,
)


def _frame(fn=None, return_index=0, var_scope=0):
    return SimpleNamespace(
        function=fn or object(),
        return_index=return_index,
        var_scope=var_scope,
    )


def _sim(fn, index, var_scope, call_stack=()):
    state = SimpleNamespace(var_scope=var_scope, call_stack=list(call_stack))
    return SimState(state=state, function=fn, index=index, depth=0)


def test_by_cursor_same_cursor_same_scope_groups():
    fn = object()
    a = _sim(fn, 5, var_scope=0)
    b = _sim(fn, 5, var_scope=0)
    key = merge_key_by_cursor()
    assert key(a) == key(b)


def test_by_cursor_divergent_scope_does_not_group():
    fn = object()
    a = _sim(fn, 5, var_scope=1)
    b = _sim(fn, 5, var_scope=2)
    key = merge_key_by_cursor()
    assert key(a) != key(b)


def test_default_includes_call_stack_identity():
    fn = object()
    frame_a = _frame(return_index=3, var_scope=0)
    a = _sim(fn, 5, var_scope=0, call_stack=[frame_a])
    b = _sim(fn, 5, var_scope=0, call_stack=[])
    key = merge_key_default()
    assert key(a) != key(b)


def test_by_address_no_bn_falls_back_to_cursor():
    """Without a BN IL node (no .address attr) by_address falls back to cursor.

    Two states at the same (fn, index, var_scope) with no machine address
    available must group together, just as merge_key_by_cursor would.
    """
    fn = object()
    a = _sim(fn, 7, var_scope=0)
    b = _sim(fn, 7, var_scope=0)
    key = merge_key_by_address()
    assert key(a) == key(b)


# -----------------------------------------------------------------------
# Regression: call-stack return_index divergence must prevent merging
# on ALL three key constructors (the bug: _var_scope_guard omitted
# frame.function and frame.return_index, so two states at the same
# callee cursor reached via different call sites got identical keys
# and were wrongly merged, keeping only the first state's call_stack).
# -----------------------------------------------------------------------
def test_by_cursor_different_return_index_does_not_group():
    """Same (fn, index, var_scope) but different return_index → must NOT group."""
    fn = object()
    caller_fn = object()
    frame_a = _frame(fn=caller_fn, return_index=10, var_scope=0)
    frame_b = _frame(fn=caller_fn, return_index=20, var_scope=0)
    a = _sim(fn, 5, var_scope=0, call_stack=[frame_a])
    b = _sim(fn, 5, var_scope=0, call_stack=[frame_b])
    key = merge_key_by_cursor()
    assert key(a) != key(b)


def test_by_address_different_return_index_does_not_group():
    """Same cursor address + same var_scope but different return_index → must NOT group."""
    fn = object()
    caller_fn = object()
    frame_a = _frame(fn=caller_fn, return_index=10, var_scope=0)
    frame_b = _frame(fn=caller_fn, return_index=20, var_scope=0)
    a = _sim(fn, 5, var_scope=0, call_stack=[frame_a])
    b = _sim(fn, 5, var_scope=0, call_stack=[frame_b])
    key = merge_key_by_address()
    assert key(a) != key(b)


def test_default_different_return_index_does_not_group():
    """Default key: same (fn, index) but different return_index → must NOT group."""
    fn = object()
    caller_fn = object()
    frame_a = _frame(fn=caller_fn, return_index=10, var_scope=0)
    frame_b = _frame(fn=caller_fn, return_index=20, var_scope=0)
    a = _sim(fn, 5, var_scope=0, call_stack=[frame_a])
    b = _sim(fn, 5, var_scope=0, call_stack=[frame_b])
    key = merge_key_default()
    assert key(a) != key(b)
