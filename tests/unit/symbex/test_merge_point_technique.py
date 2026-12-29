"""MergePoint triggers simgr.merge() once the stash exceeds the threshold."""
from __future__ import annotations

from ragnar_analysis_framework.symbex.sim_techniques import (
    MergePoint,
    Veritesting,
)


class _FakeSimgr:
    def __init__(self):
        self.stashes = {"active": []}
        self.merge_calls = []

    def merge(self, stash="active", merge_key=None):
        self.merge_calls.append((stash, merge_key))
        # Simulate a merge collapsing the stash to one state.
        self.stashes[stash] = self.stashes[stash][:1]
        return self


def test_below_threshold_no_merge():
    simgr = _FakeSimgr()
    tech = MergePoint(threshold=4)
    states = [object(), object()]
    out = tech.filter(simgr, states, "active")
    assert simgr.merge_calls == []
    assert out == states


def test_above_threshold_triggers_merge():
    simgr = _FakeSimgr()
    tech = MergePoint(threshold=2)
    states = [object(), object(), object()]
    simgr.stashes["active"] = list(states)
    tech.filter(simgr, states, "active")
    assert len(simgr.merge_calls) == 1
    assert simgr.merge_calls[0][0] == "active"


def test_other_stash_ignored():
    simgr = _FakeSimgr()
    tech = MergePoint(threshold=1, stash="active")
    states = [object(), object()]
    tech.filter(simgr, states, "deadended")
    assert simgr.merge_calls == []


def test_veritesting_is_mergepoint_alias():
    assert Veritesting is MergePoint


def test_max_merges_cap_stops_further_merging():
    """Once max_merges rounds are consumed filter() returns states unchanged.

    Without this cap, a pathological loop that regenerates >threshold states
    every step would trigger a merge every filter() call, growing path
    conditions (O(M) Implies/Or nodes) and nested ITEs unboundedly.
    """
    simgr = _FakeSimgr()
    tech = MergePoint(threshold=1, max_merges=2)
    states = [object(), object()]
    simgr.stashes["active"] = list(states)

    # First two calls: below cap, merge fires.
    tech.filter(simgr, states, "active")
    simgr.stashes["active"] = list(states)  # reset stash to simulate regeneration
    tech.filter(simgr, states, "active")
    assert len(simgr.merge_calls) == 2

    # Third call: cap reached, merge must NOT fire.
    simgr.stashes["active"] = list(states)
    out = tech.filter(simgr, states, "active")
    assert len(simgr.merge_calls) == 2  # still 2 — cap prevented a third merge
    assert out == states  # states returned unchanged


def test_max_merges_none_is_unlimited():
    """max_merges=None (default) never caps merging."""
    simgr = _FakeSimgr()
    tech = MergePoint(threshold=1, max_merges=None)
    states = [object(), object()]
    for _ in range(5):
        simgr.stashes["active"] = list(states)
        tech.filter(simgr, states, "active")
    assert len(simgr.merge_calls) == 5
