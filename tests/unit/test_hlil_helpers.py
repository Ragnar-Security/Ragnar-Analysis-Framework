"""BN-less unit tests for the HLIL branch-target helper functions.

These tests use lightweight duck-typed fake instruction objects (no
`binaryninja` import needed) to exercise:

  * `_collect_valid_idxs` — DFS gathering of valid instr_index values.
  * `_branch_start` — first valid flat index from a branch operand.
  * `_join_point` — merge-point index after an HLIL_IF.

Edge cases covered:
  * UINT64_MAX sentinel for HLIL_BLOCK containers.
  * Empty/NOP branches.
  * Nested HLIL_BLOCK inside a branch operand.
  * Multiple body stmts → min/max selection.
"""

from __future__ import annotations

from types import SimpleNamespace


from ragnar_analysis_framework.core.il_adapter.hlil import (
    _INVALID_INDEX,
    _branch_start,
    _collect_valid_idxs,
    _join_point,
)


# ----------------------------------------------------------------------
# Helpers to build fake HLIL nodes.
# ----------------------------------------------------------------------

def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _inst(op_name: str, instr_index: int = 0, **fields) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name), instr_index=instr_index)
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _block(*children) -> SimpleNamespace:
    """A fake HLIL_BLOCK container with instr_index == UINT64_MAX."""
    return SimpleNamespace(
        operation=_op("HLIL_BLOCK"),
        instr_index=_INVALID_INDEX,
        body=list(children),
    )


# ----------------------------------------------------------------------
# Tests for _collect_valid_idxs
# ----------------------------------------------------------------------

class TestCollectValidIdxs:
    def test_simple_instruction(self):
        node = _inst("HLIL_CONST", instr_index=5)
        assert _collect_valid_idxs(node) == [5]

    def test_hlil_block_yields_children(self):
        block = _block(
            _inst("HLIL_ASSIGN", instr_index=3),
            _inst("HLIL_ASSIGN", instr_index=4),
        )
        result = sorted(_collect_valid_idxs(block))
        assert result == [3, 4]

    def test_uint64_max_node_yields_nothing(self):
        # A non-block node whose instr_index is UINT64_MAX is skipped.
        node = _inst("HLIL_NOP", instr_index=_INVALID_INDEX)
        assert _collect_valid_idxs(node) == []

    def test_empty_block_yields_nothing(self):
        block = _block()
        assert _collect_valid_idxs(block) == []

    def test_nested_blocks_recurse(self):
        inner = _block(
            _inst("HLIL_ASSIGN", instr_index=7),
        )
        outer = _block(
            _inst("HLIL_ASSIGN", instr_index=5),
            inner,
        )
        result = sorted(_collect_valid_idxs(outer))
        assert result == [5, 7]

    def test_mixed_valid_and_invalid(self):
        block = _block(
            _inst("HLIL_ASSIGN", instr_index=2),
            _inst("HLIL_NOP", instr_index=_INVALID_INDEX),
            _inst("HLIL_ASSIGN", instr_index=4),
        )
        result = sorted(_collect_valid_idxs(block))
        assert result == [2, 4]


# ----------------------------------------------------------------------
# Tests for _branch_start
# ----------------------------------------------------------------------

class TestBranchStart:
    def test_plain_instruction_returns_its_index(self):
        node = _inst("HLIL_ASSIGN", instr_index=10)
        assert _branch_start(node) == 10

    def test_hlil_block_returns_min_child_index(self):
        block = _block(
            _inst("HLIL_ASSIGN", instr_index=5),
            _inst("HLIL_ASSIGN", instr_index=3),
        )
        # Should return the minimum, which is 3.
        assert _branch_start(block) == 3

    def test_empty_block_returns_none(self):
        block = _block()
        assert _branch_start(block) is None

    def test_none_operand_returns_none(self):
        assert _branch_start(None) is None

    def test_invalid_index_node_returns_none(self):
        node = _inst("HLIL_NOP", instr_index=_INVALID_INDEX)
        # Not a HLIL_BLOCK, but instr_index is UINT64_MAX: treated as invalid.
        assert _branch_start(node) is None

    def test_single_child_block_returns_that_index(self):
        block = _block(_inst("HLIL_RET", instr_index=99))
        assert _branch_start(block) == 99

    def test_nested_block_returns_min_valid_nested(self):
        inner = _block(_inst("HLIL_ASSIGN", instr_index=20))
        outer = _block(inner)
        assert _branch_start(outer) == 20


# ----------------------------------------------------------------------
# Tests for _join_point
# ----------------------------------------------------------------------

class TestJoinPoint:
    def _make_if(self, instr_index: int, true_body, false_body):
        """Build a minimal fake HLIL_IF node."""
        return _inst(
            "HLIL_IF",
            instr_index=instr_index,
            condition=_inst("HLIL_CONST", instr_index=instr_index),
            true=true_body,
            false=false_body,
        )

    def test_join_point_is_max_plus_one(self):
        # IF at index 2; true body has instructions 3,4; false has 5.
        # join = max(3,4,5) + 1 = 6.
        true_block = _block(
            _inst("HLIL_ASSIGN", instr_index=3),
            _inst("HLIL_ASSIGN", instr_index=4),
        )
        false_block = _block(
            _inst("HLIL_ASSIGN", instr_index=5),
        )
        if_inst = self._make_if(2, true_block, false_block)
        assert _join_point(if_inst) == 6

    def test_join_point_with_empty_false_branch(self):
        # Only true branch has instructions; false is empty block.
        true_block = _block(_inst("HLIL_ASSIGN", instr_index=5))
        false_block = _block()  # empty
        if_inst = self._make_if(4, true_block, false_block)
        # max(5) + 1 = 6
        assert _join_point(if_inst) == 6

    def test_join_point_with_both_branches_empty(self):
        # Both branches are empty blocks: fall back to instr_index + 1.
        true_block = _block()
        false_block = _block()
        if_inst = self._make_if(7, true_block, false_block)
        assert _join_point(if_inst) == 8

    def test_join_point_with_none_branches(self):
        # Both branches are None (NOP): fall back to instr_index + 1.
        if_inst = self._make_if(10, None, None)
        assert _join_point(if_inst) == 11

    def test_join_point_with_single_elem_branches(self):
        true_block = _block(_inst("HLIL_ASSIGN", instr_index=2))
        false_block = _block(_inst("HLIL_ASSIGN", instr_index=3))
        if_inst = self._make_if(1, true_block, false_block)
        assert _join_point(if_inst) == 4

    # ------------------------------------------------------------------
    # Guard: nested control flow inside a branch must NOT overshoot.
    #
    # HLIL flattens the IL tree in pre-order, so an IF's entire subtree
    # (both arms, including any nested loop/IF and their bodies) occupies a
    # CONTIGUOUS flat-index range.  The statement after the IF begins at
    # max(subtree indices) + 1.  _collect_valid_idxs recurses into both
    # HLIL_BLOCK bodies AND operands, so it captures every nested index;
    # max+1 therefore lands exactly on the merge point.  These tests pin
    # that invariant so a future change to the tree-walk can't silently
    # re-introduce an overshoot the symbex/concolic wrappers would consume.
    # ------------------------------------------------------------------

    def _nested_if(self, instr_index, true_body, false_body):
        # Faithful to BN: an HLIL_IF node exposes .true / .false AND lists
        # them (plus the condition) in .operands. _collect_valid_idxs_into
        # recurses into .operands for non-block nodes, so a fake without
        # .operands would hide the nested arms (undershoot). We include
        # .operands so the fake matches real BN structure.
        cond = _inst("HLIL_CONST", instr_index=instr_index)
        return _inst(
            "HLIL_IF",
            instr_index=instr_index,
            condition=cond,
            true=true_body,
            false=false_body,
            operands=[cond, true_body, false_body],
        )

    def test_join_point_nested_if_in_true_branch_no_overshoot(self):
        """if (c) { if (d) {a} else {b} } else {e} -> join is max+1, exact.

        Outer IF at 2. True arm holds an inner IF at 3 whose arms are
        stmts at 4 (true) and 5 (false). False arm is stmt at 6. The
        merge point after the OUTER if is 7 = max(3,4,5,6)+1. A higher
        nested index (5) must not push the join past 7.
        """
        inner_if = self._nested_if(
            3,
            _block(_inst("HLIL_ASSIGN", instr_index=4)),
            _block(_inst("HLIL_ASSIGN", instr_index=5)),
        )
        true_block = _block(inner_if)
        false_block = _block(_inst("HLIL_ASSIGN", instr_index=6))
        outer = self._make_if(2, true_block, false_block)
        assert _join_point(outer) == 7, (
            "nested IF subtree is contiguous; join must be max(...,6)+1=7"
        )

    def test_join_point_nested_do_while_in_branch_no_overshoot(self):
        """if (c) { do {body4} while(cond5) } else {e6} -> join = 7, exact.

        A nested loop inside the true arm: do-while node at 5 with body
        stmt at 4; else arm stmt at 6.  Merge = max(4,5,6)+1 = 7.  The
        loop's flat index (5, higher than the body 4) must not overshoot.
        """
        body_block = _block(_inst("HLIL_ASSIGN", instr_index=4))
        dw_cond = _inst("HLIL_CONST", instr_index=5)
        do_while = _inst(
            "HLIL_DO_WHILE",
            instr_index=5,
            condition=dw_cond,
            body=body_block,
            # Faithful to BN: the loop node lists its body (and condition)
            # in .operands so the index walk recurses into the body block.
            operands=[dw_cond, body_block],
        )
        true_block = _block(do_while)
        false_block = _block(_inst("HLIL_ASSIGN", instr_index=6))
        outer = self._make_if(2, true_block, false_block)
        assert _join_point(outer) == 7, (
            "nested do-while subtree is contiguous; join must be max(...,6)+1=7"
        )

    def test_join_point_nested_if_in_false_branch_no_overshoot(self):
        """if (c) {a3} else { if (d) {b5} else {c6} } -> join = 7, exact.

        Symmetric case: the nested IF lives in the FALSE arm. Outer IF at
        2, true stmt at 3, inner IF at 4 with arms at 5,6. Merge = 7.
        """
        inner_if = self._nested_if(
            4,
            _block(_inst("HLIL_ASSIGN", instr_index=5)),
            _block(_inst("HLIL_ASSIGN", instr_index=6)),
        )
        true_block = _block(_inst("HLIL_ASSIGN", instr_index=3))
        false_block = _block(inner_if)
        outer = self._make_if(2, true_block, false_block)
        assert _join_point(outer) == 7, (
            "nested IF in false arm; join must be max(...,6)+1=7"
        )
