"""Integration tests for analyses.result_mapping.

These tests require binaryninja (BN 5.3.9434) to run because they depend
on the real VariableSourceType enum and real BN Variable/Function/Arch objects.
They are skipped automatically in CI environments without BN.

Tests verify that ``map_llil_reg_to_variable`` and ``format_solved_inputs``
correctly map LLIL physical register names to MLIL/HLIL variable names using
the real branchy fixture binary.
"""

from __future__ import annotations

import os

import pytest

binaryninja = pytest.importorskip("binaryninja")

_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)
_BRANCHY = os.path.join(_FIXTURE_DIR, "branchy")

_HAVE_BRANCHY = os.path.exists(_BRANCHY)
_skip_branchy = pytest.mark.skipif(
    not _HAVE_BRANCHY,
    reason="requires tests/fixtures/branchy",
)


def _load_bv(path: str):
    return binaryninja.load(path)


def _close_bv(bv) -> None:
    try:
        f = getattr(bv, "file", None)
        if f is not None:
            closer = getattr(f, "close", None)
            if closer is not None:
                closer()
    except Exception:
        pass


# ----------------------------------------------------------------------
# Fake arch/fn helpers for BN-less sub-path testing
# These use real BN VariableSourceType enum values.
# ----------------------------------------------------------------------

def _make_fake_fn(arch, variables: list):
    """Build a minimal fake function with the given arch and variable list."""
    class _FakeFn:
        pass
    fn = _FakeFn()
    fn.arch = arch
    fn.vars = variables
    return fn


def _make_fake_var(name: str, source_type, storage: int):
    """Build a minimal fake variable with the given fields."""
    class _FakeVar:
        pass
    v = _FakeVar()
    v.name = name
    v.source_type = source_type
    v.storage = storage
    return v


# ----------------------------------------------------------------------
# Tests with real BN objects
# ----------------------------------------------------------------------

@_skip_branchy
def test_map_llil_reg_to_variable_arg1():
    """arg1 in branchy/_classify maps from x0 (the AArch64 first argument register)."""
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        # _classify on AArch64: arg1 is stored in x0
        result = map_llil_reg_to_variable(classify_fn, "x0")
        assert result == "arg1", (
            f"Expected x0 → 'arg1', got {result!r}. "
            f"fn.vars = {[(v.name, v.source_type, v.storage) for v in classify_fn.vars]}"
        )
    finally:
        _close_bv(bv)


@_skip_branchy
def test_map_llil_reg_to_variable_unknown_reg():
    """A register not associated with any MLIL variable returns None."""
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        # sp (stack pointer) is not a MLIL variable in _classify
        result = map_llil_reg_to_variable(classify_fn, "sp")
        assert result is None, (
            f"Expected sp → None (not an MLIL variable), got {result!r}"
        )
    finally:
        _close_bv(bv)


@_skip_branchy
def test_map_llil_reg_to_variable_no_arch_returns_none():
    """A function fake without .arch returns None gracefully."""
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    class _FakeFnNoArch:
        arch = None
        vars = []

    result = map_llil_reg_to_variable(_FakeFnNoArch(), "x0")
    assert result is None


@_skip_branchy
def test_map_llil_reg_to_variable_empty_vars():
    """A function fake with no vars returns None for any register."""
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        arch = classify_fn.arch

        # Fake function with the real arch but an empty vars list.
        fn = _make_fake_fn(arch, [])
        result = map_llil_reg_to_variable(fn, "x0")
        assert result is None
    finally:
        _close_bv(bv)


@_skip_branchy
def test_map_llil_reg_to_variable_register_var_with_real_source_type():
    """A fake variable with the real RegisterVariableSourceType enum value is matched."""
    from binaryninja import VariableSourceType
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        arch = classify_fn.arch

        # Build a fake variable that uses the real enum + the real x0 register index.
        x0_index = arch.regs["x0"].index
        fake_var = _make_fake_var(
            "my_arg",
            VariableSourceType.RegisterVariableSourceType,
            x0_index,
        )
        fn = _make_fake_fn(arch, [fake_var])
        result = map_llil_reg_to_variable(fn, "x0")
        assert result == "my_arg", (
            f"Expected fake register var x0 (idx={x0_index}) → 'my_arg', got {result!r}"
        )
    finally:
        _close_bv(bv)


@_skip_branchy
def test_map_llil_reg_to_variable_stack_offset():
    """A fake stack variable with the real StackVariableSourceType is matched."""
    from binaryninja import VariableSourceType
    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        arch = classify_fn.arch

        fake_var = _make_fake_var(
            "my_local",
            VariableSourceType.StackVariableSourceType,
            -8,  # typical AArch64 first local slot
        )
        fn = _make_fake_fn(arch, [fake_var])
        result = map_llil_reg_to_variable(fn, "sp", stack_offset=-8)
        assert result == "my_local"
    finally:
        _close_bv(bv)


@_skip_branchy
def test_format_solved_inputs_maps_x0_to_arg1():
    """format_solved_inputs rewrites 'x0' to 'arg1' for branchy/_classify."""
    from ragnar_analysis_framework.analyses.result_mapping import format_solved_inputs

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        solved = {"x0": 42}
        result = format_solved_inputs(classify_fn, solved)
        assert "arg1" in result, (
            f"Expected 'arg1' in result after mapping, got {result!r}"
        )
        assert result["arg1"] == 42
    finally:
        _close_bv(bv)


@_skip_branchy
def test_format_solved_inputs_preserves_unmapped():
    """format_solved_inputs preserves registers with no MLIL mapping."""
    from ragnar_analysis_framework.analyses.result_mapping import format_solved_inputs

    bv = _load_bv(_BRANCHY)
    try:
        classify_fn = next(fn for fn in bv.functions if "classify" in fn.name)
        solved = {"x0": 0x1, "sp": 0x99}  # sp is not an MLIL variable
        result = format_solved_inputs(classify_fn, solved)
        # x0 → arg1
        assert "arg1" in result
        assert result["arg1"] == 0x1
        # sp has no MLIL variable → preserved as-is
        assert "sp" in result
        assert result["sp"] == 0x99
    finally:
        _close_bv(bv)
