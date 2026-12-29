"""Result mapping — bridge LLIL physical registers to readable variable names.

When symbolic execution runs at LLIL level, solved inputs are reported as
physical registers (``x0``, ``x1``, ``rdi``, etc.).  These are correct but
opaque compared to the MLIL/HLIL variable names that the user sees in
Binary Ninja's disassembly view (``arg1``, ``arg2``, ``var_8``, etc.).

This module provides a small helper that, given a BN ``Function`` and a
physical register name, maps it to the corresponding MLIL variable name.
The mapping is built from BN's ``function.vars`` — each ``Variable`` carries
a ``source_type`` (register, stack, or flag) and a ``storage`` field that
identifies which register (by BN register-info index) the MLIL/HLIL lifter
associated with that variable.

Only register-to-variable mapping is implemented.  The ``stack_offset``
parameter on ``map_llil_reg_to_variable`` and the ``StackVariableSourceType``
branch are present for future use but no current caller passes a stack offset.

Usage example::

    from ragnar_analysis_framework.analyses.result_mapping import map_llil_reg_to_variable

    solved = {"x0": 42, "x1": 7}
    for reg_name, value in solved.items():
        var_name = map_llil_reg_to_variable(fn, reg_name) or reg_name
        print(f"  {var_name} = {value:#x}")

Import-time policy
------------------
This module must remain importable without ``binaryninja``.  All BN imports
are lazy (at call time).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import Function


def map_llil_reg_to_variable(
    fn: "Function",
    reg_name: str,
    *,
    stack_offset: Optional[int] = None,
) -> Optional[str]:
    """Map a physical register or stack-slot to an MLIL/HLIL variable name.

    Iterates ``fn.vars`` and looks for a ``Variable`` whose ``source_type``
    and ``storage`` match the given register or stack offset.  Returns the
    variable's ``.name`` if found, or ``None`` if there is no matching
    MLIL/HLIL variable (e.g. a callee-save register that was never surfaced
    as a named variable at the higher IL level).

    Parameters
    ----------
    fn : binaryninja.Function
        The BN ``Function`` to search.  Must be a real BN function (not a
        test fake) — ``fn.vars`` and ``fn.arch`` are accessed directly.
    reg_name : str
        The physical register name as reported in LLIL solved inputs, e.g.
        ``"x0"``, ``"rdi"``, ``"arg1"``.  Matched against the full-width
        register name of each ``RegisterVariableSourceType`` variable.
    stack_offset : int | None
        If provided (and ``reg_name`` is ``None`` or unmatched), also try
        to match a ``StackVariableSourceType`` variable whose ``.storage``
        equals ``stack_offset``.  The convention is that BN stores negative
        stack offsets for locals (e.g. ``-8``).

    Returns
    -------
    str | None
        The MLIL/HLIL variable name if a match is found, or ``None``.

    Notes
    -----
    BN ``Variable.source_type`` can be:

    * ``RegisterVariableSourceType`` — the variable lives in a physical
      register.  ``variable.storage`` is the BN ``arch.regs[name]``
      index (``Register.index``).  We look up the *full-width* register
      name via ``arch.get_reg_name(variable.storage)`` and compare it to
      the full-width form of ``reg_name`` (also via
      ``arch.regs[reg_name].full_width_reg``).
    * ``StackVariableSourceType`` — the variable lives at a stack offset.
      ``variable.storage`` is the byte offset from the stack frame base.
    * ``FlagVariableSourceType`` — flags; not mapped here.

    This is BN-less tolerant: if ``fn.vars``, ``fn.arch``, or the register
    info attributes are missing (e.g. in a test fake), the function returns
    ``None`` rather than raising.
    """
    # Import via the VariableSourceType enum — this is how the BN Python API
    # exposes source types in BN 5.x.  The names are *members* of the enum,
    # not top-level names.  We guard with try/except so this module stays
    # importable without BN (unit tests inject a stub or skip).
    try:
        from binaryninja import VariableSourceType  # type: ignore[import-not-found]
        _reg_src = VariableSourceType.RegisterVariableSourceType
        _stack_src = VariableSourceType.StackVariableSourceType
    except Exception:  # pragma: no cover - no BN in unit-test env
        return None

    arch = getattr(fn, "arch", None)
    if arch is None:
        return None

    # Resolve the full-width form of reg_name so we can compare apples to
    # apples: BN's variable.storage indexes the full-width register, not
    # the sub-register (e.g. ``w0`` on aarch64 → full-width ``x0``).
    full_width_name: Optional[str] = None
    if reg_name is not None:
        try:
            reg_info = arch.regs.get(reg_name)
            if reg_info is not None:
                full_width_name = reg_info.full_width_reg
            else:
                # Try it as-is (e.g. already a full-width name like "x0").
                full_width_name = reg_name
        except Exception:
            full_width_name = reg_name

    for var in getattr(fn, "vars", []):
        try:
            src_type = var.source_type
        except Exception:
            continue

        if src_type == _reg_src:
            if full_width_name is None:
                continue
            # variable.storage is the register INDEX (BN arch-specific integer),
            # not a name string.  Convert to a register name via arch.get_reg_name().
            try:
                stored_reg_name = arch.get_reg_name(var.storage)
            except Exception:
                continue
            # Compare full-width forms.
            try:
                stored_reg_info = arch.regs.get(stored_reg_name)
                stored_full = (
                    stored_reg_info.full_width_reg
                    if stored_reg_info is not None
                    else stored_reg_name
                )
            except Exception:
                stored_full = stored_reg_name
            if stored_full == full_width_name:
                return var.name

        elif src_type == _stack_src and stack_offset is not None:
            try:
                if var.storage == stack_offset:
                    return var.name
            except Exception:
                continue

    return None


def format_solved_inputs(
    fn: "Function",
    solved: dict,
) -> dict:
    """Return a copy of ``solved`` with LLIL register keys mapped to variable names.

    ``solved`` is a ``{reg_name: concrete_value}`` dict as produced by
    ``symbex_function`` when the caller extracts model values.  This function
    builds a new dict where each key is replaced by the MLIL/HLIL variable
    name (if a mapping exists) or left as-is.  Only register-sourced variables
    are mapped; stack-slot keys (e.g. ``"sp+8"``) are left unchanged.

    If two LLIL registers map to the same variable name (e.g. two sub-
    registers of the same full-width register), the last one wins.

    Example::

        solved = {"x0": 0x12, "x1": 0x34}
        readable = format_solved_inputs(fn, solved)
        # → {"arg1": 0x12, "arg2": 0x34}  (on aarch64 AArch64 convention)

    This is BN-less tolerant: when BN is not importable, returns a copy of
    ``solved`` unchanged.
    """
    result: dict = {}
    for reg_name, value in solved.items():
        mapped = map_llil_reg_to_variable(fn, reg_name)
        result[mapped if mapped is not None else reg_name] = value
    return result


__all__ = [
    "map_llil_reg_to_variable",
    "format_solved_inputs",
]
