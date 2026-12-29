"""Uniform access to Binary Ninja's LLIL / MLIL / HLIL.

This module is deliberately minimal: an IL-level enum and helpers that pick the
right IL function off a BN `Function` and return a stable opcode identifier.
The full adapter abstraction (visitor protocol, opcode dispatch for the
Engine) lives in the other modules of this package.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from binaryninja import Function
    from binaryninja.highlevelil import HighLevelILFunction
    from binaryninja.lowlevelil import LowLevelILFunction
    from binaryninja.mediumlevelil import MediumLevelILFunction

    ILFunction = Union[LowLevelILFunction, MediumLevelILFunction, HighLevelILFunction]


class ILLevel(str, Enum):
    """Binary Ninja IL level."""

    LLIL = "llil"
    MLIL = "mlil"
    HLIL = "hlil"


def il_function_for(function: "Function", level: ILLevel) -> "ILFunction":
    """Return the IL function at the requested level for a BN `Function`."""
    if level is ILLevel.LLIL:
        return function.low_level_il
    if level is ILLevel.MLIL:
        return function.medium_level_il
    if level is ILLevel.HLIL:
        return function.high_level_il
    raise ValueError(f"unknown IL level: {level!r}")


def operation_name(instruction) -> str:
    """Return a stable string identifier for an instruction's opcode.

    BN's enum *values* can shift between releases; names are stable. Feature
    extraction buckets instructions by name so histograms remain comparable
    across BN versions.
    """
    return instruction.operation.name
