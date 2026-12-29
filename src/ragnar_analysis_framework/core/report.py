"""Detached report metadata captured from a live IL instruction cursor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


def caller_function_address(function: Any) -> int | None:
    """Return the native start of the function containing the current IL."""
    try:
        source = getattr(function, "source_function", None)
        start = getattr(function if source is None else source, "start", None)
    except Exception:  # Optional metadata may fail on an unavailable BN handle.
        return None
    return start if isinstance(start, int) else None


def machine_address(instruction: Any) -> int | None:
    """Return the instruction's native address, not a target or IL index."""
    try:
        address = getattr(instruction, "address", None)
    except Exception:  # Optional metadata may fail on an unavailable BN handle.
        return None
    return address if isinstance(address, int) else None


@dataclass(frozen=True)
class InstructionDiagnostic:
    """Why execution stopped before the instruction at this cursor."""

    code: Literal["cancelled", "budget_cutoff"]
    message: str
    instruction_index: int
    caller_function_address: int | None
    machine_address: int | None

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "code": self.code,
            "message": self.message,
            "instruction_index": self.instruction_index,
            "caller_function_address": self.caller_function_address,
            "machine_address": self.machine_address,
        }
