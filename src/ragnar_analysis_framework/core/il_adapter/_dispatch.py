"""Shared adapter / IL-function dispatch for the analyses layer.

The emulator and the symbex driver need the same dispatch, and the helper
is plain plumbing (not emulator-specific), so it lives in `core/il_adapter`
to be reused without dragging in `analyses/emulator`'s extra types
(`EmulatorResult` and friends).

The helper picks the right `ILAdapter[V]` and the right IL function off
a BN `Function` based on a requested `ILLevel`. It is **adapter-class
parametric**: pass the LLIL and MLIL adapter *classes* (or any
subclass / lookalike that takes the same `registry=` kwarg) and the
helper will pick the right one. This indirection lets symbex pass its
own per-class wrappers without re-implementing the dispatch.

All three IL levels (LLIL, MLIL, HLIL) are fully supported. Callers
pass `ILLevel.LLIL`, `ILLevel.MLIL`, or `ILLevel.HLIL` and receive
the matching adapter and IL function; unknown levels raise `ValueError`.

Test-fake fallback
------------------

Unit tests frequently pass an *already-IL-shaped* fake (a list of fake
instructions, or a small object that supports `__getitem__`) rather
than a real BN `Function`. To keep those tests ergonomic we fall back
to treating `function` itself as the IL function when the expected
`low_level_il` / `medium_level_il` / `high_level_il` attribute is
missing. Real BN `Function` objects always have these attributes, so
this fallback is a no-op for production use.
"""

from __future__ import annotations

from typing import Any, Optional, Type

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
from ragnar_analysis_framework.core.il_adapter.mlil import MLILAdapter
from ragnar_analysis_framework.core.procedures import ProcedureRegistry


def build_adapter_and_il(
    function: Any,
    il_level: ILLevel,
    registry: Optional[ProcedureRegistry] = None,
    *,
    llil_cls: Type[Any] = LLILAdapter,
    mlil_cls: Type[Any] = MLILAdapter,
    hlil_cls: Type[Any] = HLILAdapter,
) -> tuple[Any, Any]:
    """Pick the right adapter and IL-function source for `il_level`.

    Returns `(adapter, il_function)`.

    `registry` is forwarded to the adapter so callers can override the
    default procedure-summary set (e.g. to add custom summaries or to
    disable interception entirely with an empty `ProcedureRegistry()`).
    `None` means "use the adapter's default", i.e. `default_registry()`.

    `llil_cls` / `mlil_cls` / `hlil_cls` let callers swap in their own
    adapter subclasses while keeping the IL-function selection logic
    shared. All must take a `registry=` keyword argument.
    """
    if il_level is ILLevel.LLIL:
        il_function = getattr(function, "low_level_il", function)
        return llil_cls(registry=registry), il_function
    if il_level is ILLevel.MLIL:
        il_function = getattr(function, "medium_level_il", function)
        return mlil_cls(registry=registry), il_function
    if il_level is ILLevel.HLIL:
        il_function = getattr(function, "high_level_il", function)
        return hlil_cls(registry=registry), il_function
    raise ValueError(f"unknown IL level: {il_level!r}")


__all__ = ["build_adapter_and_il"]
