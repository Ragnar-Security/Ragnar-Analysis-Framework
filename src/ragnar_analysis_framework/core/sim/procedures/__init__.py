"""core.sim.procedures — SimProcedure base and expanded libc models.

Public API::

    from ragnar_analysis_framework.core.sim.procedures import (
        SimProcedure,
        add_expanded_libc,
    )

All modules here are BN-less and import cleanly without ``binaryninja``.
``z3`` is lazy (needed only by the symbolic-fallback paths in the libc
procedures, not at import time).
"""

from __future__ import annotations

from ragnar_analysis_framework.core.sim.procedures.base import SimProcedure
from ragnar_analysis_framework.core.sim.procedures.libc import (
    SimAtoi,
    SimMemset,
    SimRead,
    SimScanf,
    SimStrcmp,
    SimStrncpy,
    SimStrncmp,
    SimStrcpy,
    SimWrite,
    add_expanded_libc,
)

__all__ = [
    # Base
    "SimProcedure",
    # Libc procedures
    "SimAtoi",
    "SimMemset",
    "SimRead",
    "SimScanf",
    "SimStrcmp",
    "SimStrncmp",
    "SimStrcpy",
    "SimStrncpy",
    "SimWrite",
    # Registry helper
    "add_expanded_libc",
]
