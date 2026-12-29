"""Core abstractions: generic State, pluggable Domain, IL-agnostic Engine.

The Engine is an IL-agnostic worklist driver that
runs over a `State[V]` parameterized by a value `Domain[V]`. Swap the
domain to change semantics (concrete emulation, taint, symbolic, ...).
IL adapters plug into this Engine.
"""

from ragnar_analysis_framework.core.engine import Engine, ILAdapter, StepResult
from ragnar_analysis_framework.core.state import CallFrame, State

__all__ = ["Engine", "ILAdapter", "StepResult", "State", "CallFrame"]
