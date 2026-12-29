"""Index interfaces and implementations."""

from __future__ import annotations

from ragnar_analysis_framework.analyses.ml.index.base import Index
from ragnar_analysis_framework.analyses.ml.index.linear import LinearIndex

__all__ = ["Index", "LinearIndex"]
