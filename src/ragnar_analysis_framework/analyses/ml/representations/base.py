"""Representation seam for ML model inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class VectorRep:
    """Flat numeric representation for one function."""

    values: tuple[float, ...]
    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class SequenceRep:
    """Token sequence representation placeholder."""

    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphRep:
    """Graph representation placeholder."""

    nodes: tuple[Any, ...] = ()
    edges: tuple[tuple[int, int], ...] = ()


RepObject = VectorRep | SequenceRep | GraphRep


@runtime_checkable
class Representation(Protocol):
    """Protocol for turning a function into a model input object."""

    name: str
    kind: str

    def encode(self, function: Any, il_level: Any) -> RepObject:
        ...


__all__ = ["GraphRep", "RepObject", "Representation", "SequenceRep", "VectorRep"]
