"""Nearest-neighbor index seam for embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ragnar_analysis_framework.analyses.ml.embeddings import FunctionEmbedding


@runtime_checkable
class Index(Protocol):
    """Protocol for embedding indexes."""

    def add(self, embedding: "FunctionEmbedding") -> None:
        ...

    def query(
        self,
        target: "FunctionEmbedding",
        k: int = 5,
    ) -> list[tuple["FunctionEmbedding", float]]:
        ...


__all__ = ["Index"]
