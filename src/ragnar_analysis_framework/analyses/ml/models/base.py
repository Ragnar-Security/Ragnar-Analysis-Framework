"""Model seam compatible with existing embedders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Protocol, runtime_checkable

from ragnar_analysis_framework.analyses.ml.embeddings import FunctionEmbedding

if TYPE_CHECKING:
    from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures


@runtime_checkable
class Model(Protocol):
    """Inference model protocol, a superset of EmbeddingModel."""

    name: str
    dim: int
    representation: str

    def embed_one(self, features: "FunctionFeatures") -> tuple[float, ...]:
        ...

    def embed_many(self, features: Iterable["FunctionFeatures"]) -> list[FunctionEmbedding]:
        ...


__all__ = ["Model"]
