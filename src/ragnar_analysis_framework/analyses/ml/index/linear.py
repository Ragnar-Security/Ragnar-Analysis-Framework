"""List-backed nearest-neighbor index for function embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field

from ragnar_analysis_framework.analyses.ml.embeddings import (
    FunctionEmbedding,
    cosine_similarity,
)
from ragnar_analysis_framework.registry import register


@register("index", "linear")
@dataclass
class LinearIndex:
    """Linear-scan cosine index preserving the Pipeline ordering."""

    items: list[FunctionEmbedding] = field(default_factory=list)

    def add(self, embedding: FunctionEmbedding) -> None:
        self.items.append(embedding)

    def query(
        self,
        target: FunctionEmbedding,
        k: int = 5,
    ) -> list[tuple[FunctionEmbedding, float]]:
        if not self.items or k <= 0:
            return []
        target_dim = len(target.vector)

        scored: list[tuple[FunctionEmbedding, float]] = []
        for emb in self.items:
            if target.is_same_source(emb):
                continue
            if len(emb.vector) != target_dim:
                continue
            sim = cosine_similarity(target.vector, emb.vector)
            scored.append((emb, sim))

        scored.sort(key=lambda item: (-item[1], item[0].binary, item[0].function_start))
        return scored[:k]


__all__ = ["LinearIndex"]
