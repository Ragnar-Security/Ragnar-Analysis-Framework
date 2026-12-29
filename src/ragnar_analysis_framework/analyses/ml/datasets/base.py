"""Dataset seam for ML examples."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator

from ragnar_analysis_framework.analyses.ml.representations.base import RepObject


@dataclass(frozen=True)
class Example:
    """One represented training/evaluation example."""

    rep: RepObject
    label: str | None
    pair_key: str | None


class Dataset(ABC):
    """Iterable dataset of represented examples."""

    representation: str

    @abstractmethod
    def __iter__(self) -> Iterator[Example]:
        ...

    @abstractmethod
    def splits(self) -> tuple["Dataset", "Dataset", "Dataset"]:
        ...

    def to_torch(self) -> Any:
        try:
            import torch  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Dataset.to_torch requires the `ml` optional dependency. "
                "Install with `pip install ragnar-analysis-framework[ml]` "
                "(or `uv sync --extra ml`)."
            ) from exc
        return list(self)


__all__ = ["Dataset", "Example"]
