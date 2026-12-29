"""Unit tests for ML platform interface seams."""

from __future__ import annotations

from collections.abc import Iterator

import pytest


def test_representation_protocol():
    from ragnar_analysis_framework.analyses.ml.representations.base import (
        Representation,
        VectorRep,
    )

    class V:
        name = "v"
        kind = "vector"

        def encode(self, function, il_level):
            return VectorRep(values=(1.0,))

    assert isinstance(V(), Representation)
    assert VectorRep(values=(1.0,)).values == (1.0,)


def test_dataset_interface_torch_lazy():
    from ragnar_analysis_framework.analyses.ml.datasets.base import Dataset, Example
    from ragnar_analysis_framework.analyses.ml.representations.base import VectorRep

    class D(Dataset):
        representation = "vector"

        def __iter__(self) -> Iterator[Example]:
            yield Example(rep=VectorRep(values=(1.0,)), label=None, pair_key=None)

        def splits(self):
            return (self, self, self)

    d = D()
    [ex] = list(d)
    assert ex.rep.values == (1.0,)
    # The lazy guard raises ImportError("...ml extra...") only when torch is
    # ABSENT.  When the `ml` extra is installed (torch present), that path
    # isn't exercisable — skip the assertion rather than assert a false premise.
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError, match="ml"):
            d.to_torch()
    else:
        pytest.skip("torch installed (ml extra); lazy-absent ImportError path not exercisable")


def test_model_protocol_compatible_with_embedding_model():
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.models.base import Model

    emb = FeatureHashEmbedding(dim=8)
    assert isinstance(emb, Model)


def test_index_protocol():
    from ragnar_analysis_framework.analyses.ml.embeddings import FunctionEmbedding
    from ragnar_analysis_framework.analyses.ml.index.base import Index

    class IdxImpl:
        def __init__(self):
            self.items = []

        def add(self, embedding):
            self.items.append(embedding)

        def query(self, vector, k):
            return []

    idx = IdxImpl()
    assert isinstance(idx, Index)
    idx.add(FunctionEmbedding(binary="b", function_name="f", function_start=1, vector=(1.0,)))
    assert len(idx.items) == 1
