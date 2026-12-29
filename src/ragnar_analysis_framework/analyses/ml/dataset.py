"""Labeled datasets for supervised classification.

Companion to `classify.py`. Provides:

* `LabeledDataset` — a thin container holding a 2-D feature matrix `X`, a
  parallel label list `y`, and optional per-row metadata (binary path,
  function start). Knows how to `train_test_split`.
* `build_from_functions(bv, functions, label_fn, embedder)` — the *real*
  path: turn a list of BN `Function`s into vectors via the existing
  `FeatureHashEmbedding` (or a manifest-backed `EmbeddingModel`), labeling
  each with a caller-supplied `label_fn`.
* `synthetic(...)` — the *demo/test* path: deterministic, clustered,
  linearly-ish-separable vectors per class, so the whole train→eval
  pipeline runs end-to-end with NO binary corpus. Honest: this is
  synthetic data to exercise the pipeline, not real program features.
* `binary_vector(bv, embedder)` — aggregate a binary's per-function
  vectors (mean-pool + a few simple stats) into a single fixed-length
  binary-level vector, so a whole binary can be classified too.

Import-time policy: importable WITHOUT the `ml` extra and WITHOUT
`binaryninja`. numpy is imported lazily (only `synthetic`,
`train_test_split`, and the array coercions need it); BN is touched only
at function-walk time via the embedder, which itself defers BN imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
from ragnar_analysis_framework.analyses.ml.classify import (
    ClassifierInput,
    TrainingSource,
    _import_numpy,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

    from binaryninja import BinaryView, Function

    from ragnar_analysis_framework.analyses.ml.embeddings import EmbeddingModel


# ---------------------------------------------------------------------------
# Labeled dataset container
# ---------------------------------------------------------------------------


@dataclass
class LabeledDataset:
    """A feature matrix `X` + label list `y` + optional per-row metadata.

    `X` is a list of equal-length float tuples (one per sample); `y` is the
    parallel list of string labels. For real corpora, `metadata` records
    each row's binary digest and, for function rows, its RVA. `input_spec`
    describes how the rows were produced.

    The matrix is held as Python tuples (not an ndarray) so the dataset is
    importable/constructible without numpy; `as_array()` materializes it on
    demand. This mirrors the rest of the ML layer, where vectors are
    `tuple[float, ...]` until a numeric backend needs an array.
    """

    X: list[tuple[float, ...]] = field(default_factory=list)
    y: list[str] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)
    input_spec: ClassifierInput | None = None

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y):
            raise ValueError(
                f"LabeledDataset: X has {len(self.X)} rows but y has "
                f"{len(self.y)} labels"
            )
        if self.metadata and len(self.metadata) != len(self.X):
            raise ValueError(
                f"LabeledDataset: metadata has {len(self.metadata)} rows but "
                f"X has {len(self.X)}"
            )

        if self.input_spec is not None:
            for row in self.X:
                self.input_spec.require_width(len(row))

    @property
    def training_sources(self) -> tuple[TrainingSource, ...]:
        if self.input_spec is None or self.input_spec.level not in ("function", "binary"):
            return ()
        return tuple(
            TrainingSource(row["binary_sha256"], row.get("function_rva"))
            for row in self.metadata
        )

    def __len__(self) -> int:
        return len(self.X)

    @property
    def classes(self) -> list[str]:
        """Sorted unique labels present in `y`."""
        return sorted(set(self.y))

    @property
    def n_features(self) -> int:
        """Width of the feature vectors (0 for an empty dataset)."""
        return len(self.X[0]) if self.X else 0

    def as_array(self) -> "np.ndarray":
        """Materialize `X` as a 2-D float32 ndarray (requires the `ml` extra)."""
        np = _import_numpy()
        return np.asarray(self.X, dtype=np.float32)

    def train_test_split(
        self, test_size: float = 0.25, seed: int = 0
    ) -> tuple["LabeledDataset", "LabeledDataset"]:
        """Stratified-ish split into (train, test) datasets.

        Splits *per class* so every label is represented in both halves
        whenever a class has at least two samples — important for small
        synthetic/teaching corpora where a naive random split can leave a
        class entirely out of the test set (which would break macro-F1 and
        confusion-matrix reporting). Shuffling is seeded for reproducibility.

        `test_size` is the fraction of each class routed to the test set
        (clamped to leave at least one sample in train when a class has ≥2).
        """
        if not 0.0 < test_size < 1.0:
            raise ValueError(f"test_size must be in (0, 1); got {test_size}")
        np = _import_numpy()
        rng = np.random.default_rng(seed)

        # Group row indices by label so we can split each class independently.
        by_label: dict[str, list[int]] = {}
        for i, label in enumerate(self.y):
            by_label.setdefault(label, []).append(i)

        train_idx: list[int] = []
        test_idx: list[int] = []
        for label in sorted(by_label):
            idx = by_label[label]
            rng.shuffle(idx)
            n = len(idx)
            n_test = int(round(n * test_size))
            # Keep at least one in each side when the class has ≥2 samples.
            if n >= 2:
                n_test = max(1, min(n_test, n - 1))
            test_idx.extend(idx[:n_test])
            train_idx.extend(idx[n_test:])

        return self._subset(train_idx), self._subset(test_idx)

    def _subset(self, indices: Sequence[int]) -> "LabeledDataset":
        meta = (
            [self.metadata[i] for i in indices] if self.metadata else []
        )
        return LabeledDataset(
            X=[self.X[i] for i in indices],
            y=[self.y[i] for i in indices],
            metadata=meta,
            input_spec=self.input_spec,
        )


# ---------------------------------------------------------------------------
# Real path: build a dataset from BN functions
# ---------------------------------------------------------------------------


def build_from_functions(
    bv: "BinaryView",
    functions: Iterable["Function"],
    label_fn: Callable[["Function"], str],
    embedder: "EmbeddingModel | None" = None,
) -> LabeledDataset:
    """Build a `LabeledDataset` from BN `functions` using the existing embedder.

    For each function: extract `FunctionFeatures` (via the existing
    `extract_function_features`), embed to a fixed-length vector via
    `embedder` (default `FeatureHashEmbedding()`), and label via
    `label_fn(function)`. Functions whose `label_fn` returns a falsy value
    (empty string / None) are skipped — a convenient way to drop "unknown"
    functions from a labeled corpus.

    Pass functions from ``bv``. The binary is hashed once, and each source
    function is also identified by its RVA relative to this live view.

    Reuses the framework's feature → vector path end-to-end; it does NOT
    re-implement feature extraction.
    """
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.features import (
        extract_function_features,
    )
    from ragnar_analysis_framework.core.identity import binary_sha256

    if embedder is None:
        embedder = FeatureHashEmbedding()
    input_spec = ClassifierInput.corpus("function", FeatureManifest.for_model(embedder))

    X: list[tuple[float, ...]] = []
    y: list[str] = []
    metadata: list[dict[str, Any]] = []
    source: tuple[str, int] | None = None

    for function in functions:
        label = label_fn(function)
        if not label:
            continue
        if source is None:
            source = (binary_sha256(bv), bv.image_base)
        feats = extract_function_features(function, source=source)
        vector = embedder.embed_one(feats)
        X.append(vector)
        y.append(str(label))
        metadata.append(
            {
                "binary": feats.binary,
                "function_name": feats.function_name,
                "binary_sha256": source[0],
                "function_start": feats.function_start,
                "function_rva": feats.function_start - source[1],
            }
        )

    return LabeledDataset(X=X, y=y, metadata=metadata, input_spec=input_spec)


# ---------------------------------------------------------------------------
# Binary-level aggregation
# ---------------------------------------------------------------------------


def binary_vector(
    bv: "BinaryView",
    embedder: "EmbeddingModel | None" = None,
    *,
    source: tuple[str, int] | None = None,
) -> tuple[float, ...]:
    """Aggregate a binary's per-function vectors into one binary-level vector.

    Embeds every function in `bv` with `embedder` (default
    `FeatureHashEmbedding()`), then summarizes the resulting matrix into a
    single fixed-length vector by concatenating three simple per-dimension
    statistics: **mean**, **max**, and **standard deviation** across
    functions. The result has length ``3 * embedder_dim``.

    Mean-pooling captures the binary's "average function shape"; adding
    max + std cheaply preserves a little distributional signal (does the
    binary contain any unusually opcode-heavy function? how varied are its
    functions?) that a pure mean would wash out. This is a deliberately
    simple, honest aggregation — good enough to classify whole binaries on
    coarse properties, not a learned set-pooling model.

    An empty binary (no functions) yields an all-zero vector of the correct
    length so downstream array stacking never ragged-fails.
    """
    np = _import_numpy()
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.features import extract_binary_features

    if embedder is None:
        embedder = FeatureHashEmbedding()

    dim = int(getattr(embedder, "dim", 0)) or 0
    feats = extract_binary_features(bv, source=source)
    vectors = [embedder.embed_one(f) for f in feats]

    if not vectors:
        # Fall back to embedder.dim for the zero vector width; if the embedder
        # doesn't expose dim, we can't know the width, so raise.
        if dim <= 0:
            raise ValueError(
                "binary_vector: binary has no functions and embedder exposes "
                "no `dim` to size the zero vector"
            )
        return tuple([0.0] * (3 * dim))

    mat = np.asarray(vectors, dtype=np.float64)
    pooled = np.concatenate(
        [mat.mean(axis=0), mat.max(axis=0), mat.std(axis=0)]
    )
    return tuple(float(x) for x in pooled)


# ---------------------------------------------------------------------------
# Synthetic path: deterministic clustered data for demos/tests
# ---------------------------------------------------------------------------


def synthetic(
    n_per_class: int = 60,
    n_classes: int = 3,
    n_features: int = 16,
    seed: int = 0,
    spread: float = 0.6,
) -> LabeledDataset:
    """Build a deterministic, clustered, (mostly) separable labeled dataset.

    Each class is a Gaussian blob around a distinct random center in
    `n_features`-dimensional space; `spread` controls the per-class
    standard deviation (smaller ⇒ more separable). Labels are ``"class_0"``
    … ``"class_{n_classes-1}"``. Fully seeded ⇒ identical output across
    runs (the above-chance-accuracy tests rely on this).

    HONEST: this is synthetic data, NOT real program features. It exists to
    exercise and demonstrate the classification *pipeline* (train → eval →
    persist → predict) without needing a labeled binary corpus. Accuracy on
    it says nothing about accuracy on real binaries.
    """
    if n_per_class <= 0 or n_classes <= 1 or n_features <= 0:
        raise ValueError(
            "synthetic: need n_per_class>0, n_classes>1, n_features>0; got "
            f"n_per_class={n_per_class}, n_classes={n_classes}, "
            f"n_features={n_features}"
        )
    np = _import_numpy()
    rng = np.random.default_rng(seed)

    # Class centers spread across the space; scale by 3 so blobs (std≈spread)
    # are well-separated by default. Centers are reproducible via the rng.
    centers = rng.normal(loc=0.0, scale=3.0, size=(n_classes, n_features))

    X: list[tuple[float, ...]] = []
    y: list[str] = []
    for c in range(n_classes):
        blob = rng.normal(
            loc=centers[c], scale=spread, size=(n_per_class, n_features)
        )
        for row in blob:
            X.append(tuple(float(v) for v in row))
            y.append(f"class_{c}")

    return LabeledDataset(
        X=X, y=y, input_spec=ClassifierInput.synthetic(n_features, seed)
    )


__all__ = [
    "LabeledDataset",
    "binary_vector",
    "build_from_functions",
    "synthetic",
]
