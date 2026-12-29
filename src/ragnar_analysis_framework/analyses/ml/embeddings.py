"""Function-embedding model wrappers for similarity search.

This module defines the API contract for function embedders (the
`EmbeddingModel` Protocol and the `FunctionEmbedding` record) plus two
concrete implementations:

* `FeatureHashEmbedding` — a deterministic, dependency-free
  feature-hashing baseline. Hashes each `(key, value)` pair from a
  `FunctionFeatures` record (CFG scalars + per-IL opcode histograms)
  into a fixed-dimensional bin, then L2-normalizes. Good enough to drive
  end-to-end similarity search and downstream ML pipeline tests without
  pulling in torch / sklearn / pyarrow.
* `TorchEmbedding` — a thin wrapper that lazy-loads `torch` and runs an
  externally-supplied model. The wrapper exists so the API doesn't shift
  when we wire in a real Asm2Vec / SAFE / small-transformer model later;
  for now, with no model supplied, embedding raises `NotImplementedError`
  pointing callers at the feature-hashing baseline.

Helper:

* `cosine_similarity(a, b)` — pure-Python dot product. Vectors produced
  by the embedders in this module are L2-normalized, so cosine
  similarity reduces to a plain dot product and stays in `[-1, 1]`.

Import-time policy: this module is importable without `torch`,
`numpy`, `pyarrow`, or `binaryninja` installed. `torch` is imported
lazily inside `TorchEmbedding` methods only; `FunctionFeatures` is
imported under `TYPE_CHECKING` because the public surface only
type-references it and we want unit tests of the API to construct fakes
without dragging in the BN-touching import chain.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional, Protocol, runtime_checkable

from ragnar_analysis_framework.analyses.ml.representations.base import VectorRep
from ragnar_analysis_framework.analyses.ml.representations.vector import VectorRepresentation
from ragnar_analysis_framework.registry import register

if TYPE_CHECKING:
    from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FunctionEmbedding:
    """Immutable embedding record for one function.

    `vector` is a `tuple[float, ...]` (rather than a list / ndarray) so the
    record is hashable and equality-comparable. Equal inputs produce equal
    records across runs, which means stable test snapshots and stable
    nearest-neighbor rankings.
    """

    binary: str
    function_name: str
    function_start: int
    vector: tuple[float, ...]
    binary_sha256: str | None = None
    function_rva: int | None = None

    @classmethod
    def from_features(
        cls,
        features: "FunctionFeatures",
        vector: tuple[float, ...],
    ) -> FunctionEmbedding:
        """Preserve the address and identity of the input features."""
        return cls(
            binary=features.binary,
            function_name=features.function_name,
            function_start=features.function_start,
            vector=vector,
            binary_sha256=features.binary_sha256,
            function_rva=features.function_rva,
        )

    def require_source_identity(self) -> None:
        """Reject an absent or malformed raw image digest or relative address."""
        if (
            not isinstance(self.binary_sha256, str)
            or not _SHA256_HEX.fullmatch(self.binary_sha256)
            or type(self.function_rva) is not int
            or type(self.function_start) is not int
            or not 0 <= self.function_rva <= self.function_start < 1 << 64
        ):
            raise ValueError(
                f"{self.function_name!r}: source identity requires binary_sha256 and function_rva"
            )

    def is_same_source(self, other: FunctionEmbedding) -> bool:
        """Match by digest/RVA, or by path/VA for unidentified in-memory rows only."""
        if self.binary_sha256 is not None and self.function_rva is not None:
            return (
                self.binary_sha256 == other.binary_sha256
                and self.function_rva == other.function_rva
            )
        return (
            (other.binary_sha256 is None or other.function_rva is None)
            and self.binary == other.binary
            and self.function_start == other.function_start
        )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingModel(Protocol):
    """Stateless embedder contract.

    Implementations are expected to be deterministic over their input —
    calling `embed_one` twice with the same `FunctionFeatures` should
    return the same vector. Implementations are NOT expected to be
    thread-safe; callers that want parallelism should construct one
    embedder per worker.

    To use a non-baseline model in a pipeline, provide `artifact_manifest()`
    returning a `FeatureManifest` that identifies its preprocessing and weights.
    """

    name: str
    dim: int

    def embed_one(self, features: "FunctionFeatures") -> tuple[float, ...]:
        ...

    def embed_many(
        self, features: Iterable["FunctionFeatures"]
    ) -> list[FunctionEmbedding]:
        ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bin(key: str, dim: int, seed: int) -> int:
    """Hash `key` into `[0, dim)` using blake2b for cross-run stability.

    blake2b is used (vs Python's builtin `hash`) because Python randomizes
    `hash(str)` per process — that would defeat the "embeddings are
    deterministic across runs" property the rest of the pipeline relies
    on. blake2b is fast, in stdlib, and good enough for the
    feature-hashing trick (we don't need cryptographic strength here,
    just reproducible diffusion).
    """
    h = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") % dim


def _l2_normalize(vec: list[float]) -> tuple[float, ...]:
    """Return `vec / ||vec||_2` as a tuple. Zero vectors are returned as-is.

    Returning a tuple makes the result hashable; returning the zero vector
    unchanged on a degenerate input keeps the function total — callers
    can still meaningfully `cosine_similarity` against it (the result
    will be 0).
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return tuple(vec)
    return tuple(x / norm for x in vec)


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine similarity of two vectors.

    For L2-normalized inputs this reduces to a dot product; we keep the
    full formulation (divide by the product of norms) so the helper is
    correct even if a caller hands us an un-normalized vector. The
    result is clamped into `[-1, 1]` to absorb floating-point drift that
    could otherwise push exactly-parallel normalized vectors to `1 + eps`.
    """
    if len(a) != len(b):
        raise ValueError(
            f"cosine_similarity: dim mismatch ({len(a)} vs {len(b)})"
        )
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = dot / (na * nb)
    # Clamp away tiny floating-point overshoot from normalized inputs.
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


# ---------------------------------------------------------------------------
# Feature-hashing baseline
# ---------------------------------------------------------------------------


# Scalar fields on `FunctionFeatures` that should contribute to the embedding.
# Kept as a module-level constant so the binning is deterministic across
# imports — adding/removing entries changes the embedding shape, which is
# fine, but order shouldn't depend on dict iteration.
_SCALAR_FIELDS: tuple[str, ...] = (
    "cfg_nodes",
    "cfg_edges",
    "cyclomatic_complexity",
    "callee_count",
    "string_ref_count",
)


# Per-histogram namespacing: each opcode key is prefixed with the IL level
# before hashing so `LLIL_ADD` and `MLIL_ADD` don't collide into the same bin.
# The prefix is also why downstream "two functions with overlapping op
# histograms have similar vectors" works: the prefix is the same across all
# inputs, so equal op names hash to the same bin.
_HISTOGRAM_FIELDS: tuple[tuple[str, str], ...] = (
    ("llil_op_histogram", "llil"),
    ("mlil_op_histogram", "mlil"),
    ("hlil_op_histogram", "hlil"),
)


@register("model", "feature-hash")
class FeatureHashEmbedding:
    """Deterministic feature-hashing embedder.

    Algorithm:

    1. Allocate `dim` zero bins.
    2. For each scalar field (CFG/cyclomatic/callees/strings) add the
       numeric value into the bin selected by `hash(field_name)`.
    3. For each `(opcode_name, count)` in each IL histogram (walked in
       sorted key order for determinism), add `count` into the bin
       selected by `hash("<level>:<opcode_name>")`.
    4. L2-normalize.

    Two functions with overlapping IL-op profiles end up with overlapping
    non-zero bins → high cosine similarity. Two unrelated functions
    rarely collide on the same bins → low similarity.

    No randomness, no time-dependent state — embedding `features` twice
    yields byte-identical vectors. The `seed` parameter shifts the hash
    so callers running an A/B experiment on bin-collision behavior can
    do so without code changes.
    """

    name = "feature-hash"
    representation = "vector"

    def __init__(self, dim: int = 128, seed: int = 0x42) -> None:
        if dim <= 0:
            raise ValueError(f"FeatureHashEmbedding: dim must be > 0, got {dim}")
        self.dim = dim
        self.seed = seed

    def embed_one(self, features: "FunctionFeatures | VectorRep") -> tuple[float, ...]:
        bins = [0.0] * self.dim
        rep = features if isinstance(features, VectorRep) else VectorRepresentation().encode(features, None)

        for key, value in zip(rep.keys, rep.values):
            idx = _bin(key, self.dim, self.seed)
            bins[idx] += float(value)

        return _l2_normalize(bins)

    def embed_many(
        self, features: Iterable["FunctionFeatures"]
    ) -> list[FunctionEmbedding]:
        return [
            FunctionEmbedding.from_features(feat, self.embed_one(feat))
            for feat in features
        ]


# ---------------------------------------------------------------------------
# Torch-backed wrapper (scaffold; no pretrained weights shipped)
# ---------------------------------------------------------------------------


class TorchEmbedding:
    """Torch-backed embedder wrapping a caller-supplied model.

    Wraps rather than trains — the caller passes a `model` object whose
    `__call__` (or `.forward()`) maps a feature representation to a
    fixed-dim float tensor. The wrapper handles torch import and tensor
    materialization; the *content* of the embedding is the caller's
    responsibility.

    Right now no real pretrained model is shipped with the framework
    (training and weight distribution are deliberately out of scope), so
    calling `embed_one` without a `model` raises
    `NotImplementedError` directing the caller at `FeatureHashEmbedding`.
    If you have a trained model, pass it via `model=` and the
    wrapper will run it.
    """

    name = "torch"
    representation = "vector"

    def __init__(self, model: Optional[Any] = None, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError(f"TorchEmbedding: dim must be > 0, got {dim}")
        self.dim = dim
        self._model = model
        # Validate torch is importable now (rather than at embed time) so
        # callers learn about a missing `ml` extra immediately when they
        # construct the embedder. We don't store the module — methods
        # import it lazily so we never hold a stale reference if torch is
        # reloaded.
        try:
            self._import_torch()
        except ImportError:
            # Only raise if the caller actually intends to use torch
            # (i.e. supplied a model). A `None` model is a scaffold — we
            # let the user construct it but raise on first use.
            if model is not None:
                raise

    @staticmethod
    def _import_torch() -> Any:
        """Lazy-import torch, with a clear error pointing at the extra."""
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "TorchEmbedding requires the `ml` optional dependency. "
                "Install with `pip install ragnar-analysis-framework[ml]` "
                "(or `uv sync --extra ml`)."
            ) from exc
        return torch

    def embed_one(self, features: "FunctionFeatures") -> tuple[float, ...]:
        if self._model is None:
            raise NotImplementedError(
                "TorchEmbedding has no model bound. The framework does not yet "
                "ship a pretrained function-embedding model — use "
                "`FeatureHashEmbedding` for the current baseline, or pass a "
                "torch model via `TorchEmbedding(model=...)` once one is "
                "available."
            )
        torch = self._import_torch()
        # The model-call shape is intentionally minimal: hand it the raw
        # features object and trust the wrapped model to know how to
        # featurize. For a real model, this is where preprocessing
        # (tokenization, opcode embedding lookup, etc.) goes.
        with torch.no_grad():
            out = self._model(features)
        # Accept either a torch tensor or anything iterable of floats.
        if hasattr(out, "detach"):
            out = out.detach().cpu().tolist()
        vec = [float(x) for x in out]
        if len(vec) != self.dim:
            raise ValueError(
                f"TorchEmbedding: model returned dim={len(vec)}, expected {self.dim}"
            )
        return tuple(vec)

    def embed_many(
        self, features: Iterable["FunctionFeatures"]
    ) -> list[FunctionEmbedding]:
        return [
            FunctionEmbedding.from_features(feat, self.embed_one(feat))
            for feat in features
        ]


__all__ = [
    "EmbeddingModel",
    "FunctionEmbedding",
    "FeatureHashEmbedding",
    "TorchEmbedding",
    "cosine_similarity",
]
