"""End-to-end ML orchestration: features -> embeddings -> NN index.

This module is the glue layer
that ties together what `analyses.ml.features` produces (per-function
`FunctionFeatures`) and what `analyses.ml.embeddings` produces
(per-function `FunctionEmbedding`), exposing an in-memory nearest-
neighbor index suitable for "find functions similar to this one"
queries.

This module deliberately does NOT train new models — it composes
existing pieces:

* `extract_binary_features(bv)` over a live BN `BinaryView` (or pre-
  extracted `FunctionFeatures`).
* `EmbeddingModel.embed_many(features)` to turn each `FunctionFeatures`
  into a `FunctionEmbedding`.
* A list-backed index plus a `cosine_similarity` k-NN scan for query.

JSONL is used for persistence rather than parquet because the embedding
index is intentionally small (one row per function, ~`dim` floats), and
JSONL keeps this layer free of the optional `pyarrow` dependency we
already lazy-import for parquet feature dumps in `headless/cli.py`.

Import-time policy: this module is importable without `binaryninja`,
`torch`, `numpy`, or `pyarrow`. The BN import in `process_binary`
happens through `extract_binary_features`, which itself defers BN
imports until call time. The CLI `index` subcommand reuses the same
lazy-import discipline as the existing `features` subcommand.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Callable, Iterable

from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest, UnidentifiedModelError
from ragnar_analysis_framework.analyses.ml.embeddings import (
    EmbeddingModel,
    FunctionEmbedding,
)
from ragnar_analysis_framework.analyses.ml.features import (
    FunctionFeatures,
    extract_binary_features,
)
from ragnar_analysis_framework.analyses.ml.index.linear import LinearIndex
from ragnar_analysis_framework.registry import resolve

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the per-module `_log_warn` helpers elsewhere in the package
    (see `analyses.ml.features._log_warn`, `headless._log_warn`). Keeps
    this module from taking a hard dependency on `binaryninja` for the
    common headless / CI path.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


_INDEX_FORMAT = "raf-embedding-index"
_INDEX_VERSION = 1


def _read_header(stream: IO[str]) -> FeatureManifest:
    try:
        header = json.loads(stream.readline())
    except json.JSONDecodeError as exc:
        raise ValueError("missing or malformed embedding index header; rebuild the index") from exc
    if not isinstance(header, dict) or header.get("format") != _INDEX_FORMAT:
        raise ValueError("missing embedding index header; rebuild the index")
    version = header.get("version")
    if type(version) is not int or version != _INDEX_VERSION:
        raise ValueError(
            f"unsupported embedding index header version {version!r}; rebuild the index"
        )
    try:
        return FeatureManifest.from_dict(header["manifest"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid embedding index header manifest: {exc}; rebuild the index") from exc


def _validate_row(embedding: FunctionEmbedding, dim: int) -> None:
    embedding.require_source_identity()
    if not isinstance(embedding.binary, str) or not isinstance(embedding.function_name, str):
        raise ValueError("binary and function_name must be strings")
    if len(embedding.vector) != dim:
        raise ValueError(f"vector dimension {len(embedding.vector)} does not match {dim}")
    try:
        valid = all(
            type(value) in (int, float) and math.isfinite(value) for value in embedding.vector
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("vector must contain only finite numbers")


def _read_rows(stream: IO[str], dim: int) -> list[FunctionEmbedding]:
    rows: list[FunctionEmbedding] = []
    for line_no, line in enumerate(stream, start=2):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("vector"), list):
                raise ValueError("expected an object with a vector list")
            vector = tuple(row.pop("vector"))
            embedding = FunctionEmbedding(vector=vector, **row)
            _validate_row(embedding, dim)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid embedding index row {line_no}: {exc}") from exc
        rows.append(embedding)
    return rows


@dataclass(init=False)
class Pipeline:
    """End-to-end pipeline: binaries -> features -> embeddings -> index.

    `model` is any object satisfying the `EmbeddingModel` protocol. The
    default is `FeatureHashEmbedding()` so the pipeline is usable out of
    the box without torch / sklearn / pretrained weights.

    `index` is the public list of `FunctionEmbedding`s in the pipeline.
    It is backed by `self._index_impl.items` — there is a single list
    object shared between the public property and the `LinearIndex`, so
    mutations (`.append`, slice assignment, full replacement via the
    setter) are immediately visible to both. Callers may inspect, reorder,
    or slice it. It is **not deduplicated** — calling `process_binary` on
    the same `bv` twice will append the embeddings twice. Deduplication,
    if needed, is the caller's responsibility. Source functions are identified
    by `(binary_sha256, function_rva)`, independent of path and load address.

    Constructor
    -----------
    ``Pipeline(model=None, dim=128, index=None)``

    ``index`` accepts an optional seed list of `FunctionEmbedding`s —
    useful when constructing a pipeline pre-loaded from a saved index or
    test fixture. When omitted, the index starts empty.  ``@dataclass``
    is used with ``init=False`` so that the ``index`` property (backed by
    ``_index_impl``) and the constructor kwarg of the same name coexist
    without the descriptor-collision that a plain ``InitVar`` field would
    cause.
    """

    model: EmbeddingModel
    dim: int
    _index_impl: LinearIndex = field(init=False, repr=False)
    _manifest: FeatureManifest | None = field(init=False, repr=False)

    def __init__(
        self,
        model: EmbeddingModel | None = None,
        dim: int = 128,
        index: list[FunctionEmbedding] | None = None,
    ) -> None:
        if model is None:
            model = resolve("model", "feature-hash")(dim=dim)
        self.model = model
        try:
            self._manifest = FeatureManifest.for_model(model)
        except UnidentifiedModelError:
            self._manifest = None
        self.dim = model.dim
        seed: list[FunctionEmbedding] = list(index) if index is not None else []
        self._index_impl = LinearIndex(seed)

    def _check_model(self) -> None:
        if self._manifest is not None:
            self._manifest.require_match(FeatureManifest.for_model(self.model))

    def _artifact_manifest(self) -> FeatureManifest:
        if self._manifest is None:
            raise UnidentifiedModelError("persisted embeddings require an explicit artifact_manifest()")
        self._check_model()
        return self._manifest

    # ---- index property ---------------------------------------------------

    @property
    def index(self) -> list[FunctionEmbedding]:
        """The live list of embeddings; mutations are visible to the index."""
        return self._index_impl.items

    @index.setter
    def index(self, value: list[FunctionEmbedding]) -> None:
        """Replace the backing list. The LinearIndex sees the new list."""
        self._index_impl.items = value

    # ---- ingestion --------------------------------------------------------

    def process_binary(self, bv: "BinaryView") -> list[FunctionEmbedding]:
        """Extract features from `bv`, embed each function, append to index.

        Per-function failures inside `extract_binary_features` are already
        isolated by that helper (see `analyses.ml.features`). A failure in
        the embedding step itself is also caught here so one pathological
        function can't kill the rest of the sweep.

        Returns just the embeddings produced by this call (not the full
        index) so callers can inspect or persist a single binary's worth
        of vectors without re-slicing the running index.
        """
        try:
            features = extract_binary_features(bv)
        except Exception as exc:
            _log_warn(f"pipelines: extract_binary_features raised: {exc}")
            return []
        return self.process_features(features)

    def process_features(
        self, features: Iterable[FunctionFeatures]
    ) -> list[FunctionEmbedding]:
        """Embed pre-extracted `features` and append to the index.

        Useful when features have already been computed (loaded from a
        parquet snapshot, generated by a fixture in tests, etc.) and we
        want to avoid re-walking BN. Per-function embedding failures are
        caught here so the loop is resilient to a single bad input.
        """
        self._check_model()
        produced: list[FunctionEmbedding] = []
        for feat in features:
            try:
                vec = self.model.embed_one(feat)
            except Exception as exc:
                _log_warn(
                    f"pipelines: embed_one failed for "
                    f"{getattr(feat, 'function_name', '<unknown>')}: {exc}"
                )
                continue
            emb = FunctionEmbedding.from_features(feat, vec)
            produced.append(emb)
            self._index_impl.add(emb)
        return produced

    # ---- query ------------------------------------------------------------

    def query(
        self,
        target: FunctionEmbedding,
        *,
        k: int = 5,
    ) -> list[tuple[FunctionEmbedding, float]]:
        """Return the top-`k` nearest neighbors of `target` by cosine similarity.

        Skips the target itself by source identity. For hand-built in-memory
        rows without a source identity, falls back to `(binary, function_start)`.
        Dimension-mismatched rows inserted directly into the in-memory list
        are skipped. Incompatible persisted artifacts are refused on load.

        Results are sorted by similarity descending. Ties are broken
        deterministically by `(binary, function_start)` so identical
        similarity scores still produce a stable ranking across runs.

        Returns `[]` when the index is empty or contains only the target
        itself.
        """
        self._check_model()
        return self._index_impl.query(target, k=k)

    def query_by_function(
        self,
        binary: str,
        function_start: int,
        *,
        k: int = 5,
    ) -> list[tuple[FunctionEmbedding, float]]:
        """Look up the embedding by `(binary, function_start)` and query its neighbors.

        Raises `KeyError` if no embedding in the index matches the key.
        Convenience wrapper around `query` for the common case where the
        caller knows the function's identity but doesn't have the
        embedding object handy (e.g. driven from a CLI / plugin UI).
        """
        for emb in self.index:
            if emb.binary == binary and emb.function_start == function_start:
                return self.query(emb, k=k)
        raise KeyError(
            f"Pipeline.query_by_function: no embedding for "
            f"(binary={binary!r}, function_start={function_start:#x})"
        )

    # ---- persistence ------------------------------------------------------

    def save_index(self, path: str | Path) -> None:
        """Write the versioned manifest header and one function per JSONL row."""
        manifest = self._artifact_manifest()
        for embedding in self.index:
            _validate_row(embedding, manifest.dim)

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            header = {
                "format": _INDEX_FORMAT,
                "version": _INDEX_VERSION,
                "manifest": manifest.to_dict(),
            }
            print(json.dumps(header, sort_keys=True), file=stream)
            for embedding in self.index:
                row = {
                    "binary": embedding.binary,
                    "function_name": embedding.function_name,
                    "function_start": embedding.function_start,
                    "binary_sha256": embedding.binary_sha256,
                    "function_rva": embedding.function_rva,
                    "vector": embedding.vector,
                }
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)

    def load_index(self, path: str | Path) -> None:
        """Replace the index only if the complete artifact matches the active model."""
        manifest = self._artifact_manifest()
        with Path(path).open(encoding="utf-8") as stream:
            manifest.require_match(_read_header(stream))
            self.index = _read_rows(stream, manifest.dim)

    @classmethod
    def from_index(
        cls,
        path: str | Path,
        *,
        model_factory: Callable[[int], EmbeddingModel],
    ) -> Pipeline:
        """Load using an explicit model factory parameterized by the recorded dimension."""
        with Path(path).open(encoding="utf-8") as stream:
            manifest = _read_header(stream)
            pipeline = cls(model=model_factory(manifest.dim))
            pipeline._artifact_manifest().require_match(manifest)
            pipeline.index = _read_rows(stream, manifest.dim)
        return pipeline


__all__ = ["Pipeline"]
