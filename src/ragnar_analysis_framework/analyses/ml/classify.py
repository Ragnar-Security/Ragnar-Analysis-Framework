"""Supervised function/binary classification over static feature vectors.

This module adds a *classification* capability to the framework's ML layer,
sitting next to the existing similarity/embedding path. Where
`embeddings.py` answers "which functions look alike?", this answers "what
*kind* of function/binary is this?" — given a labeled training set.

Two real backends are provided behind one `Classifier` interface:

* `SklearnClassifier` — wraps a configurable scikit-learn estimator
  (`random_forest`, `svm`, `logreg`, `gradient_boosting`). Its joblib
  payload requires trusted-local opt-in because it uses pickle.
* `TorchMLPClassifier` — a small feed-forward MLP
  (`Linear → ReLU → Dropout → … → num_classes`) trained with cross-entropy
  + Adam, with input standardization and a softmax `predict_proba`.
  The payload contains tensors and primitive config, loaded with `weights_only=True`.

Both use a versioned JSON manifest inside the artifact, readable without
loading a model. Metadata checks compatibility; they do not establish trust.

Input contract
--------------
Both backends consume the SAME thing the rest of the ML layer produces: a
2-D float array `X` of shape ``(n_samples, n_features)`` whose rows are the
fixed-length vectors emitted by an embedder (e.g.
`FeatureHashEmbedding.embed_one`, which already L2-normalizes) or by
`dataset.build_from_functions`. `y` is a parallel list of string labels.
We do NOT reinvent feature extraction — the feature → vector path in
`features.py` / `embeddings.py` is the single source of truth.

Honest scoping
--------------
The features feeding these classifiers are *static*: IL-opcode histograms
(LLIL/MLIL/HLIL) plus CFG metrics (node/edge counts, cyclomatic
complexity, callee/string-ref counts). That signal is good for classic ML
classification — compiler/optimization-level ID, coarse function-role
buckets, library-vs-user code, simple malware-family triage on a labeled
corpus — but it is NOT state-of-the-art learned binary similarity (no
instruction-sequence or graph-neural model here). Accuracy depends entirely
on how separable your labeled corpus is in this feature space. The bundled
synthetic dataset (`dataset.synthetic`) exists to exercise and demonstrate
the *pipeline*, not to stand in for a real corpus.

Import-time policy
------------------
This module imports cleanly WITHOUT the `ml` extra (no top-level `sklearn`
/ `torch` / `numpy`). Those are imported lazily inside the backend that
needs them, and a missing extra raises a clear "install the `ml` extra"
`ImportError` only when a backend is actually constructed or used. So
`import ragnar_analysis_framework.analyses.ml.classify` always works; bare-CI
tests gate the real backends with `importorskip`.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Callable,
    Literal,
    Protocol,
    Sequence,
    runtime_checkable,
)
from zipfile import BadZipFile, ZipFile

from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np


# ---------------------------------------------------------------------------
# Shared lazy-import helpers (clear "install the ml extra" errors)
# ---------------------------------------------------------------------------

_INSTALL_HINT = (
    "Install with `pip install ragnar-analysis-framework[ml]` "
    "(or `uv sync --extra ml`)."
)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            f"This classifier requires the `ml` optional dependency (numpy). {_INSTALL_HINT}"
        ) from exc
    return np


def _import_sklearn() -> Any:
    try:
        import sklearn  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            f"SklearnClassifier requires the `ml` optional dependency (scikit-learn). {_INSTALL_HINT}"
        ) from exc
    return sklearn


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            f"TorchMLPClassifier requires the `ml` optional dependency (torch). {_INSTALL_HINT}"
        ) from exc
    return torch


def _as_float_2d(X: Any) -> "np.ndarray":
    """Coerce `X` to a contiguous 2-D float64 ndarray, validating shape.

    Accepts anything array-like (list-of-lists, tuple-of-tuples, ndarray).
    A 1-D input is rejected with a clear message rather than silently
    treated as a single feature column — callers nearly always mean a
    single *sample* and that ambiguity is worth surfacing.

    float64 (not float32) is the default here so sklearn's iterative
    solvers (e.g. LogisticRegression's line search) don't overflow on
    large-magnitude features. The torch backend re-casts to float32
    explicitly when it builds tensors, so it pays no penalty for this.
    """
    np = _import_numpy()
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"X must be a 2-D array (n_samples, n_features); got shape {arr.shape}. "
            "For a single sample, pass [[...]] not [...]"
        )
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# Classifier interface
# ---------------------------------------------------------------------------

ClassifierLevel = Literal["function", "binary", "synthetic", "matrix"]
CorpusLevel = Literal["function", "binary"]


@dataclass(frozen=True)
class ClassifierInput:
    """The producer, level, and final width of classifier input rows."""

    level: ClassifierLevel
    features: FeatureManifest | None
    width: int

    def __post_init__(self) -> None:
        if self.level not in ("function", "binary", "synthetic", "matrix"):
            raise ValueError(f"unknown classifier input level {self.level!r}")
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("classifier input width must be a positive integer")
        if self.level == "matrix":
            if self.features is not None:
                raise ValueError("unidentified training matrices cannot claim feature metadata")
            return
        if not isinstance(self.features, FeatureManifest):
            raise ValueError("classifier input requires a feature manifest")
        expected_width = self.features.dim * (3 if self.level == "binary" else 1)
        self.require_width(expected_width)

    @classmethod
    def corpus(cls, level: CorpusLevel, features: FeatureManifest) -> "ClassifierInput":
        return cls(level, features, features.dim * (3 if level == "binary" else 1))

    @classmethod
    def synthetic(cls, width: int, seed: int) -> "ClassifierInput":
        features = FeatureManifest(
            feature_schema="gaussian-clusters-v1",
            representation="vector",
            preprocessing="none",
            model="synthetic-gaussian",
            model_version="1",
            seed=seed,
            dim=width,
        )
        return cls("synthetic", features, width)

    def require_width(self, width: int) -> None:
        if self.width != width:
            raise ValueError(f"classifier input width mismatch: {self.width} vs {width}")

    def require_match(self, other: "ClassifierInput") -> None:
        if self.level != other.level:
            raise ValueError(
                f"classifier input level mismatch: model expects {self.level!r}, "
                f"got {other.level!r}"
            )
        if self.features is not None and other.features is not None:
            self.features.require_match(other.features)
        self.require_width(other.width)

    @property
    def layout(self) -> str:
        return "mean-max-std-v1" if self.level == "binary" else "flat-v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "features": None if self.features is None else self.features.to_dict(),
            "width": self.width,
            "layout": self.layout,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ClassifierInput":
        if not isinstance(data, dict) or set(data) != {"level", "features", "width", "layout"}:
            raise ValueError("missing or unexpected classifier input metadata; retrain the classifier")
        features = data["features"]
        if features is not None and not isinstance(features, dict):
            raise ValueError("invalid classifier feature manifest")
        obj = cls(
            data["level"],
            None if features is None else FeatureManifest.from_dict(features),
            data["width"],
        )
        if data["layout"] != obj.layout:
            raise ValueError("classifier input layout is incompatible; retrain the classifier")
        return obj


@dataclass(frozen=True)
class TrainingSource:
    """The binary digest and, for function rows, its live-base-relative start."""

    binary_sha256: str
    function_rva: int | None = None

    def __post_init__(self) -> None:
        digest = self.binary_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("invalid classifier training source SHA-256")
        if self.function_rva is not None and (
            type(self.function_rva) is not int or self.function_rva < 0
        ):
            raise ValueError("invalid classifier training source function RVA")

    def to_dict(self) -> dict[str, str | int | None]:
        return {"binary_sha256": self.binary_sha256, "function_rva": self.function_rva}


_ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class ClassifierMetadata:
    """Compatibility metadata and row identities from the training partition."""

    backend: str
    backend_version: str
    input_spec: ClassifierInput
    classes: tuple[str, ...]
    training_sources: tuple[TrainingSource, ...]

    def __post_init__(self) -> None:
        if self.backend not in available_backends():
            raise ValueError(f"unknown classifier backend {self.backend!r}")
        if not isinstance(self.backend_version, str) or not self.backend_version:
            raise ValueError("missing classifier backend version; retrain the classifier")
        if (
            not self.classes
            or any(not isinstance(label, str) for label in self.classes)
            or tuple(sorted(set(self.classes))) != self.classes
        ):
            raise ValueError("invalid classifier class labels")
        level = self.input_spec.level
        if level in ("function", "binary"):
            if not self.training_sources or any(
                (source.function_rva is not None) != (level == "function")
                for source in self.training_sources
            ):
                raise ValueError(f"classifier training sources do not match {level!r} level")
        elif self.training_sources:
            raise ValueError(f"unexpected classifier training sources for {level!r} level")

    def _encode(self) -> bytes:
        return json.dumps(
            {
                "version": _ARTIFACT_VERSION,
                "backend": self.backend,
                "backend_version": self.backend_version,
                "input": self.input_spec.to_dict(),
                "classes": list(self.classes),
                "training_sources": [source.to_dict() for source in self.training_sources],
            },
            sort_keys=True,
        ).encode("utf-8")

    @classmethod
    def _decode(cls, raw: bytes) -> "ClassifierMetadata":
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or type(data.get("version")) is not int
            or data["version"] != _ARTIFACT_VERSION
        ):
            raise ValueError("unsupported classifier artifact version; retrain the classifier")
        labels, sources = data.get("classes"), data.get("training_sources")
        if not isinstance(labels, list) or not isinstance(sources, list):
            raise ValueError("missing classifier compatibility metadata; retrain the classifier")
        if any(not isinstance(source, dict) for source in sources):
            raise ValueError("invalid classifier training source")
        return cls(
            backend=data.get("backend"),
            backend_version=data.get("backend_version"),
            input_spec=ClassifierInput.from_dict(data.get("input")),
            classes=tuple(labels),
            training_sources=tuple(
                TrainingSource(source.get("binary_sha256"), source.get("function_rva"))
                for source in sources
            ),
        )


def _training_metadata(
    X: "np.ndarray",
    y: Sequence[str],
    input_spec: ClassifierInput | None,
    sources: Sequence[TrainingSource],
    *,
    backend: str,
    backend_version: str,
) -> ClassifierMetadata:
    if len(y) != X.shape[0]:
        raise ValueError(f"fit: X has {X.shape[0]} rows but y has {len(y)} labels")
    if sources and len(sources) != X.shape[0]:
        raise ValueError("classifier training sources must match the training row count")
    width = int(X.shape[1])
    spec = input_spec if input_spec is not None else ClassifierInput("matrix", None, width)
    spec.require_width(width)
    return ClassifierMetadata(backend, backend_version, spec, tuple(sorted(set(y))), tuple(sources))


def _classifier_matrix(
    X: Any, metadata: ClassifierMetadata | None, input_spec: ClassifierInput | None
) -> "np.ndarray":
    if metadata is None:
        raise RuntimeError("classifier: call fit() before predict()")
    if input_spec is None:
        if metadata.input_spec.level != "matrix":
            raise ValueError("prediction requires a compatible classifier input spec")
    else:
        metadata.input_spec.require_match(input_spec)
    matrix = _as_float_2d(X)
    metadata.input_spec.require_width(int(matrix.shape[1]))
    return matrix


def _save_classifier(
    path: Any,
    metadata: ClassifierMetadata | None,
    write_payload: Callable[[BinaryIO, str], None],
) -> None:
    if metadata is None:
        raise RuntimeError("classifier: call fit() before save()")
    raw = metadata._encode()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as temporary:
        candidate = Path(temporary.name)
    try:
        # Both serializers expect file semantics (including tell), not a zip writer.
        with TemporaryFile(dir=out.parent) as payload, ZipFile(candidate, "w") as archive:
            write_payload(payload, sha256(raw).hexdigest())
            payload.seek(0)
            archive.writestr("manifest.json", raw)
            with archive.open("model", "w", force_zip64=True) as model:
                copyfileobj(payload, model)
        candidate.replace(out)
    finally:
        candidate.unlink(missing_ok=True)


def _read_manifest(archive: ZipFile) -> tuple[ClassifierMetadata, str]:
    members = archive.namelist()
    if "manifest.json" not in members:
        raise ValueError("classifier compatibility metadata missing; retrain the classifier")
    if sorted(members) != ["manifest.json", "model"]:
        raise ValueError("invalid classifier bundle members")
    raw = archive.read("manifest.json")
    return ClassifierMetadata._decode(raw), sha256(raw).hexdigest()


def _open_classifier(path: Any) -> ZipFile:
    try:
        return ZipFile(path)
    except BadZipFile as exc:
        raise ValueError(
            "not a versioned classifier artifact; retrain legacy classifier bundles"
        ) from exc


def read_classifier_metadata(path: Any) -> ClassifierMetadata:
    """Read compatibility metadata without importing or deserializing a backend."""
    with _open_classifier(path) as archive:
        metadata, _ = _read_manifest(archive)
        return metadata


def _validate_payload(bundle: Any, manifest_sha256: str) -> None:
    if not isinstance(bundle, dict) or bundle.get("manifest_sha256") != manifest_sha256:
        raise ValueError("classifier metadata does not match its model payload")


class ClassifierTrustError(ValueError):
    """The caller has not consented to load a pickle-based classifier."""


@runtime_checkable
class Classifier(Protocol):
    """Common contract for supervised function/binary classifiers.

    `X` is a 2-D float array ``(n_samples, n_features)``; `y` is a parallel
    sequence of string labels. After `fit`, `classes_` holds the sorted
    unique labels. `predict_proba` returns a ``(n_samples, n_classes)``
    array whose columns align with `classes_`.

    Without an `input_spec`, training rows are opaque matrix input. Corpus
    and synthetic inputs require a matching live spec at prediction time.
    """

    classes_: list[str]
    metadata: ClassifierMetadata | None

    def fit(
        self,
        X: Any,
        y: Sequence[str],
        *,
        input_spec: ClassifierInput | None = None,
        training_sources: Sequence[TrainingSource] = (),
    ) -> "Classifier":
        ...

    def predict(self, X: Any, *, input_spec: ClassifierInput | None = None) -> list[str]:
        ...

    def predict_proba(self, X: Any, *, input_spec: ClassifierInput | None = None) -> Any:
        ...

    def score(
        self, X: Any, y: Sequence[str], *, input_spec: ClassifierInput | None = None
    ) -> float:
        ...

    def save(self, path: Any) -> None:
        ...


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Plain accuracy = fraction of exact label matches.

    Kept dependency-free (pure Python) so `score` doesn't need numpy just
    to count matches, and so the eval harness can reuse it.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"accuracy_score: length mismatch ({len(y_true)} vs {len(y_pred)})"
        )
    if not y_true:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


# ---------------------------------------------------------------------------
# scikit-learn backend
# ---------------------------------------------------------------------------

# Estimator name → (module path, class name, default kwargs). Kept as data so
# adding an estimator is a one-line edit and the supported set is greppable.
_SKLEARN_ESTIMATORS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "random_forest": (
        "sklearn.ensemble",
        "RandomForestClassifier",
        {"n_estimators": 200, "random_state": 0},
    ),
    "svm": (
        "sklearn.svm",
        "SVC",
        # probability=True so predict_proba works (Platt scaling); slower to
        # fit but the framework's classifier contract promises proba output.
        {"probability": True, "random_state": 0},
    ),
    "logreg": (
        "sklearn.linear_model",
        "LogisticRegression",
        {"max_iter": 1000, "random_state": 0},
    ),
    "gradient_boosting": (
        "sklearn.ensemble",
        "GradientBoostingClassifier",
        {"random_state": 0},
    ),
}


def sklearn_estimators() -> list[str]:
    """Return the supported sklearn estimator names (for CLI help / discovery)."""
    return sorted(_SKLEARN_ESTIMATORS)


class SklearnClassifier:
    """Classifier backed by a named scikit-learn estimator.

    Parameters
    ----------
    estimator:
        One of `sklearn_estimators()` — ``random_forest`` (default),
        ``svm``, ``logreg``, ``gradient_boosting``.
    **kwargs:
        Forwarded to the underlying sklearn estimator constructor, merged
        over the sensible defaults in `_SKLEARN_ESTIMATORS` (caller kwargs
        win). E.g. ``SklearnClassifier("random_forest", n_estimators=50)``.

    The sklearn estimator already tracks `classes_`; we mirror it as a
    plain `list[str]` on this wrapper for a backend-agnostic public surface.
    Constructing the wrapper imports sklearn eagerly so a missing `ml` extra
    fails fast at construction with a clear message.
    """

    backend = "sklearn"

    def __init__(self, estimator: str = "random_forest", **kwargs: Any) -> None:
        if estimator not in _SKLEARN_ESTIMATORS:
            raise ValueError(
                f"unknown sklearn estimator {estimator!r}; "
                f"choose one of {sklearn_estimators()}"
            )
        _import_sklearn()  # fail fast if the extra is absent
        self.estimator_name = estimator
        self._estimator = self._build_estimator(estimator, kwargs)
        self.classes_: list[str] = []
        self.metadata: ClassifierMetadata | None = None

    @staticmethod
    def _estimator_type(name: str) -> Any:
        module_path, class_name, _ = _SKLEARN_ESTIMATORS[name]
        return getattr(importlib.import_module(module_path), class_name)

    @classmethod
    def _build_estimator(cls, name: str, overrides: dict[str, Any]) -> Any:
        _, _, defaults = _SKLEARN_ESTIMATORS[name]
        return cls._estimator_type(name)(**{**defaults, **overrides})

    def fit(
        self, X: Any, y: Sequence[str], *, input_spec: ClassifierInput | None = None,
        training_sources: Sequence[TrainingSource] = (),
    ) -> "SklearnClassifier":
        import warnings

        X = _as_float_2d(X)
        y = list(y)
        metadata = _training_metadata(
            X, y, input_spec, training_sources,
            backend=self.estimator_name, backend_version=_import_sklearn().__version__,
        )
        self.metadata = None
        # Suppress a benign upstream RuntimeWarning ("divide by zero / invalid
        # value encountered in matmul") that numpy >=2.2 emits from inside
        # LogisticRegression's L-BFGS line search. It does not affect
        # convergence or the fitted model — it's numerical noise in a transient
        # intermediate — and would otherwise pollute CLI/test output. Scoped to
        # the fit call so genuine warnings elsewhere still surface.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*encountered in matmul.*",
                category=RuntimeWarning,
            )
            self._estimator.fit(X, y)
        # sklearn stores classes_ as an ndarray of the label dtype; normalize
        # to plain Python strings for a stable, JSON-friendly public surface.
        self.classes_ = [str(c) for c in self._estimator.classes_]
        self.metadata = metadata
        return self

    def predict(self, X: Any, *, input_spec: ClassifierInput | None = None) -> list[str]:
        matrix = _classifier_matrix(X, self.metadata, input_spec)
        return [str(c) for c in self._estimator.predict(matrix)]

    def predict_proba(self, X: Any, *, input_spec: ClassifierInput | None = None) -> Any:
        matrix = _classifier_matrix(X, self.metadata, input_spec)
        return self._estimator.predict_proba(matrix)

    def score(
        self, X: Any, y: Sequence[str], *, input_spec: ClassifierInput | None = None
    ) -> float:
        return accuracy_score(list(y), self.predict(X, input_spec=input_spec))

    def save(self, path: Any) -> None:
        """Save a versioned artifact with a trusted-local-only joblib payload."""
        import joblib  # type: ignore[import-not-found]

        def write_payload(payload: BinaryIO, manifest_sha256: str) -> None:
            joblib.dump(
                {"estimator": self._estimator, "manifest_sha256": manifest_sha256}, payload
            )

        _save_classifier(path, self.metadata, write_payload)

    @classmethod
    def load(cls, path: Any, *, trust_local: bool = False) -> "SklearnClassifier":
        """Load a local artifact only after the caller accepts the pickle trust boundary."""
        obj = _load_classifier(path, trust_local=trust_local, family="sklearn")
        assert isinstance(obj, cls)
        return obj

    @classmethod
    def _load_payload(
        cls, payload: BinaryIO, metadata: ClassifierMetadata, manifest_sha256: str
    ) -> "SklearnClassifier":
        import joblib  # type: ignore[import-not-found]

        bundle = joblib.load(payload)
        _validate_payload(bundle, manifest_sha256)
        estimator = bundle.get("estimator")
        if type(estimator) is not cls._estimator_type(metadata.backend):
            raise ValueError("classifier estimator does not match the recorded backend")
        if getattr(estimator, "n_features_in_", None) != metadata.input_spec.width:
            raise ValueError("classifier estimator width does not match its metadata")
        if tuple(str(label) for label in getattr(estimator, "classes_", ())) != metadata.classes:
            raise ValueError("classifier estimator classes do not match its metadata")
        obj = cls.__new__(cls)
        obj.estimator_name = metadata.backend
        obj._estimator = estimator
        obj.classes_ = list(metadata.classes)
        obj.metadata = metadata
        return obj


# ---------------------------------------------------------------------------
# torch MLP backend
# ---------------------------------------------------------------------------


class TorchMLPClassifier:
    """A small feed-forward MLP classifier over fixed-length feature vectors.

    Architecture: ``Linear(in, h0) → ReLU → Dropout → Linear(h0, h1) → … →
    Linear(h_last, num_classes)`` (one hidden block per entry in
    `hidden_sizes`). Trained with cross-entropy + Adam. Inputs are
    standardized (zero mean / unit variance per feature, statistics learned
    on the training set in `fit`). `predict_proba` applies softmax to the
    logits.

    Parameters
    ----------
    hidden_sizes:
        Widths of the hidden layers (default ``(64, 32)`` → two hidden
        blocks).
    epochs, lr, dropout, batch_size, weight_decay:
        Standard training knobs.
    seed:
        Seeds torch RNG before weight init / training so results are
        reproducible (important for the test that asserts above-chance
        accuracy).
    device:
        ``"cpu"`` (default) or ``"cuda"``. Auto-falls back to CPU if the
        requested device is unavailable.

    The label↔index mapping is learned in `fit` (sorted unique labels →
    contiguous indices). `classes_` exposes the index→label list.
    Constructing the classifier imports torch eagerly so a missing `ml`
    extra fails fast with a clear message.
    """

    backend = "torch_mlp"

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (64, 32),
        epochs: int = 200,
        lr: float = 1e-3,
        dropout: float = 0.1,
        batch_size: int = 32,
        weight_decay: float = 0.0,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        _import_torch()  # fail fast if the extra is absent
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.dropout = float(dropout)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = device
        self.classes_: list[str] = []
        self.n_features_: int | None = None
        self.metadata: ClassifierMetadata | None = None
        # Learned standardization stats + the torch module are populated in fit.
        self._mean: Any = None
        self._std: Any = None
        self._module: Any = None

    # ---- model construction ----------------------------------------------

    def _resolve_device(self, torch: Any) -> Any:
        if self.device == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(self.device)

    def _build_module(self, torch: Any, n_features: int, n_classes: int) -> Any:
        nn = torch.nn
        layers: list[Any] = []
        in_dim = n_features
        for h in self.hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))
        return nn.Sequential(*layers)

    # ---- standardization --------------------------------------------------

    def _standardize_fit(self, np: Any, X: "np.ndarray") -> "np.ndarray":
        """Learn per-feature mean/std on the training set and apply it.

        A small epsilon floor on std avoids division-by-zero on constant
        features (which the synthetic data and L2-normalized embeddings can
        both produce).
        """
        self._mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        self._std = std
        return (X - self._mean) / self._std

    def _standardize_apply(self, X: "np.ndarray") -> "np.ndarray":
        return (X - self._mean) / self._std

    # ---- training ---------------------------------------------------------

    def fit(
        self, X: Any, y: Sequence[str], *, input_spec: ClassifierInput | None = None,
        training_sources: Sequence[TrainingSource] = (),
    ) -> "TorchMLPClassifier":
        torch = _import_torch()
        np = _import_numpy()

        X = _as_float_2d(X)
        y = list(y)
        metadata = _training_metadata(
            X, y, input_spec, training_sources,
            backend=self.backend, backend_version=str(torch.__version__),
        )
        self.metadata = None

        torch.manual_seed(self.seed)

        # Label ↔ index mapping: sorted unique labels → contiguous indices.
        self.classes_ = sorted(set(y))
        # Reject degenerate single-class training: a 1-output model would
        # "predict" the lone class with 100% accuracy and silently mis-teach
        # (sklearn rejects this too).  A real labelled corpus needs ≥2 classes.
        if len(self.classes_) < 2:
            raise ValueError(
                f"need at least 2 classes to train; got {self.classes_!r}. "
                "Check your labels — a single-class set trains a useless model."
            )
        label_to_idx = {label: i for i, label in enumerate(self.classes_)}
        y_idx = np.asarray([label_to_idx[label] for label in y], dtype=np.int64)

        self.n_features_ = int(X.shape[1])
        X_std = self._standardize_fit(np, X)

        device = self._resolve_device(torch)
        self._module = self._build_module(
            torch, self.n_features_, len(self.classes_)
        ).to(device)

        # nn.Linear weights are float32 by default; cast inputs to match
        # (X_std is float64 since _as_float_2d standardized on float64).
        X_t = torch.from_numpy(
            np.ascontiguousarray(X_std, dtype=np.float32)
        ).to(device)
        y_t = torch.from_numpy(y_idx).to(device)

        optimizer = torch.optim.Adam(
            self._module.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.CrossEntropyLoss()

        n = X_t.shape[0]
        batch_size = max(1, min(self.batch_size, n))
        generator = torch.Generator(device="cpu").manual_seed(self.seed)

        self._module.train()
        for _epoch in range(self.epochs):
            # Shuffle indices each epoch for SGD; deterministic via the seeded
            # generator so the above-chance-accuracy test is reproducible.
            perm = torch.randperm(n, generator=generator).to(device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                logits = self._module(X_t[idx])
                loss = loss_fn(logits, y_t[idx])
                loss.backward()
                optimizer.step()

        self._module.eval()
        self.metadata = metadata
        return self

    # ---- inference --------------------------------------------------------

    def _logits(self, X: Any, input_spec: ClassifierInput | None) -> "np.ndarray":
        X = _classifier_matrix(X, self.metadata, input_spec)
        torch = _import_torch()
        np = _import_numpy()
        X_std = self._standardize_apply(X)
        device = self._resolve_device(torch)
        X_t = torch.from_numpy(np.ascontiguousarray(X_std, dtype=np.float32)).to(device)
        self._module.eval()
        with torch.no_grad():
            logits = self._module(X_t)
        return logits.detach().cpu().numpy()

    def predict_proba(self, X: Any, *, input_spec: ClassifierInput | None = None) -> Any:
        torch = _import_torch()
        logits = self._logits(X, input_spec)
        probs = torch.softmax(torch.from_numpy(logits), dim=1)
        return probs.numpy()

    def predict(self, X: Any, *, input_spec: ClassifierInput | None = None) -> list[str]:
        logits = self._logits(X, input_spec)
        idx = logits.argmax(axis=1)
        return [self.classes_[int(i)] for i in idx]

    def score(
        self, X: Any, y: Sequence[str], *, input_spec: ClassifierInput | None = None
    ) -> float:
        return accuracy_score(list(y), self.predict(X, input_spec=input_spec))

    # ---- persistence ------------------------------------------------------

    def save(self, path: Any) -> None:
        """Save a versioned artifact with a tensor-only Torch payload."""
        torch = _import_torch()

        def write_payload(payload: BinaryIO, manifest_sha256: str) -> None:
            torch.save(
                {
                    "manifest_sha256": manifest_sha256,
                    "state_dict": self._module.state_dict(),
                    "mean": torch.from_numpy(self._mean),
                    "std": torch.from_numpy(self._std),
                    "config": {
                        "hidden_sizes": list(self.hidden_sizes),
                        "epochs": self.epochs,
                        "lr": self.lr,
                        "dropout": self.dropout,
                        "batch_size": self.batch_size,
                        "weight_decay": self.weight_decay,
                        "seed": self.seed,
                    },
                },
                payload,
            )

        _save_classifier(path, self.metadata, write_payload)

    @classmethod
    def load(cls, path: Any, device: str = "cpu") -> "TorchMLPClassifier":
        obj = _load_classifier(path, device=device, family="torch")
        assert isinstance(obj, cls)
        return obj

    @classmethod
    def _load_payload(
        cls, payload: BinaryIO, metadata: ClassifierMetadata, manifest_sha256: str, device: str
    ) -> "TorchMLPClassifier":
        torch = _import_torch()
        bundle = torch.load(payload, map_location="cpu", weights_only=True)
        _validate_payload(bundle, manifest_sha256)
        cfg = bundle["config"]
        obj = cls(
            hidden_sizes=cfg["hidden_sizes"],
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            dropout=cfg["dropout"],
            batch_size=cfg["batch_size"],
            weight_decay=cfg["weight_decay"],
            seed=cfg["seed"],
            device=device,
        )
        obj.classes_ = list(metadata.classes)
        width = metadata.input_spec.width
        obj.n_features_ = width
        obj._mean, obj._std = bundle.get("mean"), bundle.get("std")
        if any(
            not isinstance(stats, torch.Tensor)
            or tuple(stats.shape) != (width,)
            or stats.dtype != torch.float64
            or not stats.isfinite().all().item()
            for stats in (obj._mean, obj._std)
        ) or not (obj._std > 0).all().item():
            raise ValueError("classifier standardization statistics do not match the input width")
        obj._mean = obj._mean.numpy()
        obj._std = obj._std.numpy()
        module = obj._build_module(torch, width, len(obj.classes_))
        module.load_state_dict(bundle["state_dict"])
        # Honour the requested device: _logits() moves inputs to the resolved
        # device, so the module must live there too (else a CUDA load mismatches
        # CPU weights at inference).  _resolve_device falls back to CPU when the
        # requested device is unavailable.
        module.to(obj._resolve_device(torch))
        module.eval()
        obj._module = module
        obj.metadata = metadata
        return obj


# ---------------------------------------------------------------------------
# Backend factory (registry-style discovery without forcing eager imports)
# ---------------------------------------------------------------------------

# Backend name → constructor. `random_forest`/`svm`/`logreg`/`gradient_boosting`
# all map to SklearnClassifier with the matching estimator; `torch_mlp` maps to
# the torch backend. This keeps the CLI `--backend` flag flat and discoverable.
_BACKENDS: dict[str, Any] = {
    "torch_mlp": TorchMLPClassifier,
}


def available_backends() -> list[str]:
    """Return all classifier backend names usable from the CLI/`make_classifier`."""
    return sorted(set(_SKLEARN_ESTIMATORS) | set(_BACKENDS))


def make_classifier(backend: str, **kwargs: Any) -> Classifier:
    """Construct a classifier by backend name.

    `backend` is one of `available_backends()`: a sklearn estimator name
    (`random_forest`, `svm`, `logreg`, `gradient_boosting`) or `torch_mlp`.
    Extra kwargs are forwarded to the backend constructor.
    """
    if backend in _SKLEARN_ESTIMATORS:
        return SklearnClassifier(estimator=backend, **kwargs)
    if backend == "torch_mlp":
        return TorchMLPClassifier(**kwargs)
    raise ValueError(
        f"unknown classifier backend {backend!r}; "
        f"choose one of {available_backends()}"
    )


def _load_classifier(
    path: Any,
    *,
    trust_local: bool = False,
    device: str = "cpu",
    expected_input: ClassifierInput | None = None,
    family: str | None = None,
) -> SklearnClassifier | TorchMLPClassifier:
    with _open_classifier(path) as archive:
        metadata, manifest_sha256 = _read_manifest(archive)
        if expected_input is not None:
            metadata.input_spec.require_match(expected_input)
        is_sklearn = metadata.backend in _SKLEARN_ESTIMATORS
        if family is not None and family != ("sklearn" if is_sklearn else "torch"):
            raise ValueError(f"classifier backend {metadata.backend!r} is not from {family}")
        if is_sklearn and trust_local is not True:
            raise ClassifierTrustError(
                "scikit-learn artifacts use pickle and are trusted-local only; "
                "load only when you trust the source"
            )
        version = str((_import_sklearn() if is_sklearn else _import_torch()).__version__)
        if metadata.backend_version != version:
            raise ValueError(
                f"classifier backend version mismatch: model needs {metadata.backend_version}, "
                f"installed {version}; use the matching version or retrain"
            )
        with archive.open("model") as payload:
            if is_sklearn:
                return SklearnClassifier._load_payload(payload, metadata, manifest_sha256)
            return TorchMLPClassifier._load_payload(payload, metadata, manifest_sha256, device)


def load_classifier(
    path: Any, *, trust_local: bool = False, expected_input: ClassifierInput | None = None
) -> Classifier:
    """Load the backend named in the JSON manifest. Joblib requires explicit local trust.

    Opt-in authorizes unpickling, which can execute arbitrary code. Compatibility
    metadata is not a signature or assurance that an artifact can be trusted.
    Old artifacts without metadata must be retrained.
    """
    return _load_classifier(path, trust_local=trust_local, expected_input=expected_input)


__all__ = [
    "Classifier",
    "ClassifierInput",
    "ClassifierMetadata",
    "ClassifierTrustError",
    "SklearnClassifier",
    "TorchMLPClassifier",
    "TrainingSource",
    "accuracy_score",
    "available_backends",
    "load_classifier",
    "make_classifier",
    "read_classifier_metadata",
    "sklearn_estimators",
]
