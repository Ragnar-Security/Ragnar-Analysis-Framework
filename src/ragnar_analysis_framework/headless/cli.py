"""Command-line entry point for the headless framework.

Subcommands:

* ``features`` — walk one or more binaries and emit a per-function
  feature record (see `analyses.ml.features.FunctionFeatures`) as
  JSON-lines or parquet.
* ``index`` — walk one or more binaries, extract features, embed each
  function, and (optionally) persist the nearest-neighbor index to
  disk as versioned JSONL (see `analyses.ml.pipelines.Pipeline`).
* ``classify`` — train / evaluate a supervised function-or-binary
  classifier over the static feature vectors (see
  `analyses.ml.classify`). Supports a BN-free ``--synthetic`` path for
  an end-to-end demo and a ``--corpus``/``--labels`` path for a real
  labeled corpus. Requires the ``ml`` extra.
* ``emulate`` — run the concrete emulator over one function.
* ``taint`` — observe explicitly configured source labels and calls.
* ``symbex`` — replay one explicit function input in concrete LLIL.
* ``analysis`` — list or run registered function analyses.

The argparse structure uses a subparsers object so adding more is easy.

Usage::

    python -m ragnar_analysis_framework features <path-or-glob>... \
        [--output OUT] [--format jsonl|parquet]

    python -m ragnar_analysis_framework index <path-or-glob>... \
        [--save PATH] [--dim N] [--seed N]

    python -m ragnar_analysis_framework classify train --synthetic \
        --backend random_forest|torch_mlp [--model-out PATH]

    python -m ragnar_analysis_framework classify train \
        --corpus <path-or-glob>... --labels labels.json \
        --backend random_forest [--level function|binary] [--model-out PATH]

    python -m ragnar_analysis_framework classify eval \
        --model PATH --synthetic --trust-local-model

    python -m ragnar_analysis_framework symbex BINARY \
        --request FILE [--json]

    python -m ragnar_analysis_framework analysis list [--json]
    python -m ragnar_analysis_framework analysis run NAME BINARY \
        --function NAME_OR_HEX [--json]

Per-binary failures (file missing, BN refuses to load, extraction
raises) are logged and skipped; the run exits non-zero only when *no*
binary produced output, so CI can detect "found nothing".
"""

from __future__ import annotations

import argparse
import glob as glob_module
import json
import sys
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.analyses.ml.classify import ClassifierInput
    from ragnar_analysis_framework.analyses.ml.dataset import LabeledDataset
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Kept module-local so the CLI never hard-imports `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:
        print(msg, file=sys.stderr)


def _resolve_model(name: str | None, dim: int, seed: int | None = None):
    """Resolve and construct an embedding model by registry name."""
    import ragnar_analysis_framework.analyses.ml.embeddings  # noqa: F401
    from ragnar_analysis_framework.registry import resolve

    name = name or "feature-hash"
    factory = resolve("model", name)
    if seed is not None:
        if name != "feature-hash":
            raise ValueError("--seed is supported only by the feature-hash model")
        return factory(dim=dim, seed=seed)
    return factory(dim=dim)


# ---------------------------------------------------------------------------
# Argparse plumbing
# ---------------------------------------------------------------------------


def _build_classify_parser(subparsers: Any) -> None:
    """Add the `classify` subcommand (train / eval) to `subparsers`.

    `classify` trains and evaluates a supervised function/binary classifier
    over the framework's static feature vectors (IL-opcode histograms + CFG
    metrics). Two paths:

    * ``--synthetic`` — the demoable, BN-free path: generate a deterministic
      separable synthetic dataset, train, and report eval metrics. No binary
      corpus needed; exercises the whole pipeline end-to-end.
    * ``--corpus`` + ``--labels`` — the real path: a labels JSON maps binary
      paths (or ``binary::function`` keys) to labels; features are extracted
      and embedded via the existing feature-hash embedder.

    Honest scope: static features are good for classic-ML classification
    (compiler/opt-level, coarse roles, simple family triage on a labeled
    corpus), NOT learned binary similarity. See `analyses.ml.classify`.
    """
    from ragnar_analysis_framework.analyses.ml.classify import available_backends

    classify = subparsers.add_parser(
        "classify",
        help="Train / evaluate a supervised function-or-binary classifier.",
        description=(
            "Supervised classification over static IL-opcode-histogram + CFG "
            "features. Use `--synthetic` for a BN-free end-to-end demo, or "
            "`--corpus`/`--labels` for a real labeled corpus. Requires the "
            "`ml` extra (scikit-learn / torch)."
        ),
    )
    classify_sub = classify.add_subparsers(dest="classify_command", required=True)

    # --- classify train ---------------------------------------------------
    train = classify_sub.add_parser(
        "train",
        help="Train a classifier and report held-out eval metrics.",
        description=(
            "Train a classifier on a labeled dataset (synthetic or a real "
            "corpus), evaluate on a held-out split, print the report, and "
            "optionally persist the model."
        ),
    )
    train.add_argument(
        "--backend",
        default="random_forest",
        choices=available_backends(),
        help="Classifier backend (default: random_forest).",
    )
    train.add_argument(
        "--synthetic",
        action="store_true",
        help=(
            "Train on a deterministic synthetic dataset (no binary needed). "
            "The demoable end-to-end path."
        ),
    )
    train.add_argument(
        "--corpus",
        nargs="+",
        default=None,
        help="Binary paths/globs for the real-corpus path (with --labels).",
    )
    train.add_argument(
        "--labels",
        default=None,
        help=(
            "Path to a JSON labels file mapping `binary` or "
            "`binary::function_name` keys to label strings (real-corpus path)."
        ),
    )
    train.add_argument(
        "--level",
        choices=("function", "binary"),
        default="function",
        help=(
            "Classify per-function (default) or per-binary (mean/max/std "
            "pooled binary vectors). Only meaningful with --corpus."
        ),
    )
    train.add_argument(
        "--model-out",
        default=None,
        help="Optional path to persist the versioned classifier artifact.",
    )
    train.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of each class held out for evaluation (default: 0.25).",
    )
    train.add_argument(
        "--seed", type=int, default=0, help="Random seed (default: 0)."
    )
    train.add_argument(
        "--dim",
        type=int,
        default=128,
        help="Embedding dim for the feature-hash embedder (corpus path).",
    )

    # --- classify eval ----------------------------------------------------
    ev = classify_sub.add_parser(
        "eval",
        help="Evaluate a persisted classifier on a labeled dataset.",
        description=(
            "Load a persisted classifier and report metrics on a dataset "
            "(synthetic or a real corpus)."
        ),
    )
    ev.add_argument("--model", required=True, help="Path to a persisted model bundle.")
    ev.add_argument(
        "--trust-local-model",
        action="store_true",
        help="Allow loading a trusted local scikit-learn artifact (pickle can execute code).",
    )
    ev.add_argument(
        "--synthetic",
        action="store_true",
        help="Evaluate against a deterministic synthetic dataset (no binary).",
    )
    ev.add_argument("--corpus", nargs="+", default=None, help="Binary paths/globs.")
    ev.add_argument("--labels", default=None, help="JSON labels file (real corpus).")
    ev.add_argument(
        "--level",
        choices=("function", "binary"),
        default="function",
        help="Per-function (default) or per-binary classification.",
    )
    ev.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    ev.add_argument(
        "--dim", type=int, help="Embedding dim (corpus path; defaults to the artifact dimension)."
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser plus its subparsers."""
    parser = argparse.ArgumentParser(
        prog="ragnar_analysis_framework",
        description="Headless Binary Ninja analyses.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    features = subparsers.add_parser(
        "features",
        help="Extract per-function ML features from one or more binaries.",
        description=(
            "Load each binary headlessly, extract per-function feature "
            "records, and write them as JSON-lines (default) or parquet."
        ),
    )
    features.add_argument(
        "paths",
        nargs="+",
        help=(
            "One or more binary paths or shell globs. Globs that match "
            "nothing are skipped with a warning."
        ),
    )
    features.add_argument(
        "--output",
        "-o",
        default=None,
        help=(
            "Output destination. For jsonl, '-' (default) means stdout; "
            "for parquet, a file path is required and defaults to "
            "'features.parquet' when omitted."
        ),
    )
    features.add_argument(
        "--format",
        "-f",
        choices=("jsonl", "parquet"),
        default="jsonl",
        help="Output format (default: jsonl).",
    )

    index = subparsers.add_parser(
        "index",
        help=(
            "Build a function-embedding nearest-neighbor index across one "
            "or more binaries."
        ),
        description=(
            "Load each binary headlessly, extract per-function features, "
            "embed them, and optionally save a versioned JSONL index. "
            "Binary Ninja's Find Similar Functions command accepts indexes "
            "using the default feature-hash model and seed."
        ),
    )
    index.add_argument(
        "paths",
        nargs="+",
        help=(
            "One or more binary paths or shell globs. Globs that match "
            "nothing are skipped with a warning."
        ),
    )
    index.add_argument(
        "--save",
        "-s",
        default=None,
        help=(
            "Optional output path for the versioned JSONL index. When omitted the "
            "index is built in memory and discarded on exit -- useful as "
            "a smoke test that embedding succeeds across the inputs."
        ),
    )
    index.add_argument(
        "--dim",
        type=int,
        default=128,
        help=(
            "Embedding dimensionality for FeatureHashEmbedding "
            "(default: 128). Higher values reduce hash collisions at the "
            "cost of a larger on-disk index."
        ),
    )
    index.add_argument(
        "--seed",
        type=lambda value: int(value, 0),
        default=None,
        help="Feature-hash seed (default: 0x42, required by the GUI).",
    )
    index.add_argument(
        "--model",
        default="feature-hash",
        help="Registered embedding model with an explicit artifact manifest (default: feature-hash).",
    )

    _build_classify_parser(subparsers)

    emulate = subparsers.add_parser(
        "emulate",
        help="Run the concrete emulator over one function of a binary.",
        description=(
            "Open `binary` headlessly via binaryninja.load, resolve the "
            "function (either bv.entry_point or the one named --function), "
            "run the concrete emulator, and print the recorded report summary."
        ),
    )
    emulate.add_argument("binary", help="Path to the binary to load.")
    target = emulate.add_mutually_exclusive_group()
    target.add_argument(
        "--function",
        "-f",
        default=None,
        help=(
            "Function name or 0x-prefixed start address. "
            "Mutually exclusive with --entry; defaults to --entry."
        ),
    )
    target.add_argument(
        "--entry",
        action="store_true",
        help="Emulate from bv.entry_point (default if --function is omitted).",
    )
    emulate.add_argument(
        "--il-level",
        choices=("llil", "mlil"),
        default="llil",
        help="IL adapter to use (default: llil).",
    )
    emulate.add_argument(
        "--max-steps",
        type=int,
        default=100_000,
        help="Step budget; engine bails with halted_at_step_budget=True if exceeded.",
    )
    emulate.add_argument(
        "--show-regs",
        action="store_true",
        help="Print the final register map (can be large on real binaries).",
    )
    emulate.add_argument(
        "--report", type=Path, metavar="FILE",
        help="Write an importable JSON report including the captured trace.",
    )

    from .analysis_cli import add_taint_parser, run_emulate

    from .extensions_cli import add_parser as add_extensions_parser
    from .symbex_cli import add_parser as add_symbex_parser

    emulate.set_defaults(handler=run_emulate)
    add_taint_parser(subparsers)
    add_extensions_parser(subparsers)
    add_symbex_parser(subparsers)
    return parser


# ---------------------------------------------------------------------------
# Path expansion
# ---------------------------------------------------------------------------


def _expand_paths(patterns: Sequence[str]) -> list[Path]:
    """Expand a list of literal paths / globs to a deduped list of `Path`s.

    Globs that contain no glob metacharacters but reference a missing
    file fall through `glob.glob` (which returns `[]`) — we still want
    the warning to fire, so we treat any pattern with zero matches as a
    miss.
    """
    seen: set[Path] = set()
    ordered: list[Path] = []
    for pattern in patterns:
        matches = glob_module.glob(pattern)
        if not matches:
            # Distinguish "literal path that's just missing" from "glob
            # that matched nothing"; both warn, but with slightly
            # different phrasing for log-readers.
            if any(ch in pattern for ch in "*?["):
                _log_warn(f"features: glob matched no files: {pattern}")
            else:
                _log_warn(f"features: path does not exist: {pattern}")
            continue
        for m in matches:
            p = Path(m)
            if p in seen:
                continue
            seen.add(p)
            ordered.append(p)
    return ordered


# ---------------------------------------------------------------------------
# Per-binary processing
# ---------------------------------------------------------------------------


def _iter_features_for_path(path: Path) -> list["FunctionFeatures"]:
    """Load `path` headlessly and return its `FunctionFeatures` list.

    Returns an empty list on any failure (logged); the caller treats an
    empty list as "this binary contributed nothing" and continues.
    """
    # Local imports keep the CLI module importable without BN and without
    # the optional analyses dependencies being eagerly resolved.
    from ragnar_analysis_framework.analyses.ml.features import (
        extract_binary_features,
    )
    from ragnar_analysis_framework.headless import load_binary

    bv = load_binary(path)
    if bv is None:
        return []

    try:
        return list(extract_binary_features(bv))
    except Exception as exc:
        _log_warn(f"features: extract_binary_features({path}) raised: {exc}")
        return []


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _write_jsonl(
    rows: Iterable[dict],
    stream: IO[str],
) -> int:
    """Write `rows` as JSON-lines to `stream`. Return the row count."""
    count = 0
    for row in rows:
        stream.write(json.dumps(row, sort_keys=True))
        stream.write("\n")
        count += 1
    return count


def _require_pyarrow() -> None:
    """Verify pyarrow is importable; raise SystemExit fast otherwise.

    Called at the start of a parquet-format run so an environmental
    problem (missing optional dep) aborts BEFORE we burn time loading
    binaries. The message matches what `_write_parquet` used to emit so
    callers see the same install hint either way.
    """
    try:
        import pyarrow as _pa  # type: ignore[import-not-found]
        import pyarrow.parquet as _pq  # type: ignore[import-not-found]

        # Touch a symbol on each module so a sentinel-injected stub that
        # raises in __getattr__ (used by tests) trips this check too.
        # In a real environment these attributes always exist.
        _pa.Table  # noqa: B018
        _pq.write_table  # noqa: B018
    except (ImportError, AttributeError) as exc:
        raise SystemExit(
            "features: parquet output requires the 'ml' extra. "
            "Install it with: pip install 'ragnar-analysis-framework[ml]' "
            f"(import error: {exc})"
        )


def _write_parquet(rows: list[dict], output: Path) -> int:
    """Write `rows` as a parquet file to `output`. Return the row count.

    The histogram fields are nested dicts, which round-trip cleanly
    through pyarrow's MapType inference. We accept the schema pyarrow
    derives from the first batch rather than hand-rolling one — that
    keeps this writer trivially adaptable as `FunctionFeatures` grows.

    Pyarrow's availability is checked up front by `_require_pyarrow`
    (called from `_run_features`), so the import here is expected to
    succeed. The build+write itself is wrapped in try/except: a schema
    inference failure (e.g. inconsistent row types) should be logged
    rather than crashing the whole CLI invocation. On failure we attempt
    a best-effort JSONL fallback alongside the target path so a partial
    result is still salvageable.
    """
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    try:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, str(output))
    except Exception as exc:
        _log_warn(
            f"features: parquet write failed for {output}: {exc}"
        )
        # Best-effort fallback: dump the rows we collected as JSONL next
        # to the failed parquet so the user isn't left empty-handed.
        fallback = Path(str(output) + ".jsonl")
        try:
            with open(fallback, "w", encoding="utf-8") as fh:
                _write_jsonl(iter(rows), fh)
            _log_warn(
                f"features: wrote JSONL fallback at {fallback}"
            )
        except Exception as fb_exc:  # pragma: no cover - defensive
            _log_warn(
                f"features: JSONL fallback also failed ({fallback}): {fb_exc}"
            )
        return -1

    return len(rows)


# ---------------------------------------------------------------------------
# Subcommand entry
# ---------------------------------------------------------------------------


def _run_features(args: argparse.Namespace) -> int:
    """Execute the `features` subcommand. Return a process exit code."""
    # Fast-fail on environmental problems BEFORE any binary is touched.
    # Pyarrow being absent is a setup error, not a per-binary failure —
    # discovering it mid-loop would discard work already done.
    if args.format == "parquet":
        _require_pyarrow()

    paths = _expand_paths(args.paths)
    if not paths:
        _log_warn("features: no input paths resolved; nothing to do.")
        return 1

    # Lazy import of features-to-dict so unit tests that only need to
    # exercise argparse / glob expansion don't depend on the analyses
    # module being healthy.
    from ragnar_analysis_framework.analyses.ml.features import features_to_dict

    binaries_with_output = 0

    if args.format == "jsonl":
        # Resolve output stream up front. '-' or None means stdout.
        out_arg = args.output if args.output is not None else "-"
        if out_arg == "-":
            stream: IO[str] = sys.stdout
            close_stream = False
        else:
            stream = open(out_arg, "w", encoding="utf-8")
            close_stream = True

        try:
            for path in paths:
                feats = _iter_features_for_path(path)
                if not feats:
                    continue
                rows = (features_to_dict(f) for f in feats)
                written = _write_jsonl(rows, stream)
                if written > 0:
                    binaries_with_output += 1
        finally:
            if close_stream:
                stream.close()

    else:  # parquet
        out_path = Path(args.output) if args.output else Path("features.parquet")
        # Parquet doesn't stream cleanly to stdout, so we buffer rows in
        # memory and write once. For very large sweeps the caller should
        # batch by invoking the CLI per-binary; that's an explicit design
        # choice rather than an oversight.
        all_rows: list[dict] = []
        for path in paths:
            feats = _iter_features_for_path(path)
            if not feats:
                continue
            all_rows.extend(features_to_dict(f) for f in feats)
            binaries_with_output += 1

        if all_rows:
            written = _write_parquet(all_rows, out_path)
            if written < 0:
                # Write itself failed (schema inference, IO, ...).
                # `_write_parquet` already logged + attempted a JSONL
                # fallback; surface a non-zero exit so the caller can
                # tell something went wrong even if the fallback wrote.
                return 1

    return 0 if binaries_with_output > 0 else 1


# ---------------------------------------------------------------------------
# `index` subcommand entry
# ---------------------------------------------------------------------------


def _run_index(args: argparse.Namespace) -> int:
    """Execute the `index` subcommand. Return a process exit code.

    Reuses the same `_expand_paths` + per-binary error handling as
    `features` so the two subcommands behave consistently when given
    missing files / empty globs.

    The pipeline import is local to keep CLI import-time cheap and to
    avoid pulling the embeddings module into argparse-only tests that
    monkeypatch `_iter_features_for_path`.
    """
    paths = _expand_paths(args.paths)
    if not paths:
        _log_warn("index: no input paths resolved; nothing to do.")
        return 1

    # Local imports — same discipline as `_run_features`: keep the BN /
    # analyses imports out of the module top so import-time errors in
    # those packages don't break CLI argparse tests.
    from ragnar_analysis_framework.analyses.ml.pipelines import Pipeline

    try:
        model = _resolve_model(args.model, args.dim, args.seed)
        pipeline = Pipeline(model=model)
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        _log_warn(f"index: invalid embedding model: {exc}")
        return 1

    binaries_with_output = 0
    for path in paths:
        feats = _iter_features_for_path(path)
        if not feats:
            continue
        try:
            produced = pipeline.process_features(feats)
        except Exception as exc:
            _log_warn(f"index: process_features({path}) raised: {exc}")
            continue
        if produced:
            binaries_with_output += 1

    if binaries_with_output == 0:
        _log_warn("index: no embeddings produced; nothing to save.")
        return 1

    if args.save:
        save_path = Path(args.save)
        try:
            pipeline.save_index(save_path)
        except Exception as exc:
            _log_warn(f"index: save_index({save_path}) raised: {exc}")
            return 1

    return 0


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _build_corpus_dataset(
    args: argparse.Namespace, embedder: FeatureHashEmbedding, input_spec: ClassifierInput
) -> LabeledDataset:
    """Label binaries by basename or functions by ``basename::function_name``."""
    from ragnar_analysis_framework.analyses.ml.dataset import (
        LabeledDataset,
        binary_vector,
        build_from_functions,
    )
    from ragnar_analysis_framework.core.identity import binary_sha256
    from ragnar_analysis_framework.headless import load_binary

    if not args.labels:
        raise ValueError("--corpus requires --labels (a JSON labels file)")
    with open(args.labels, encoding="utf-8") as fh:
        labels = json.load(fh)
    if not isinstance(labels, dict) or any(not isinstance(label, str) for label in labels.values()):
        raise ValueError("--labels must contain a JSON object mapping names to label strings")

    rows: list[tuple[float, ...]] = []
    targets: list[str] = []
    metadata: list[dict[str, Any]] = []
    for path in _expand_paths(args.corpus):
        base = path.name
        label = labels.get(base, "")
        if input_spec.level == "binary" and not label:
            continue
        bv = load_binary(path)
        if bv is None:
            continue
        with bv:
            if input_spec.level == "binary":
                digest = binary_sha256(bv)
                rows.append(binary_vector(bv, embedder, source=(digest, bv.image_base)))
                targets.append(label)
                metadata.append({"binary": base, "binary_sha256": digest})
            else:
                data = build_from_functions(
                    bv, bv.functions, lambda fn: labels.get(f"{base}::{fn.name}", ""), embedder
                )
                rows.extend(data.X)
                targets.extend(data.y)
                metadata.extend(data.metadata)

    if not rows:
        raise ValueError(
            "corpus produced no labeled examples "
            "(check that labels-file keys match binary basenames/functions)"
        )
    return LabeledDataset(X=rows, y=targets, metadata=metadata, input_spec=input_spec)


def _run_classify(args: argparse.Namespace) -> int:
    """Train or evaluate on explicitly compatible classifier inputs."""
    from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
    from ragnar_analysis_framework.analyses.ml.classify import (
        ClassifierInput,
        ClassifierTrustError,
        load_classifier,
        make_classifier,
        read_classifier_metadata,
    )
    from ragnar_analysis_framework.analyses.ml.dataset import synthetic
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.evaluate import evaluate, format_eval

    sub = args.classify_command
    if args.synthetic == bool(args.corpus):
        _log_warn("classify: provide exactly one of --synthetic or --corpus/--labels.")
        return 1

    try:
        stored = read_classifier_metadata(args.model) if sub == "eval" else None
        if args.synthetic:
            input_spec = ClassifierInput.synthetic(16, args.seed)
        else:
            dim = args.dim
            if dim is None and stored is not None and stored.input_spec.features is not None:
                dim = stored.input_spec.features.dim
            embedder = FeatureHashEmbedding(dim=128 if dim is None else dim)
            input_spec = ClassifierInput.corpus(args.level, FeatureManifest.for_model(embedder))

        if sub == "eval":
            clf = load_classifier(
                args.model, trust_local=args.trust_local_model, expected_input=input_spec
            )

        if args.synthetic:
            dataset = synthetic(n_per_class=80, n_classes=3, n_features=16, seed=args.seed)
        else:
            dataset = _build_corpus_dataset(args, embedder, input_spec)

        if sub == "train":
            train, test = dataset.train_test_split(test_size=args.test_size, seed=args.seed)
            kwargs = {"seed": args.seed} if args.backend == "torch_mlp" else {}
            clf = make_classifier(args.backend, **kwargs)
            print(
                f"classify train: backend={args.backend} "
                f"train={len(train)} test={len(test)} classes={dataset.classes}",
                file=sys.stderr,
            )
            clf.fit(
                train.X,
                train.y,
                input_spec=train.input_spec,
                training_sources=train.training_sources,
            )
            title = f"classify train ({args.backend})"
        else:
            test = dataset
            title = f"classify eval ({args.model})"

        result = evaluate(clf, test.X, test.y, input_spec=test.input_spec)
        print(format_eval(result, title=title))
        if sub == "train" and args.model_out:
            clf.save(args.model_out)
            print(f"classify: model saved to {args.model_out}", file=sys.stderr)
    except ClassifierTrustError as exc:
        _log_warn(f"classify {sub}: {exc}; use --trust-local-model only if you trust it")
        return 1
    except Exception as exc:
        _log_warn(f"classify {sub}: {exc}")
        return 1
    return 0


def _enable_bn_stderr_log() -> None:
    """Enable BN's built-in stderr log sink at WARNING level.

    Called once at CLI startup so that messages routed through BN's internal
    log queue (e.g. from `log_warn`) reach the terminal. Without this, BN
    posts to an internal queue with no terminal sink, so all warnings are
    silently swallowed in headless mode.

    Guarded by try/except so standalone (no BN) mode is completely unaffected.
    Only called from `main()` — NOT at module import — so plugin/UI load
    paths that do their own log routing are untouched.
    """
    try:
        import binaryninja  # type: ignore[import-not-found]
        from binaryninja.enums import LogLevel  # type: ignore[import-not-found]

        binaryninja.log_to_stderr(LogLevel.WarningLog)
    except Exception:
        pass  # no BN, or BN too old to support log_to_stderr — stderr fallback covers it


def main(argv: list[str] | None = None) -> int:
    """Top-level CLI entry. Returns a process exit code."""
    # Enable BN's stderr log sink before dispatching any subcommand so that
    # failure-path warnings (missing file, bad binary, unknown function name)
    # reach the terminal rather than being silently swallowed by BN's internal
    # log queue. This is a no-op when binaryninja is not installed.
    _enable_bn_stderr_log()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "features":
        return _run_features(args)
    if args.command == "index":
        return _run_index(args)
    if args.command == "classify":
        return _run_classify(args)
    if args.command in ("emulate", "taint", "symbex", "analysis"):
        return args.handler(args)
    # argparse with `required=True` should make this unreachable.
    parser.error(f"unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


__all__ = ["main"]
