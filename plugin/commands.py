"""Binary Ninja `PluginCommand` handlers.

The handlers resolve user input and delegate to the framework's analyses.
Emulator and taint reports run on cancellable background tasks.

We keep a PySide6/PySide2 dual import, even though this module doesn't *currently* use any
Qt widgets — keeping the import handshake means future Qt panes (state
viewer, memory inspector, ...) can be added here without re-deriving
the right import branch.

Import-time policy: every `binaryninja*` import lives inside a
function. The module body itself stays import-clean so unit tests can
import it (e.g. to monkeypatch handlers) without a BN license.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]


# ----------------------------------------------------------------------
# PySide6 / PySide2 dual import.
# We don't currently use any of these names, but they're kept so future
# Qt panes register against the same import branch BN's UI is running.
# ----------------------------------------------------------------------
def _import_qt() -> None:
    """Pick PySide6 vs PySide2 the same way binaryninjaui does.

    This is a runtime helper rather than module-level imports because
    `binaryninjaui` itself is only importable in a BN UI process. We
    only call it from command handlers, which only ever run inside BN.
    """
    import binaryninjaui  # type: ignore[import-not-found]

    if (
        "qt_major_version" in binaryninjaui.__dict__
        and binaryninjaui.qt_major_version == 6
    ):
        from PySide6 import QtCore  # noqa: F401
        from PySide6.QtCore import Qt  # noqa: F401
        from PySide6.QtGui import QDesktopServices  # noqa: F401
        from PySide6.QtWidgets import (  # noqa: F401
            QApplication,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )
    else:
        from PySide2 import QtCore  # noqa: F401
        from PySide2.QtCore import Qt  # noqa: F401
        from PySide2.QtGui import QDesktopServices  # noqa: F401
        from PySide2.QtWidgets import (  # noqa: F401
            QApplication,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )


# ----------------------------------------------------------------------
# Command handlers
# ----------------------------------------------------------------------
def cmd_emulate_entry(bv: "BinaryView") -> None:
    """Emulate the entry function and display the recorded steps."""
    from ragnar_analysis_framework.analyses.emulator import emulate_entry

    from .analysis_reports import start_report

    start_report(
        bv, "Emulating entry function",
        lambda cancelled: emulate_entry(bv, trace=True, is_cancelled=cancelled),
    )


def _prompt_function(bv: "BinaryView") -> Optional["Function"]:
    from binaryninja import log_error
    from binaryninja.interaction import get_text_line_input

    from ragnar_analysis_framework.headless.analysis_cli import resolve_function

    raw = get_text_line_input("Function name or 0x start address:", "Select Function")
    if not raw:
        return None
    name = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        return resolve_function(bv, name.strip())
    except ValueError as exc:
        log_error(f"Ragnar Analysis Framework: {exc}")
        return None


def cmd_emulate_at_function(bv: "BinaryView") -> None:
    """Emulate one selected function and display the recorded steps."""
    from ragnar_analysis_framework.analyses.emulator import emulate_function

    from .analysis_reports import start_report

    function = _prompt_function(bv)
    if function is not None:
        start_report(
            bv, f"Emulating {function.name}",
            lambda cancelled: emulate_function(bv, function, trace=True, is_cancelled=cancelled),
        )


def cmd_run_taint_analysis(bv: "BinaryView") -> None:
    """Report taint observations for explicitly supplied sources and sinks."""
    from binaryninja import log_error
    from binaryninja.interaction import get_text_line_input

    from ragnar_analysis_framework.analyses.taint import analyze_function

    from .analysis_reports import start_report

    function = _prompt_function(bv)
    if function is None:
        return
    raw = get_text_line_input(
        "Sources and sinks (e.g. rdi:day|record_label:rdi)", "Taint Spec",
    )
    if not raw:
        return
    spec = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        sources, sinks = _parse_sources_sinks(spec)
        if not sources or not sinks:
            raise ValueError("spec requires at least one source and one sink")
    except ValueError as exc:
        log_error(f"Ragnar Analysis Framework: malformed taint spec ({exc})")
        return
    start_report(
        bv, f"Tracing taint in {function.name}",
        lambda cancelled: analyze_function(
            bv, function, sources=sources, sinks=sinks, trace=True, is_cancelled=cancelled,
        ),
    )


def cmd_open_analysis_report(bv: "BinaryView") -> None:
    """Open a headless report for the current binary and navigate to a recorded address."""
    from .analysis_reports import open_saved_report

    open_saved_report(bv)


def _parse_sources_sinks(spec: str) -> tuple[list, list]:
    """Parse 'reg:label,reg:label|sink:arg,arg|sink:...' into lists.

    Left of `|` is sources (comma-separated). Right of `|` is sinks
    (comma-separated). Each source is `register:label` or `stack:N:label`. Each sink is
    `symbol:arg_register,arg_register,...` (arg registers optional).

    Examples::

        "x0:argv|system"               # one source, one sink (default args)
        "x0:argv|system:x0,x1"         # one source, one sink with explicit args
        "x0:argv,x1:envp|system,exec"  # two sources, two sinks (default args)

    Returns:
        `(sources, sinks)` lists of `TaintSource` / `TaintSink` instances.

    Raises:
        ValueError: when the spec is missing the `|` separator, when a
            source isn't shaped `reg:label` or `stack:N:label`, or when an entry is empty.
            The message names the offending fragment so the user can
            fix it without re-reading this docstring.
    """
    # Local import: keeping `TaintSource` / `TaintSink` out of the
    # module top-level so `plugin.commands` stays importable without
    # the `ragnar_analysis_framework` package on `sys.path` (e.g. when
    # the user has installed the package in editable mode but BN is
    # loading the plugin dir alone). Both paths converge once BN
    # actually calls a command.
    from ragnar_analysis_framework.analyses.taint import TaintSink, parse_source

    if "|" not in spec:
        raise ValueError(
            f"missing '|' separator between sources and sinks in {spec!r}"
        )
    left, right = spec.split("|", 1)
    left = left.strip()
    right = right.strip()

    sources: list = []
    if left:
        for raw_src in left.split(","):
            raw_src = raw_src.strip()
            if not raw_src:
                continue
            sources.append(parse_source(raw_src))

    # Sinks share the inter-sink delimiter with arg-register lists, so we
    # disambiguate via priority: a `;` between sinks is preferred when the
    # user has any sink with explicit arg registers. Without `;`, we treat
    # the entire right side as a single sink iff it contains a `:` (which
    # means the user is specifying arg registers) — otherwise we split on
    # `,` for the "two sinks, defaults each" shape.
    #
    # Examples:
    #   `system`              -> one sink, default args
    #   `system,exec`         -> two sinks, defaults each
    #   `system:x0,x1`        -> one sink with explicit args x0, x1
    #   `system:x0;exec:x1`   -> two sinks with explicit args
    #   `system;exec`         -> two sinks (explicit ';' wins)
    sinks: list = []
    if right:
        if ";" in right:
            chunks = right.split(";")
        elif ":" in right:
            # The user has at least one explicit arg-register list — the
            # whole right side is a single sink; `,` belongs to the args.
            chunks = [right]
        else:
            chunks = right.split(",")

        for raw_sink in chunks:
            raw_sink = raw_sink.strip()
            if not raw_sink:
                continue
            if ":" in raw_sink:
                symbol, args_part = raw_sink.split(":", 1)
                symbol = symbol.strip()
                args = tuple(
                    a.strip() for a in args_part.split(",") if a.strip()
                )
            else:
                symbol = raw_sink
                args = ()
            if not symbol:
                raise ValueError(f"sink {raw_sink!r} has an empty symbol")
            sinks.append(TaintSink(symbol=symbol, arg_registers=args))

    return sources, sinks



def cmd_find_similar_functions(bv: "BinaryView", function: "Function") -> None:
    """`Ragnar Analysis Framework\\Find Similar Functions` handler.

    Registered via `PluginCommand.register_for_function` (not the
    plain `register`), so BN passes the currently-selected `function`
    alongside `bv`.

    Two-step prompt flow:

    1. Ask for an index file path (defaults to `<bv.filename>.embeddings.jsonl`
       when that file exists — same naming the CLI's `index --save`
       subcommand encourages).
    2. Ask for `k` (defaults to 5 when the prompt is empty).

    Load the versioned index against the installed `FeatureHashEmbedding`
    settings before extracting the query. Only the recorded dimension is
    configurable; the expected seed and preprocessing remain local.
    """
    from binaryninja import log_error, log_info  # type: ignore[import-not-found]
    from binaryninja.interaction import (  # type: ignore[import-not-found]
        get_text_line_input,
    )

    from ragnar_analysis_framework.analyses.ml.embeddings import (
        FeatureHashEmbedding,
        FunctionEmbedding,
    )
    from ragnar_analysis_framework.analyses.ml.features import (
        extract_function_features,
    )
    from ragnar_analysis_framework.analyses.ml.pipelines import Pipeline

    # --- Step 1: pick the index path -----------------------------------
    default_path = _default_index_path(bv)
    prompt_path = (
        f"Path to saved embedding index (default: {default_path})"
        if default_path is not None
        else "Path to saved embedding index"
    )
    raw_path = get_text_line_input(prompt_path, "Embedding Index Path")
    if raw_path is None:
        log_info("Ragnar Analysis Framework: find-similar cancelled (no path)")
        return
    raw_path_text = (
        raw_path.decode("utf-8", errors="replace")
        if isinstance(raw_path, bytes)
        else raw_path
    ).strip()
    if not raw_path_text:
        if default_path is None:
            log_info("Ragnar Analysis Framework: find-similar cancelled (no path)")
            return
        raw_path_text = default_path

    try:
        _validate_index_path(raw_path_text)
    except FileNotFoundError as exc:
        log_error(f"Ragnar Analysis Framework: {exc}")
        return

    # --- Step 2: pick k ------------------------------------------------
    raw_k = get_text_line_input(
        "Number of neighbors to return (default: 5)", "k"
    )
    raw_k_text = (
        raw_k.decode("utf-8", errors="replace")
        if isinstance(raw_k, bytes)
        else (raw_k or "")
    )
    try:
        k = _parse_k(raw_k_text)
    except ValueError as exc:
        log_error(f"Ragnar Analysis Framework: {exc}")
        return

    # --- Step 3: load the index ---------------------------------------
    try:
        pipeline = Pipeline.from_index(raw_path_text, model_factory=FeatureHashEmbedding)
    except (OSError, ValueError) as exc:
        log_error(f"Ragnar Analysis Framework: failed to load index ({exc})")
        return

    if not pipeline.index:
        log_error(f"Ragnar Analysis Framework: loaded index from {raw_path_text!r} is empty")
        return

    # --- Step 4: compute the query embedding --------------------------
    try:
        features = extract_function_features(function)
    except Exception as exc:  # pragma: no cover - exercised via BN
        log_error(
            f"Ragnar Analysis Framework: feature extraction failed for "
            f"{function.name!r}: {exc}"
        )
        return
    try:
        vector = pipeline.model.embed_one(features)
        target = FunctionEmbedding.from_features(features, vector)
        target.require_source_identity()
    except Exception as exc:  # pragma: no cover - defensive
        log_error(f"Ragnar Analysis Framework: embedding failed: {exc}")
        return

    # --- Step 5: query ------------------------------------------------
    try:
        results = pipeline.query(target, k=k)
    except Exception as exc:  # pragma: no cover - defensive
        log_error(f"Ragnar Analysis Framework: query failed: {exc}")
        return
    log_info(
        f"Ragnar Analysis Framework: similarity search on {function.name!r} done "
        f"(index_size={len(pipeline.index)}, results={len(results)}, k={k})"
    )
    from .widgets.similar_functions import display_results
    display_results(target, results)


def _default_index_path(bv: "BinaryView") -> Optional[str]:
    """Return `<bv.filename>.embeddings.jsonl` if that file exists, else None.

    Matches the encouraged naming from
    `python -m ragnar_analysis_framework index <path> --save <path>.embeddings.jsonl`.
    Returning `None` when the file is missing keeps the prompt honest —
    we don't want to suggest a default the user can't actually use.
    """
    import os

    filename = getattr(bv, "filename", None)
    if not filename:
        return None
    candidate = f"{filename}.embeddings.jsonl"
    if os.path.isfile(candidate):
        return candidate
    return None


def _validate_index_path(path: str) -> None:
    """Raise `FileNotFoundError` if `path` doesn't point at a readable file.

    Kept as a separate helper so the unit tests can exercise the
    "user typed a bogus path" surface without instantiating BN.
    """
    import os

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"embedding index path {path!r} does not exist or is not a file"
        )


def _parse_k(raw: str) -> int:
    """Parse the user-supplied `k` value, defaulting to 5 when empty.

    Raises `ValueError` with a user-friendly message for non-numeric or
    non-positive inputs so the command handler can log it and bail.
    """
    text = raw.strip() if raw else ""
    if not text:
        return 5
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(
            f"k must be an integer, got {raw!r}"
        ) from exc
    if value <= 0:
        raise ValueError(f"k must be a positive integer, got {value}")
    return value


# ----------------------------------------------------------------------
# New command handlers: dangerous flows + classify
# ----------------------------------------------------------------------

def cmd_find_dangerous_flows(bv: "BinaryView", function: "Function") -> None:
    """`Ragnar Analysis Framework\\Find Dangerous Flows\\At Function` handler.

    Registered via `PluginCommand.register_for_function` (same as
    `cmd_find_similar_functions`), so BN passes the currently-selected
    function alongside `bv`.

    Runs all three vuln-class presets (command-injection, format-string,
    buffer-overflow) against the selected function, then logs the
    human-readable dangerous-flow report to the BN log pane.  There is no
    Qt widget; the log output is the primary surface.

    All BN-scoped exceptions are caught and logged via `log_error` so a
    bad binary or an analysis failure doesn't kill the command stack.
    """
    from binaryninja import log_error, log_info  # type: ignore[import-not-found]

    from ._actions import dangerous_flows_report

    try:
        report = dangerous_flows_report(bv, function)
    except Exception as exc:  # pragma: no cover - exercised via BN
        log_error(
            f"Ragnar Analysis Framework: find_dangerous_flows failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return

    fn_name = getattr(function, "name", "<unknown>")
    log_info(f"Ragnar Analysis Framework: dangerous-flow report for {fn_name!r}:")
    # Log each line separately so the BN log pane wraps cleanly; multi-line
    # log_info strings appear as a single entry and are harder to read.
    for line in report.splitlines():
        log_info(f"  {line}" if line.strip() else "")


def cmd_classify_function(bv: "BinaryView", function: "Function") -> None:
    """`Ragnar Analysis Framework\\Classify\\Function` handler.

    Registered via `PluginCommand.register_for_function`.  Extracts the
    current function's feature vector (via `FeatureHashEmbedding` over
    `extract_function_features`), loads the classifier from the configured
    model path (env `RAF_CLASSIFIER_MODEL` or
    `~/.ragnar_analysis_framework/classifier.pkl`), and logs the predicted
    class plus top-class confidence.

    If no model exists at the configured path, a clear "train one first"
    message is logged.  If the `ml` extra is absent, a graceful ImportError
    message is logged instead of crashing.
    """
    from binaryninja import log_error, log_info  # type: ignore[import-not-found]

    from ._actions import classify_function_report

    try:
        result = classify_function_report(bv, function)
    except Exception as exc:  # pragma: no cover - exercised via BN
        log_error(
            f"Ragnar Analysis Framework: classify_function failed unexpectedly: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    log_info(result)


def cmd_classify_binary(bv: "BinaryView") -> None:
    """`Ragnar Analysis Framework\\Classify\\Binary` handler.

    Global command (registered via `PluginCommand.register`, not
    `register_for_function`).  Aggregates all functions in the binary into
    a single binary-level feature vector (mean + max + std of per-function
    embeddings via `dataset.binary_vector`), loads the classifier from the
    configured model path, and logs the predicted class plus confidence.

    If no model exists at the configured path, a clear "train one first"
    message is logged.  If the `ml` extra is absent, a graceful ImportError
    message is logged instead of crashing.
    """
    from binaryninja import log_error, log_info  # type: ignore[import-not-found]

    from ._actions import classify_binary_report

    try:
        result = classify_binary_report(bv)
    except Exception as exc:  # pragma: no cover - exercised via BN
        log_error(
            f"Ragnar Analysis Framework: classify_binary failed unexpectedly: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    log_info(result)


__all__ = [
    "cmd_emulate_entry",
    "cmd_emulate_at_function",
    "cmd_run_taint_analysis",
    "cmd_open_analysis_report",
    "cmd_find_similar_functions",
    "cmd_find_dangerous_flows",
    "cmd_classify_function",
    "cmd_classify_binary",
]
