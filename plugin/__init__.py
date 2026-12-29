"""Binary Ninja plugin glue.

This package is the only place in the framework that touches Binary
Ninja's UI APIs (`binaryninjaui`, `PySide6`/`PySide2`). It is loaded by
BN at startup (currently via a top-level `__init__.py` shim that
delegates here — see the repo's `__init__.py`).

`register_commands()` is the public entry point. It registers the commands
and, in a UI process, the Symbolic Analysis sidebar. BN's command and
sidebar registries prevent duplicate registrations during plugin reloads.

Standalone mode: when `binaryninja` cannot be imported (e.g. running
the package from CI or a notebook without a BN license), we skip
registration with a stderr warning. We do *not* raise — the rest of
the framework (core, analyses, headless CLI) must remain usable in
that environment.

Version check: we read `plugin.json`'s `minimumbinaryninjaversion` and
compare against `binaryninja.core_version()`. A mismatch logs a warning
via `binaryninja.log_error` but does not abort registration.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Optional


def register_commands() -> None:
    """Register the plugin commands and, when available, the sidebar.

    Idempotent: BN's `PluginCommand.register` silently no-ops if the
    same command is registered twice (e.g. on plugin reload).

    Skips registration entirely in standalone mode (no `binaryninja`
    importable), logging a warning to stderr so callers know the UI
    won't be wired up.
    """
    try:
        import binaryninja  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"ragnar_analysis_framework.plugin: standalone mode "
            f"(binaryninja not importable: {exc}); skipping UI registration",
            file=sys.stderr,
        )
        return

    _check_minimum_version(binaryninja)

    # `plugin/` lives at the repo root (not inside `src/ragnar_analysis_framework/`),
    # so it isn't reachable as `ragnar_analysis_framework.plugin`. Use a relative
    # import: Binary Ninja loads this package as `plugin` from the repo dir.
    from .analysis_reports import run_registered_analysis
    from .commands import (  # type: ignore[attr-defined]
        cmd_classify_binary,
        cmd_classify_function,
        cmd_emulate_at_function,
        cmd_emulate_entry,
        cmd_find_dangerous_flows,
        cmd_find_similar_functions,
        cmd_open_analysis_report,
        cmd_run_taint_analysis,
    )

    binaryninja.PluginCommand.register(
        r"Ragnar Analysis Framework\Run Emulator\Entry",
        "Concrete-emulate the function at the binary's entry point",
        cmd_emulate_entry,
    )
    binaryninja.PluginCommand.register(
        r"Ragnar Analysis Framework\Run Emulator\At Function",
        "Prompt for a function name and concrete-emulate it",
        cmd_emulate_at_function,
    )
    binaryninja.PluginCommand.register(
        r"Ragnar Analysis Framework\Run Taint Analysis\At Function",
        "Prompt for a function and source/sink spec; run taint analysis",
        cmd_run_taint_analysis,
    )
    binaryninja.PluginCommand.register(
        r"Ragnar Analysis Framework\Open Analysis Report",
        "Open an emulator or taint JSON report for this BinaryView",
        cmd_open_analysis_report,
    )
    binaryninja.PluginCommand.register_for_function(
        r"Ragnar Analysis Framework\Run Registered Analysis",
        "Choose a registered analysis to run on the current function",
        run_registered_analysis,
    )
    binaryninja.PluginCommand.register_for_function(
        r"Ragnar Analysis Framework\Find Similar Functions",
        "For the current function, query the saved embedding index for similar functions",
        cmd_find_similar_functions,
    )
    binaryninja.PluginCommand.register_for_function(
        r"Ragnar Analysis Framework\Find Dangerous Flows\At Function",
        (
            "Run vuln-class taint analysis (command-injection, format-string, "
            "buffer-overflow) on the current function; report to the BN log pane"
        ),
        cmd_find_dangerous_flows,
    )
    binaryninja.PluginCommand.register_for_function(
        r"Ragnar Analysis Framework\Classify\Function",
        (
            "Extract a feature vector for the current function and predict its "
            "class via the configured classifier model"
        ),
        cmd_classify_function,
    )
    binaryninja.PluginCommand.register(
        r"Ragnar Analysis Framework\Classify\Binary",
        (
            "Aggregate all functions in the binary into a feature vector and "
            "predict the binary's class via the configured classifier model"
        ),
        cmd_classify_binary,
    )
    _register_sidebar(binaryninja)


def _register_sidebar(binaryninja) -> None:
    if not binaryninja.core_ui_enabled():
        return
    try:
        from .widgets.symbolic_analysis import register_sidebar

        register_sidebar()
    except ImportError as exc:
        binaryninja.log_warn(f"Ragnar Analysis Framework: Symbolic Analysis sidebar unavailable: {exc}")


def _check_minimum_version(binaryninja_module: object) -> None:
    """Compare BN's running version against `plugin.json`'s minimum.

    Logs a warning on mismatch but never raises. The plugin.json lives next to this
    package's parent directory (the repo root), since that is also
    where Binary Ninja loads it from.
    """
    core_version = getattr(binaryninja_module, "core_version", None)
    log_error = getattr(binaryninja_module, "log_error", None)
    if core_version is None:
        return

    try:
        version = core_version()
    except Exception:
        return

    # Git builds end with " development" or " test"; skip the check
    # there — those builds aren't comparable to the integer build id.
    if version.endswith("development") or version.endswith("test"):
        return

    match = re.match(r"^(\d+)\.(\d+)\.?(\d+)?", version)
    if match is None:
        return
    build_id_str = match.group(3)
    build_id = int(build_id_str) if build_id_str is not None else 0xFFFFFFFF

    min_version = _read_minimum_version()
    if min_version is None:
        return

    if build_id < min_version:
        msg = (
            f"Analysis Framework relies on features and fixes present "
            f"in Binary Ninja >= {min_version}. Errors may follow; "
            f"please update."
        )
        if log_error is not None:
            log_error(msg)
        else:  # pragma: no cover - defensive
            print(msg, file=sys.stderr)


def _read_minimum_version() -> Optional[int]:
    """Pull `minimumbinaryninjaversion` from the repo-root `plugin.json`.

    Returns `None` if the file is missing or unparseable. Any exception
    is swallowed.
    """
    # plugin.json sits next to the repo's top-level `__init__.py`, which
    # is the parent of this package's directory.
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, os.pardir, "plugin.json"),  # repo root
        os.path.join(here, "plugin.json"),  # in case the package is symlinked alone
    ]
    for path in candidates:
        try:
            with open(path) as fp:
                data = json.load(fp)
            value = data.get("minimumbinaryninjaversion")
            if isinstance(value, int):
                return value
        except (OSError, ValueError):
            continue
    return None


__all__ = ["register_commands"]
