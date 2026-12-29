"""Headless UI for one replay of an explicitly supplied argument assignment."""
from __future__ import annotations

import argparse
import json
import re
import signal
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ragnar_analysis_framework.symbex.run_types import Certainty, ReplayOutcome, RunStatus

if TYPE_CHECKING:
    from ragnar_analysis_framework.symbex.run_types import RunProgress, SymbexRunResult


_BUDGET_OPTIONS = {
    "max_steps": "Maximum emulated instructions.",
    "max_loop_iters": "Maximum visits to an instruction in one frame.",
    "max_call_depth": "Maximum local call depth (0 disallows descent).",
    "max_forks": "Recorded fork limit; concrete replay does not fork.",
    "max_depth": "Recorded fork depth; concrete replay does not fork.",
    "max_solver_queries": "Recorded query limit; concrete replay does not call a solver.",
    "solver_timeout_ms": "Recorded query timeout; concrete replay does not call a solver.",
}
_ADDRESS = re.compile(r"(?:[0-9]+|0[xX][0-9a-fA-F]+)")


def _address(text: str) -> int:
    if _ADDRESS.fullmatch(text):
        return int(text, 16 if text.lower().startswith("0x") else 10)
    raise argparse.ArgumentTypeError(f"expected a decimal or 0x-prefixed address, got {text!r}")


def _function(text: str) -> str | int:
    return _address(text) if _ADDRESS.fullmatch(text) else text


def _option(field: str) -> str:
    return "--" + field.replace("_", "-")


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "symbex",
        help="Replay one explicit function input in concrete LLIL.",
        description="Replay exactly one supplied argument assignment; never execute the binary.",
    )
    parser.add_argument("binary", type=Path, help="Path to an x86-64 Linux ELF binary.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path, metavar="FILE", help="Import a replay case.")
    source.add_argument(
        "--function", type=_function, metavar="NAME|ADDR", help="Exact name or function start.",
    )
    parser.add_argument("--find", action="append", type=_address, metavar="ADDR",
                        help="Find machine address (repeatable; required with --function).")
    parser.add_argument("--avoid", action="append", type=_address, metavar="ADDR",
                        help="Avoid machine address (repeatable; takes precedence over find).")
    parser.add_argument("--arg", action="append", metavar="SPEC", help=(
        "Explicit argument (repeatable): SLOT:int:VALUE, SLOT:scalar:NAME:BITS:VALUE, "
        "or SLOT:buffer:NAME:ADDRESS:HEX. Slots start at zero."
    ))
    for field, help_text in _BUDGET_OPTIONS.items():
        parser.add_argument(_option(field), type=int, help=help_text)
    parser.add_argument("--export-request", type=Path, metavar="FILE",
                        help="Save the replay case, including inputs, to a new file.")
    parser.add_argument("--json", action="store_true", help="Emit one versioned result on stdout.")
    parser.set_defaults(handler=partial(_run, parser=parser))


def _run(args: argparse.Namespace, *, parser: argparse.ArgumentParser) -> int:
    budget_changes = {
        field: value for field in _BUDGET_OPTIONS if (value := getattr(args, field)) is not None
    }
    if args.request is not None:
        direct_flags = [flag for flag in ("find", "avoid", "arg") if getattr(args, flag) is not None]
        if direct_flags or budget_changes:
            overrides = ", ".join(_option(field) for field in (*direct_flags, *budget_changes))
            parser.error(f"--request cannot be combined with {overrides}")
    elif args.find is None:
        parser.error("--function requires at least one --find address")

    cancelled = False

    def request_cancellation(_signum, _frame) -> None:
        nonlocal cancelled
        cancelled = True

    def is_cancelled() -> bool:
        return cancelled

    previous_handler = signal.signal(signal.SIGINT, request_cancellation)
    try:
        return _replay(args, budget_changes, is_cancelled)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def _replay(
    args: argparse.Namespace, budget_changes: dict[str, int], is_cancelled: Callable[[], bool],
) -> int:
    from ragnar_analysis_framework.headless import load_binary
    from ragnar_analysis_framework.symbex.project import Project
    from ragnar_analysis_framework.symbex.replay_case import (
        DEFAULT_BUDGETS, build_case, dump_case, load_case,
    )
    from ragnar_analysis_framework.symbex.runner import run_symbex

    try:
        case = None
        if args.request is not None:
            try:
                case = load_case(args.request.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot read --request {args.request}: {exc}") from exc

        bv = load_binary(args.binary)
        if bv is None:
            raise ValueError(f"could not load {args.binary}; check the path and headless BN setup")
        with bv:
            if case is None:
                case = build_case(
                    bv, function=args.function, find=args.find, avoid=args.avoid or (),
                    arguments=args.arg or (), budgets=replace(DEFAULT_BUDGETS, **budget_changes),
                )
            result = run_symbex(
                Project(bv), case.request, inputs=case.inputs, on_progress=_report_progress,
                is_cancelled=is_cancelled,
            )
    except Exception as exc:
        print(f"symbex: {exc}", file=sys.stderr)
        return 2

    code = _render_result(result, as_json=args.json)
    if args.export_request is not None and result.status not in (RunStatus.ERROR, RunStatus.CANCELLED):
        try:
            document = dump_case(case)
            with args.export_request.open("x", encoding="utf-8") as stream:
                stream.write(document)
        except (OSError, ValueError) as exc:
            print(f"symbex: cannot export request to {args.export_request}: {exc}", file=sys.stderr)
            return 2
    return code


def _report_progress(progress: RunProgress) -> None:
    print(f"symbex: replay steps={progress.steps}", file=sys.stderr, flush=True)


def _render_result(result: SymbexRunResult, *, as_json: bool) -> int:
    status = result.status
    if status is RunStatus.ERROR:
        code, summary = 2, "Replay failed."
    elif status is RunStatus.CANCELLED:
        code, summary = 4, "Replay cancelled."
    elif status is RunStatus.EXHAUSTED:
        code, summary = 1, "Search completed without a witness."
    elif any(finding.certainty is Certainty.CONFIRMED for finding in result.findings):
        code, summary = 0, "The supplied input was confirmed in concrete LLIL."
    elif result.findings:
        code, summary = 3, "The supplied input reached a find address, but the finding is approximate."
    elif result.replay_outcome is ReplayOutcome.MISMATCH:
        code, summary = 3, "The supplied input did not reach a find address; other inputs were not tried."
    else:
        code, summary = 3, "Replay could not establish whether the supplied input reaches a find address."

    if as_json:
        print(json.dumps(result.to_dict()))
    if not as_json or code in (2, 4):
        print(f"symbex: {status.value}: {summary}", file=sys.stderr if code in (2, 4) else sys.stdout)
    if not as_json:
        for finding in result.findings:
            print(f"  {finding.target_address:#x}: {finding.certainty.value} ({finding.replay.value})")
    for diagnostic in result.diagnostics:
        where = f" at {diagnostic.machine_address:#x}" if diagnostic.machine_address is not None else ""
        print(f"symbex: {diagnostic.code.value}{where}: {diagnostic.message}", file=sys.stderr)
    return code
