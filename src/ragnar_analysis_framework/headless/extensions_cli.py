"""Headless discovery and execution of registered function analyses."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .analysis_cli import _cancel_on_sigint, report_rows, resolve_function


def add_parser(subparsers: Any) -> None:
    """Register the discovery and execution actions under ``analysis``."""
    analysis = subparsers.add_parser("analysis", help="List or run registered function analyses.")
    actions = analysis.add_subparsers(dest="analysis_action", required=True)

    listing = actions.add_parser("list", help="List registered analyses without opening a binary.")
    listing.add_argument(
        "--json", action="store_true", help="Print a JSON array of analysis names."
    )
    listing.set_defaults(handler=_list)

    run = actions.add_parser("run", help="Run a registered analysis on one function.")
    run.add_argument("name", metavar="NAME", help="Registered analysis name.")
    run.add_argument("binary", metavar="BINARY", help="Path to the binary to analyze.")
    run.add_argument(
        "--function",
        required=True,
        metavar="NAME_OR_HEX",
        help="Function name or 0x-prefixed start address.",
    )
    run.add_argument("--json", action="store_true", help="Print the result as JSON.")
    run.set_defaults(handler=_run)


def _list(args: argparse.Namespace) -> int:
    from ragnar_analysis_framework.analyses.extensions import list_analyses

    try:
        names = list_analyses()
    except Exception as exc:
        print(f"analysis list: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(names))
    else:
        for name in names:
            print(name)
    return 0


def _run(args: argparse.Namespace) -> int:
    from ragnar_analysis_framework.analyses.extensions import run_analysis

    from . import load_binary

    try:
        bv = load_binary(args.binary)
        if bv is None:
            raise ValueError(f"could not load {args.binary!r}")
        # CLI calls own this view, including on selector or extension failure.
        with bv, _cancel_on_sigint() as is_cancelled:
            function = resolve_function(bv, args.function)
            report = run_analysis(args.name, bv, function, is_cancelled=is_cancelled).to_dict()
    except Exception as exc:
        # Extension exceptions become diagnostics rather than partial JSON output.
        print(f"analysis run: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report))
    else:
        for row in report_rows(report):
            print(row.text)
    return 4 if report["cancelled"] else 0
