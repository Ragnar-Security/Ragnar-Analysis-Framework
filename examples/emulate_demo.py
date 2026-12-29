#!/usr/bin/env python
"""Emulate a function concretely and print the result.

    uv run python examples/emulate_demo.py
    uv run python examples/emulate_demo.py tests/fixtures/hello _main
    uv run python examples/emulate_demo.py tests/fixtures/branchy _classify --il-level mlil
    uv run python examples/emulate_demo.py --no-trace

The emulator walks Binary Ninja IL one instruction at a time with fixed-width
integers. The script prints the step count, the reason the run stopped (a
return, ``exit`` or the step budget), the non-zero registers, the memory
writes and, unless ``--no-trace`` is given, the executed instructions.

Calls such as ``puts``, ``malloc`` and ``memcpy`` are handled by built-in
summaries instead of being emulated. The default target is the entry point of
the bundled ``branchy`` fixture. Without Binary Ninja the script skips.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# BN-availability guard.
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"),
        help="Path to the binary to load (default: the bundled branchy fixture).",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default=None,
        help="Function to emulate (default: the binary's entry-point function).",
    )
    parser.add_argument(
        "--il-level",
        choices=["llil", "mlil"],
        default="llil",
        help="IL level to emulate (default llil).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100_000,
        help="Hard step budget guarding against runaway loops (default 100000).",
    )
    parser.add_argument(
        "--trace",
        dest="trace",
        action="store_true",
        default=True,
        help="Record a per-instruction execution trace (default: on).",
    )
    parser.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        help="Disable the execution trace.",
    )
    parser.add_argument(
        "--trace-limit",
        type=int,
        default=10_000,
        help="Cap the recorded trace at this many entries (default 10000).",
    )
    args = parser.parse_args(argv)

    # -----------------------------------------------------------------
    # Graceful BN-absent exit.
    # -----------------------------------------------------------------
    if not _check_binaryninja_available():
        print(
            "Binary Ninja not importable — skipping demo (need a BN-equipped machine).\n"
            "\n"
            "To run this demo:\n"
            "  1. Install Binary Ninja: https://binary.ninja/\n"
            "  2. Run via Binary Ninja's bundled Python or add BN's site-packages to\n"
            "     PYTHONPATH, then:\n"
            "       uv run python examples/emulate_demo.py\n"
        )
        return 0

    # -----------------------------------------------------------------
    # Lazy framework imports.
    # -----------------------------------------------------------------
    import os

    from ragnar_analysis_framework.analyses.emulator import (
        emulate_entry,
        emulate_function,
        format_result,
    )
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.core.procedures import default_registry
    from ragnar_analysis_framework.headless import load_binary

    if not os.path.exists(args.binary):
        print(
            f"error: binary not found: {args.binary}\n"
            "Run from the repo root:\n"
            "  uv run python examples/emulate_demo.py tests/fixtures/branchy"
        )
        return 1

    bv = load_binary(args.binary)
    if bv is None:
        print(f"error: could not load binary: {args.binary}", file=sys.stderr)
        return 1

    il_level = ILLevel.MLIL if args.il_level == "mlil" else ILLevel.LLIL
    # Use the default libc summary registry so calls (puts/malloc/strcpy/...)
    # are intercepted rather than dived into.
    registry = default_registry()

    common = dict(
        il_level=il_level,
        max_steps=args.max_steps,
        registry=registry,
        trace=args.trace,
        trace_limit=args.trace_limit,
    )

    print(f"binary   : {args.binary}")
    print(f"il level : {args.il_level}")
    print(f"trace    : {'on' if args.trace else 'off'}")

    # -----------------------------------------------------------------
    # Emulate: a named function if given, else the entry point.
    # -----------------------------------------------------------------
    if args.function is not None:
        funcs = bv.get_functions_by_name(args.function)
        if not funcs:
            print(
                f"error: no function named {args.function!r} in {args.binary}",
                file=sys.stderr,
            )
            print(f"  available: {[f.name for f in bv.functions]}", file=sys.stderr)
            return 1
        print(f"function : {args.function}")
        print("-" * 60)
        result = emulate_function(bv, funcs[0], **common)
    else:
        print("function : <entry point>")
        print("-" * 60)
        result = emulate_entry(bv, **common)

    print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
