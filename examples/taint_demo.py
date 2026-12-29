#!/usr/bin/env python
"""Find dangerous data flows with the built-in vulnerability presets.

    uv run python examples/taint_demo.py
    uv run python examples/taint_demo.py --bn-less

Instead of writing a source and sink specification, choose a preset:
``command-injection``, ``format-string`` or ``buffer-overflow``. The report
names the source, the flow, the sink, why it matters and how to fix it.

A format-string flow is reported only when the *format* argument is tainted:
``printf(input)`` is a bug and ``printf("%s", input)`` is not.

Part 1 runs on a hand-built function whose input reaches ``system``. Part 2
needs Binary Ninja and runs the format-string preset on ``_main`` in the
bundled ``branchy`` fixture, where the format string is constant, so nothing
is reported.

Taint follows registers, direct stores and loads, and the modeled libc copy
functions. It does not follow values that ``sprintf`` or ``snprintf`` format
into a buffer. An empty report is not proof that a function is safe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

from ragnar_analysis_framework.analyses.taint_presets import (
    INPUT_LABEL,
    find_dangerous_flows,
    format_findings,
)


# ---------------------------------------------------------------------------
# BN-availability guard (same pattern as the other example scripts).
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Part 1 — synthetic POSITIVE finding (no Binary Ninja required).
#
# We build the same tiny IL fakes the unit tests use: a function body that is
# just `CALL system; RET`, and a fake BinaryView that resolves the call target
# to a function named "system".  The default source seeding tags the function's
# parameter register (rdi on x86_64) with the 'input' label, so the flow
# rdi -> system(rdi) is reported as a command-injection finding.
# ---------------------------------------------------------------------------
def _synthetic_part() -> int:
    print("=" * 60)
    print("PART 1: synthetic — input flows into system() (BN-less)")
    print("=" * 60)

    def _inst(op_name, **fields):
        ns = SimpleNamespace(operation=SimpleNamespace(name=op_name))
        for k, v in fields.items():
            setattr(ns, k, v)
        return ns

    def _reg_info(full, off, size):
        return SimpleNamespace(full_width_reg=full, offset=off, size=size)

    # x86_64-shaped register table (only the arg regs we touch need entries).
    regs = {
        "rdi": _reg_info("rdi", 0, 8),
        "rsi": _reg_info("rsi", 0, 8),
    }

    # SimpleNamespace can't define __getitem__ per-instance cleanly, so use a
    # tiny list-shaped class for both the callee and the analysed function
    # (mirrors the `_FakeFunction` / `_Callee` fakes in the unit tests).
    class _ListFn:
        def __init__(self, body, name, start, params=None):
            self._body = body
            self.name = name
            self.start = start
            self.symbol = SimpleNamespace(short_name=name)
            if params is not None:
                self.parameter_vars = params

        def __getitem__(self, i):
            return self._body[i]

        def __len__(self):
            return len(self._body)

    # Fake callee: a single RET so the engine pops straight back.
    callee_fn = _ListFn([_inst("LLIL_RET")], "system", 0x401000)

    # Caller body: CALL <const_ptr 0x401000>; RET.
    dest = _inst("LLIL_CONST_PTR", constant=0x401000, size=8)
    prog = [_inst("LLIL_CALL", dest=dest, size=8), _inst("LLIL_RET")]
    # One recovered parameter -> the default seeding taints rdi as 'input'.
    fn = _ListFn(prog, "handle", 0x401100, params=("arg1",))

    bv = SimpleNamespace(
        arch=SimpleNamespace(name="x86_64", regs=regs),
        get_function_at=lambda addr: callee_fn if addr == 0x401000 else None,
    )

    result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])
    print(format_findings(result, fn))
    print()

    # Make the demo self-checking so it can't silently drift.
    assert len(result) == 1, f"expected 1 finding, got {len(result)}"
    assert result.findings[0].preset.name == "command-injection"
    assert result.findings[0].dangerous_register == "rdi"
    assert result.findings[0].source_labels == frozenset({INPUT_LABEL})
    return 0


# ---------------------------------------------------------------------------
# Part 2 — live run against the branchy fixture (Binary Ninja required).
#
# branchy `_main` calls printf("sum=%d\n", sum): a CONSTANT format string with
# a value arg.  Run the format-string preset and show that the finder correctly
# reports NO flow — the format arg isn't attacker-controlled.  This is position
# semantics on a real binary, and an honest demonstration of the engine's
# register-flow scope.
# ---------------------------------------------------------------------------
def _binary_part(binary: str, function_name: str) -> int:
    print("=" * 60)
    print(f"PART 2: live — format-string preset on {binary} {function_name}")
    print("=" * 60)

    from ragnar_analysis_framework.headless import load_binary

    bv = load_binary(binary)
    fns = bv.get_functions_by_name(function_name)
    if not fns:
        print(f"function {function_name!r} not found in {binary}", file=sys.stderr)
        return 1
    fn = fns[0]

    print(f"arch     : {bv.arch.name}")
    print(f"function : {fn.name}  @ {fn.start:#x}")
    params = [p.name for p in fn.parameter_vars]
    print(f"params   : {params}  (each seeded as attacker-controlled 'input')")
    print("-" * 60)

    result = find_dangerous_flows(bv, fn, vuln_classes=["format-string"])
    print(format_findings(result, fn))
    print()
    print(
        "branchy's _main calls printf with a constant format string\n"
        '("sum=%d\\n"), so the format argument is not tainted and nothing is\n'
        "reported. A tainted format argument would be; a tainted value is not."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"),
        help="Path to the binary for Part 2 (default: the bundled branchy fixture).",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_main",
        help="Function to audit in Part 2 (default: _main).",
    )
    parser.add_argument(
        "--bn-less",
        action="store_true",
        help="Run only the synthetic Part 1 (skip the Binary Ninja part).",
    )
    args = parser.parse_args(argv)

    # Part 1 always runs — it's the positive finding and needs no BN.
    rc = _synthetic_part()
    if rc != 0:
        return rc

    if args.bn_less:
        return 0

    if not _check_binaryninja_available():
        print(
            "Binary Ninja not importable — skipping the live Part 2.\n"
            "Install BN (or its headless API) to run the fixture demo, or pass\n"
            "--bn-less to run only the synthetic part.  Exiting 0."
        )
        return 0

    return _binary_part(args.binary, args.function)


if __name__ == "__main__":
    raise SystemExit(main())
