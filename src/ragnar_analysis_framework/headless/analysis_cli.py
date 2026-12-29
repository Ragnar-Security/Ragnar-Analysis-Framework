"""Headless command handlers and presentation shared with the Binary Ninja UI."""

from __future__ import annotations

import argparse
import json
import re
import signal
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import current_thread, main_thread
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

from ragnar_analysis_framework.core.identity import binary_sha256

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function
    from ragnar_analysis_framework.analyses.emulator import EmulatorResult
    from ragnar_analysis_framework.analyses.taint import TaintReport


@dataclass(frozen=True)
class ReportRow:
    text: str
    caller_address: int | None = None
    machine_address: int | None = None


def view_binding(bv: BinaryView) -> dict[str, int | str]:
    """Capture the identity of the actual loaded view, not its display path."""
    return {"image_base": bv.image_base, "binary_sha256": binary_sha256(bv)}


def require_view_binding(document: object, bv: BinaryView) -> dict[str, Any]:
    """Reject unknown schemas and refuse to rebase a report onto another view."""
    if not isinstance(document, dict) or not isinstance(report := document.get("report"), dict):
        raise ValueError("not an analysis report document")
    version = report.get("schema_version")
    if type(version) is not int or version != 1 or report.get("type") not in ("emulator", "taint"):
        raise ValueError("unsupported analysis report schema")
    base = document.get("image_base")
    if type(base) is not int or base != bv.image_base:
        raise ValueError("report image base does not match this view")
    digest = document.get("binary_sha256")
    if not isinstance(digest, str) or digest != binary_sha256(bv):
        raise ValueError("report binary digest does not match this view")
    return report


def _address(value: object) -> int | None:
    # Binary Ninja's native navigation API uses an unsigned 64-bit address.
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 1 << 64:
        return value
    return None


def _hex(addr: int | None) -> str:
    return "unavailable" if addr is None else f"{addr:#x}"


def tainted_args(hit: Mapping[str, Any]) -> str:
    slots = (f"{name}={','.join(labels)}" for name, labels in hit["tainted_args"] if labels)
    return "; ".join(slots) or "(no labels)"


def _located_row(text: str, location: Mapping[str, Any]) -> ReportRow:
    caller = _address(location.get("caller_function_address"))
    machine = _address(location.get("machine_address"))
    index = location.get("instruction_index")
    return ReportRow(
        f"{text} | caller={_hex(caller)} machine={_hex(machine)} idx={index}",
        caller, machine,
    )


def report_rows(report: Mapping[str, Any]) -> Iterator[ReportRow]:
    """Render only recorded evidence; IL indices and callee starts are not targets."""
    kind = report["type"]
    if kind == "extension":
        yield ReportRow(
            f"{report['analysis']}: {report['summary']}; cancelled={report['cancelled']}"
        )
        for row in report["rows"]:
            yield ReportRow(
                row["text"],
                _address(row.get("caller_function_address")),
                _address(row.get("machine_address")),
            )
        return
    hits = report["hits"] if kind == "taint" else ()
    summary = f"{kind}: {len(hits)} hit(s); " if kind == "taint" else "emulate: "
    summary += (
        f"steps={report['steps_executed']} halted_at_budget={report['halted_at_step_budget']} "
        f"halted_at_exit={report['halted_at_exit']} cancelled={report['cancelled']} "
        f"trace_truncated={report['trace_truncated']}"
    )
    if kind == "emulator" and report["exit_code"] is not None:
        summary += f" exit_code={report['exit_code']}"
    yield ReportRow(summary)
    for hit in hits:
        yield _located_row(
            f"sink={hit['sink']['symbol']!r} callee={hit['callee_name']!r} "
            f"callee_start={_hex(_address(hit.get('callee_start')))} args=[{tainted_args(hit)}]",
            hit,
        )
    for diagnostic in report["diagnostics"]:
        yield _located_row(f"{diagnostic['code']}: {diagnostic['message']}", diagnostic)
    for step in report["trace"]:
        yield _located_row(f"trace step={step['step']}", step)


def resolve_function(bv: BinaryView, selector: str) -> Function:
    """Resolve a unique function name or an explicit hex start address."""
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", selector):
        function = bv.get_function_at(int(selector, 16))
        if function is None:
            raise ValueError(f"no function starts at {selector}")
        return function
    matches = bv.get_functions_by_name(selector)
    # Binary Ninja's auto-generated names are not always in its symbol lookup.
    if not matches and re.fullmatch(r"sub_[0-9a-fA-F]+", selector):
        function = bv.get_function_at(int(selector[4:], 16))
        if function is not None:
            return function
    if not matches:
        raise ValueError(f"no function named {selector!r}")
    if len(matches) != 1:
        candidates = ", ".join(f"{func.name}@{func.start:#x}" for func in matches)
        raise ValueError(f"ambiguous function {selector!r}: {candidates}; choose a start address")
    return matches[0]


def _source(text: str) -> tuple[str, str]:
    from ragnar_analysis_framework.analyses.taint import parse_source

    try:
        source = parse_source(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return source.register, source.label


def _sink(text: str) -> tuple[str, tuple[str, ...]]:
    symbol, separator, raw_args = (part.strip() for part in text.partition(":"))
    registers = tuple(part.strip() for part in raw_args.split(",")) if separator else ()
    if not symbol or (registers and not all(registers)):
        raise argparse.ArgumentTypeError("expected SYMBOL or SYMBOL:REGISTER[,REGISTER...]")
    return symbol, registers


def add_taint_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("taint", help="Report explicitly configured taint observations.")
    parser.add_argument("binary", help="Path to the binary to load.")
    parser.add_argument("--function", "-f", required=True, help="Function name or 0x start address.")
    parser.add_argument(
        "--source", required=True, action="append", type=_source,
        metavar="REGISTER:LABEL", help="Label a register, or a stack argument as stack:N:LABEL; repeat as needed.",
    )
    parser.add_argument(
        "--sink", required=True, action="append", type=_sink,
        metavar="SYMBOL[:REGISTER,...]", help="Observe calls to this symbol; repeat as needed.",
    )
    parser.add_argument("--max-steps", type=int, default=100_000, help="LLIL step budget.")
    parser.add_argument("--report", type=Path, metavar="FILE", help="Write an importable JSON report.")
    parser.set_defaults(handler=run_taint)


@contextmanager
def _cancel_on_sigint() -> Iterator[Callable[[], bool]]:
    cancelled = False

    def request_cancel(_signum, _frame):
        nonlocal cancelled
        cancelled = True

    def is_cancelled() -> bool:
        return cancelled

    # Python only permits signal handlers on the main thread.
    if current_thread() is not main_thread():
        yield is_cancelled
        return
    previous = signal.signal(signal.SIGINT, request_cancel)
    try:
        yield is_cancelled
    finally:
        signal.signal(signal.SIGINT, previous)


def _run(
    args: argparse.Namespace,
    analyze: Callable[[BinaryView, Callable[[], bool]], EmulatorResult | TaintReport],
) -> int:
    from . import load_binary

    try:
        if args.max_steps < 0:
            raise ValueError("--max-steps must be non-negative")
        output = args.report
        if output is not None:
            source = Path(args.binary)
            if output.resolve() == source.resolve() or (
                source.exists() and output.exists() and output.samefile(source)
            ):
                raise ValueError("--report must not overwrite the input binary")
        bv = load_binary(args.binary)
        if bv is None:
            raise ValueError(f"could not load {args.binary!r}")
        with bv, _cancel_on_sigint() as is_cancelled:
            binding = view_binding(bv) if output is not None else {}
            report = analyze(bv, is_cancelled).to_dict()
        if output is not None:
            document = {**binding, "report": report}
            output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    for row in report_rows(report):
        print(row.text, file=sys.stderr)
    if getattr(args, "show_regs", False):
        for row in report["final_registers"]:
            frame = f" (frame {row['frame']})" if row["frame"] is not None else ""
            print(f"  {row['register']}{frame} = {row['value']:#x}", file=sys.stderr)
    if report["cancelled"]:
        return 4
    return int(report["halted_at_step_budget"])


def run_emulate(args: argparse.Namespace) -> int:
    from ragnar_analysis_framework.analyses.emulator import emulate_entry, emulate_function
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel

    def analyze(bv: BinaryView, is_cancelled: Callable[[], bool]) -> EmulatorResult:
        options: dict[str, Any] = {
            "max_steps": args.max_steps,
            "il_level": ILLevel(args.il_level),
            "trace": args.report is not None,
            "is_cancelled": is_cancelled,
        }
        if args.function is None:
            return emulate_entry(bv, **options)
        return emulate_function(bv, resolve_function(bv, args.function), **options)

    return _run(args, analyze)


def run_taint(args: argparse.Namespace) -> int:
    from ragnar_analysis_framework.analyses.taint import TaintSink, TaintSource, analyze_function

    sources = [TaintSource(*source) for source in args.source]
    sinks = [TaintSink(*sink) for sink in args.sink]

    def analyze(bv, is_cancelled):
        return analyze_function(
            bv, resolve_function(bv, args.function), sources=sources, sinks=sinks,
            max_steps=args.max_steps, trace=True, is_cancelled=is_cancelled,
        )

    return _run(args, analyze)
