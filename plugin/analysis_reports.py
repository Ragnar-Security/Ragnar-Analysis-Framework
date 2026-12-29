"""Display analysis evidence and navigate inside its originating view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ragnar_analysis_framework.headless.analysis_cli import (
    ReportRow,
    report_rows,
    require_view_binding,
)

if TYPE_CHECKING:
    from binaryninja import BinaryView, Function
    from ragnar_analysis_framework.analyses.emulator import EmulatorResult
    from ragnar_analysis_framework.analyses.extensions import ExtensionResult
    from ragnar_analysis_framework.analyses.taint import TaintReport


_TITLE = "Ragnar Analysis Framework Report"

_IsCancelled = Callable[[], bool]
_Work = Callable[[_IsCancelled], None]
_Schedule = Callable[[str, _Work], None]
_Deliver = Callable[["BinaryView", dict, int], None]


def _current_frame():
    from binaryninjaui import UIContext

    context = UIContext.activeContext()
    return context.getCurrentViewFrame() if context is not None else None


def _current_matching_frame(bv: BinaryView):
    frame = _current_frame()
    if frame is not None:
        try:
            interface = frame.getCurrentViewInterface()
            if interface is not None and interface.getData() == bv:
                return frame
        except RuntimeError:
            # The native frame may have closed while an analysis was running.
            pass
    return None


def _navigate(bv: BinaryView, row: ReportRow, image_base: int) -> None:
    frame = _current_matching_frame(bv)
    if frame is None or bv.image_base != image_base:
        raise ValueError("the originating view is no longer active at the recorded base")
    caller, address = row.caller_address, row.machine_address
    if caller is None or address is None:
        raise ValueError("this row has no captured caller instruction address")
    if not any(func.start == caller for func in bv.get_functions_containing(address)):
        raise ValueError("the captured address is not in the recorded caller in this view")
    if not frame.navigate(frame.getCurrentView(), address):
        raise ValueError(f"Binary Ninja could not navigate to {address:#x}")


def _native_choice_text(text: str) -> str:
    # BN's native chooser accepts a charmap buffer, not arbitrary Unicode.
    return text.replace("\x00", r"\x00").encode("ascii", "backslashreplace").decode("ascii")


def _show_report(bv: BinaryView, report: dict, image_base: int) -> None:
    from binaryninja import log_info, log_warn
    from binaryninja.interaction import get_large_choice_input

    summary, *rows = report_rows(report)
    log_info(f"{_TITLE}: {summary.text}")
    for row in rows:
        log_info(f"  {row.text}")
    if not rows:
        return
    if _current_matching_frame(bv) is None or bv.image_base != image_base:
        log_warn(f"{_TITLE}: navigation refused; the originating view is no longer active")
        return

    choices = [_native_choice_text(row.text) for row in rows]
    chosen = get_large_choice_input("Navigate to caller instruction", _TITLE, choices)
    if chosen is not None:
        try:
            _navigate(bv, rows[chosen], image_base)
        except (RuntimeError, ValueError) as exc:
            log_warn(f"{_TITLE}: navigation refused: {exc}")


def open_saved_report(bv: BinaryView) -> None:
    """Import a CLI report for the selected BinaryView; never reopen a path from it."""
    from binaryninja import log_error
    from binaryninja.interaction import get_open_filename_input

    path = get_open_filename_input("Open analysis report", "JSON report (*.json)")
    if not path:
        return
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        report = require_view_binding(document, bv)
        _show_report(bv, report, document["image_base"])
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as exc:
        log_error(f"{_TITLE}: report refused: {exc}")


def _schedule_report(description: str, work: _Work) -> None:
    from binaryninja import BackgroundTaskThread, log_error

    class ReportTask(BackgroundTaskThread):
        def run(self) -> None:
            work(lambda: self.cancelled)

    task = ReportTask(description, can_cancel=True)
    try:
        task.start()
    except Exception as exc:
        task.finish()
        log_error(f"{_TITLE}: unable to start {description}: {exc}")


def _deliver_report(bv: BinaryView, report: dict, image_base: int) -> None:
    from binaryninja import execute_on_main_thread

    execute_on_main_thread(lambda: _show_report(bv, report, image_base))


def start_report(
    bv: BinaryView,
    description: str,
    run: Callable[[_IsCancelled], EmulatorResult | TaintReport | ExtensionResult],
    *,
    schedule: _Schedule | None = None,
    deliver: _Deliver | None = None,
) -> None:
    """Schedule cancellable work on a borrowed view and deliver its serialized report."""
    # Capture the original base before scheduling; the view can be rebased or closed in the UI.
    image_base = bv.image_base
    deliver_report = _deliver_report if deliver is None else deliver

    def work(is_cancelled: _IsCancelled) -> None:
        try:
            report = run(is_cancelled).to_dict()
        except Exception as exc:
            # A trusted extension can still fail; keep its exception out of BN's command stack.
            from binaryninja import log_error

            log_error(f"{_TITLE}: {description} failed: {exc}")
            return
        deliver_report(bv, report, image_base)

    schedule_report = _schedule_report if schedule is None else schedule
    schedule_report(description, work)


def _choose_registered_analysis(names: list[str]) -> int | None:
    from binaryninja.interaction import get_large_choice_input

    return get_large_choice_input(
        "Choose a registered analysis", _TITLE, [_native_choice_text(name) for name in names]
    )


def run_registered_analysis(
    bv: BinaryView,
    function: Function,
    *,
    choose: Callable[[list[str]], int | None] | None = None,
    schedule: _Schedule | None = None,
    deliver: _Deliver | None = None,
) -> None:
    """Pick an analysis for the current function.

    The optional hooks replace the chooser, worker scheduler, and result delivery,
    respectively. The scheduler calls the work function with a cancellation probe.
    """
    from ragnar_analysis_framework.analyses.extensions import list_analyses, run_analysis

    try:
        # Query on each invocation rather than building one command per extension at startup.
        names = list_analyses()
        if not names:
            from binaryninja import log_info

            log_info(f"{_TITLE}: no registered analyses")
            return
        picker = _choose_registered_analysis if choose is None else choose
        chosen = picker(names)
        if chosen is None:
            return
        name = names[chosen]
    except Exception as exc:
        from binaryninja import log_error

        log_error(f"{_TITLE}: could not choose a registered analysis: {exc}")
        return

    # The UI owns this view; the shared worker borrows it without opening or closing it.
    start_report(
        bv,
        f"Running {name}",
        lambda is_cancelled: run_analysis(name, bv, function, is_cancelled=is_cancelled),
        schedule=schedule,
        deliver=deliver,
    )
