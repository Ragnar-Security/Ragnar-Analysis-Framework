"""Binary Ninja workspace for one concrete LLIL replay of supplied inputs."""
from __future__ import annotations

import re
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from ragnar_analysis_framework.symbex.run_types import (
    ConcreteArg,
    RunBudgets,
    RunDiagnostic,
    RunProgress,
    SolvedInput,
    SymbolicScalar,
    SymbexRunRequest,
    SymbexRunResult,
)

if TYPE_CHECKING:
    from ragnar_analysis_framework.symbex.replay_case import ReplayCase

_TITLE = "Symbolic Analysis"
_BUDGET_FIELDS = (
    ("max_steps", "Max steps"),
    ("max_forks", "Max forks"),
    ("max_loop_iters", "Max loop visits"),
    ("max_depth", "Max fork depth"),
    ("max_call_depth", "Max call depth"),
    ("max_solver_queries", "Max solver queries"),
    ("solver_timeout_ms", "Solver timeout (ms)"),
)
_STASH_FIELDS = (
    "active", "deadended", "found", "avoided", "unsat", "unknown",
    "unsupported", "cutoff", "errored", "cancelled",
)


def _integer(text: str) -> int:
    return int(text, 16 if text.lower().lstrip("+-").startswith("0x") else 10)


def _addresses(text: str) -> tuple[int, ...]:
    return tuple(_integer(token) for token in re.split(r"[,\s]+", text.strip()) if token)


def _function_selector(text: str) -> str | int:
    text = text.strip()
    try:
        return _integer(text)
    except ValueError:
        return text


def _check_import_binding(original: SymbexRunRequest, edited: SymbexRunRequest) -> None:
    for field in ("binary_sha256", "image_base", "bn_build", "architecture", "abi", "il"):
        if getattr(original, field) != getattr(edited, field):
            raise ValueError(f"Imported case does not match the current view ({field}).")


def _view_interface(frame):
    if frame is not None:
        try:
            return frame.getCurrentViewInterface()
        except RuntimeError:
            # The native Qt frame can be deleted before its Python wrapper is collected.
            return None
    return None


def _matching_view(frame, origin):
    view = _view_interface(frame)
    # BN's equality tests the core handle, not Python wrapper identity or file name.
    return view if view is not None and origin is not None and view.getData() == origin else None


def _navigate_machine_address(frame, origin, address: int) -> bool:
    if _matching_view(frame, origin) is None:
        return False
    return frame.navigate(frame.getCurrentView(), address)


def _address_link(run_id: int, address: int) -> str:
    return f'<a href="raf-address://run-{run_id}/{address:x}">{address:#x}</a>'


def _diagnostic_html(diagnostic: RunDiagnostic, run_id: int) -> str:
    context = []
    if diagnostic.machine_address is not None:
        context.append(_address_link(run_id, diagnostic.machine_address))
    if diagnostic.function_address is not None:
        context.append(f"function {diagnostic.function_address:#x}")
    if diagnostic.il_index is not None:
        context.append(f"IL index {diagnostic.il_index}")
    if diagnostic.path_id is not None:
        context.append(f"path {diagnostic.path_id}")
    location = f" ({', '.join(context)})" if context else ""
    return f"<li>{escape(diagnostic.code.value)}{location}: {escape(diagnostic.message)}</li>"


def _input_value(item: SolvedInput) -> str:
    return item.value.hex() if isinstance(item.value, bytes) else str(item.value)


def _inputs_html(inputs: tuple[SolvedInput, ...]) -> str:
    return ", ".join(f"{escape(item.name)} = {_input_value(item)}" for item in inputs)


def _argument_lines(case: ReplayCase) -> str:
    inputs = {item.name: item for item in case.inputs}
    lines = []
    for argument in case.request.arguments:
        if isinstance(argument, ConcreteArg):
            lines.append(f"{argument.slot}:int:{argument.value}")
        elif isinstance(argument, SymbolicScalar):
            value = _input_value(inputs[argument.name])
            lines.append(f"{argument.slot}:scalar:{argument.name}:{argument.bits}:{value}")
        else:
            value = _input_value(inputs[argument.name])
            lines.append(f"{argument.slot}:buffer:{argument.name}:{argument.address:#x}:{value}")
    return "\n".join(lines)


def _progress_text(progress: RunProgress) -> str:
    return (
        f"{progress.steps} steps, {progress.forks} forks, "
        f"{progress.solver_queries} solver queries, {progress.elapsed_ms} ms"
    )


def _result_html(result: SymbexRunResult, run_id: int) -> str:
    progress = result.progress
    complete = str(result.search_complete).lower()
    parts = [
        f"<h3>{result.status.value}</h3>",
        f"<p>Stop reason: {result.stop_reason.value}<br>{_progress_text(progress)}</p>",
        f"<p><b>Coverage:</b> supplied assignment only (search_complete={complete}). "
        "This is LLIL emulation, not native execution or proof about other inputs.</p>",
    ]
    if result.replay_outcome is not None:
        parts.append(f"<p><b>Replay:</b> {result.replay_outcome.value}</p>")
    if result.replay_inputs:
        parts.append(f"<p><b>Supplied named inputs:</b> {_inputs_html(result.replay_inputs)}</p>")
    if result.findings:
        parts.append("<h4>Findings</h4><ul>")
        run_diagnostics = set(result.diagnostics)
        for finding in result.findings:
            parts.append(
                f"<li>{_address_link(run_id, finding.target_address)} (path {finding.path_id}): "
                f"{finding.certainty.value}, replay {finding.replay.value}"
            )
            if finding.model and finding.model != result.replay_inputs:
                parts.append(f"<br>Inputs: {_inputs_html(finding.model)}")
            diagnostics = [
                _diagnostic_html(diagnostic, run_id)
                for diagnostic in finding.diagnostics if diagnostic not in run_diagnostics
            ]
            if diagnostics:
                parts.extend(("<ul>", *diagnostics, "</ul>"))
            parts.append("</li>")
        parts.append("</ul>")
    stashes = ", ".join(f"{field}: {getattr(progress, field)}" for field in _STASH_FIELDS)
    parts.append(f"<p><b>Stashes:</b> {stashes}</p>")
    if result.diagnostics:
        parts.extend(("<h4>Diagnostics</h4><ul>",
                      *(_diagnostic_html(diagnostic, run_id) for diagnostic in result.diagnostics),
                      "</ul>"))
    return "".join(parts)


def register_sidebar() -> None:
    """Register once per BN UI process, including across plugin reloads."""
    from binaryninjaui import Sidebar

    if not Sidebar.isTypeRegistered(_TITLE):
        Sidebar.addSidebarWidgetType(_make_sidebar_type())


def _make_sidebar_type():
    import binaryninjaui as ui

    if getattr(ui, "qt_major_version", 5) == 6:
        from PySide6 import QtCore, QtGui, QtWidgets
    else:
        from PySide2 import QtCore, QtGui, QtWidgets

    from ragnar_analysis_framework.symbex.replay_case import (
        DEFAULT_BUDGETS,
        build_case,
        dump_case,
        load_case,
    )

    from ..symbex_task import ReplayController, make_task, post_to_ui

    class SymbolicAnalysisWidget(ui.SidebarWidget):
        def __init__(self, frame, data):
            super().__init__(_TITLE)
            self.setObjectName("symbexSidebar")
            self._frame = None
            self._bv = None
            self._context_id = 0
            self._run_id = 0
            self._controller: ReplayController | None = None
            self._imported_case: ReplayCase | None = None
            self._import_edited = False
            self._cancelling = False

            layout = QtWidgets.QVBoxLayout(self)
            intro = QtWidgets.QLabel("Replay one supplied assignment in emulated LLIL.")
            intro.setWordWrap(True)
            layout.addWidget(intro)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            self._form = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(self._form)
            form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
            self._function = self._line("symbexFunction", "Exact name or start VA")
            form.addRow("Function", self._function)
            current = self._button("Use current function", "symbexUseCurrentFunction",
                                   self._use_current_function)
            form.addRow(current)
            self._arguments = QtWidgets.QPlainTextEdit()
            self._arguments.setObjectName("symbexArguments")
            self._arguments.setPlaceholderText(
                "0:scalar:day:8:3\n1:buffer:data:0x600000:00e3\n2:int:42"
            )
            self._arguments.setMaximumHeight(90)
            form.addRow("Arguments (one per line)", self._arguments)
            self._find = self._line("symbexFind", "e.g. 0x401010")
            self._avoid = self._line("symbexAvoid", "Optional")
            form.addRow("Find VAs", self._find)
            form.addRow("Avoid VAs", self._avoid)
            form.addRow(QtWidgets.QLabel("Replay budgets"))
            self._budgets = {}
            for key, label in _BUDGET_FIELDS:
                field = self._line(f"symbexBudget_{key}")
                form.addRow(label, field)
                self._budgets[key] = field
            scroll.setWidget(self._form)
            layout.addWidget(scroll, 1)

            self._import = self._button("Import case…", "symbexImportCase", self._import_case)
            self._export = self._button("Export case…", "symbexExportCase", self._export_case)
            self._run = self._button("Run replay", "symbexRun", self._start)
            self._cancel = self._button("Cancel", "symbexCancel", self._cancel_run)
            for first, second in ((self._import, self._export), (self._run, self._cancel)):
                row = QtWidgets.QHBoxLayout()
                row.addWidget(first)
                row.addWidget(second)
                layout.addLayout(row)

            self._status = QtWidgets.QLabel()
            self._status.setObjectName("symbexStatus")
            self._status.setTextFormat(QtCore.Qt.PlainText)
            self._status.setWordWrap(True)
            layout.addWidget(self._status)
            self._result = QtWidgets.QTextBrowser()
            self._result.setObjectName("symbexResult")
            self._result.setOpenLinks(False)
            self._result.setOpenExternalLinks(False)
            self._result.anchorClicked.connect(self._follow_address)
            layout.addWidget(self._result, 1)
            for field in (self._function, self._arguments, self._find, self._avoid,
                          *self._budgets.values()):
                field.textChanged.connect(self._mark_import_edited)
            self.destroyed.connect(lambda *_: self._detach_controller())
            self._set_context(frame, data)

        @staticmethod
        def _line(name, placeholder=""):
            field = QtWidgets.QLineEdit()
            field.setObjectName(name)
            field.setPlaceholderText(placeholder)
            return field

        @staticmethod
        def _button(text, name, action):
            button = QtWidgets.QPushButton(text)
            button.setObjectName(name)
            button.clicked.connect(action)
            return button

        def _mark_import_edited(self):
            if self._imported_case is not None:
                self._import_edited = True

        def _fill_budgets(self, budgets):
            for key, field in self._budgets.items():
                field.setText(str(getattr(budgets, key)))

        def _sync_controls(self):
            running = self._controller is not None and self._controller.running
            ready = self._bv is not None and not running
            for control in (self._form, self._run, self._import, self._export):
                control.setEnabled(ready)
            self._cancel.setEnabled(running and not self._cancelling)

        def _detach_controller(self):
            if self._controller is not None:
                self._controller.detach()
                self._controller = None

        def _set_context(self, frame, data):
            self._detach_controller()
            self._frame, self._bv = frame, data
            self._context_id += 1
            self._run_id += 1
            self._imported_case = None
            self._import_edited = False
            self._cancelling = False
            for field in (self._function, self._arguments, self._find, self._avoid, self._result):
                field.clear()
            self._fill_budgets(DEFAULT_BUDGETS)
            if data is None:
                self._status.setText("Open a binary view to configure replay.")
            else:
                self._status.setText("Configure a replay or import a case.")
                self._select_current_function()
            self._sync_controls()

        def notifyViewChanged(self, frame):
            view = _view_interface(frame)
            data = view.getData() if view is not None else None
            if frame != self._frame or data != self._bv:
                self._set_context(frame, data)

        def notifyQuiesce(self, quiesce):
            if quiesce and self._controller is not None and self._controller.running:
                self._detach_controller()
                self._run_id += 1
                self._cancelling = False
                self._status.setText("Cancellation requested because the sidebar was hidden.")
                self._sync_controls()

        def closing(self):
            self._set_context(None, None)

        def closeEvent(self, event):
            self.closing()
            super().closeEvent(event)

        def _select_current_function(self):
            view = _matching_view(self._frame, self._bv)
            if view is None:
                return False
            function = view.getCurrentFunction()
            if function is None:
                offset = self._frame.getCurrentOffset()
                function = self._bv.get_function_at(offset)
                if function is None:
                    containing = self._bv.get_functions_containing(offset)
                    if len(containing) == 1:
                        function = containing[0]
            if function is None:
                return False
            self._function.setText(f"{function.start:#x}")
            return True

        def _use_current_function(self):
            if not self._select_current_function():
                self._status.setText("No unique function at the current cursor.")

        def _case_from_form(self):
            if _matching_view(self._frame, self._bv) is None:
                raise ValueError("No current BinaryView.")
            if self._imported_case is not None and not self._import_edited:
                return self._imported_case
            budgets = RunBudgets(**{
                key: _integer(field.text().strip()) for key, field in self._budgets.items()
            })
            case = build_case(
                self._bv, function=_function_selector(self._function.text()),
                find=_addresses(self._find.text()), avoid=_addresses(self._avoid.text()),
                arguments=tuple(line.strip() for line in self._arguments.toPlainText().splitlines()
                                if line.strip()),
                budgets=budgets,
            )
            if self._imported_case is not None:
                _check_import_binding(self._imported_case.request, case.request)
            return case

        def _import_case(self):
            context_id = self._context_id
            filename, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Import replay case", "", "Replay cases (*.json);;All files (*)",
                options=QtWidgets.QFileDialog.DontUseNativeDialog,
            )
            if not filename or context_id != self._context_id:
                return
            try:
                case = load_case(Path(filename).read_text(encoding="utf-8"))
                arguments = _argument_lines(case)
            except (OSError, ValueError) as exc:
                self._status.setText(f"Cannot import replay case: {exc}")
                return
            request = case.request
            self._function.setText(f"{request.function_address:#x}")
            self._arguments.setPlainText(arguments)
            self._find.setText(", ".join(f"{address:#x}" for address in request.find))
            self._avoid.setText(", ".join(f"{address:#x}" for address in request.avoid))
            self._fill_budgets(request.budgets)
            self._imported_case = case
            self._import_edited = False
            self._run_id += 1
            self._result.clear()
            self._status.setText("Imported replay case. Its binary identity is retained.")

        def _export_case(self):
            try:
                case = self._case_from_form()
                context_id = self._context_id
                filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self, "Export replay case", "replay.json", "Replay cases (*.json)",
                    options=QtWidgets.QFileDialog.DontUseNativeDialog,
                )
                if not filename or context_id != self._context_id:
                    return
                # Match the CLI: even an alias to the analyzed file must not be overwritten.
                with Path(filename).open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(dump_case(case))
            except (OSError, RuntimeError, ValueError) as exc:
                self._status.setText(f"Cannot export replay case: {exc}")
                return
            self._status.setText("Exported replay case.")

        def _start(self):
            if self._controller is not None and self._controller.running:
                return
            try:
                case = self._case_from_form()
            except (OSError, RuntimeError, ValueError) as exc:
                self._status.setText(f"Cannot start replay: {exc}")
                return
            self._cancelling = False
            self._run_id += 1
            self._result.clear()
            self._status.setText("Replay running…")
            if self._controller is None:
                self._controller = ReplayController(
                    make_task, post_to_ui, self._on_progress, self._on_result, self._on_error,
                )
            self._controller.start(self._bv, case)
            self._sync_controls()

        def _cancel_run(self):
            if self._controller is not None and self._controller.running:
                self._cancelling = True
                self._status.setText("Cancellation requested; waiting for replay to stop…")
                self._controller.cancel()
                self._sync_controls()

        def _on_progress(self, progress):
            if not self._cancelling and _matching_view(self._frame, self._bv) is not None:
                self._status.setText(f"Replay running: {_progress_text(progress)}")

        def _on_result(self, result):
            self._cancelling = False
            self._sync_controls()
            if _matching_view(self._frame, self._bv) is not None:
                self._status.setText(f"Replay finished: {result.status.value}")
                self._result.setHtml(_result_html(result, self._run_id))

        def _on_error(self, message):
            self._cancelling = False
            self._sync_controls()
            if _matching_view(self._frame, self._bv) is not None:
                self._status.setText(f"Replay error: {message}")

        def _follow_address(self, url):
            if url.scheme() != "raf-address" or url.host() != f"run-{self._run_id}":
                return
            try:
                address = int(url.path().removeprefix("/"), 16)
            except ValueError:
                return
            if not _navigate_machine_address(self._frame, self._bv, address):
                self._status.setText("Cannot navigate to that address in the originating view.")

    class SymbolicAnalysisWidgetType(ui.SidebarWidgetType):
        def __init__(self):
            icon = QtGui.QImage(56, 56, QtGui.QImage.Format_RGB32)
            icon.fill(0)
            painter = QtGui.QPainter(icon)
            painter.setFont(QtGui.QFont("Sans Serif", 34))
            painter.setPen(QtGui.QColor(255, 255, 255))
            painter.drawText(icon.rect(), QtCore.Qt.AlignCenter, "Σ")
            painter.end()
            super().__init__(icon, _TITLE)

        def createWidget(self, frame, data):
            return SymbolicAnalysisWidget(frame, data)

        def defaultLocation(self):
            return ui.SidebarWidgetLocation.RightContent

        def contextSensitivity(self):
            return ui.SidebarContextSensitivity.SelfManagedSidebarContext

    return SymbolicAnalysisWidgetType()
