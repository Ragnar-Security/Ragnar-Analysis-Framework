"""Run concrete replay on a BN background thread without retaining UI widgets."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol
from weakref import ref

from ragnar_analysis_framework.symbex.run_types import RunProgress, SymbexRunResult

if TYPE_CHECKING:
    from binaryninja import BinaryView

    from ragnar_analysis_framework.symbex.replay_case import ReplayCase


class _Task(Protocol):
    def start(self) -> None: ...

    def cancel(self) -> None: ...


_Event = RunProgress | SymbexRunResult | str
_Report = Callable[[_Event], None]
_PostToUI = Callable[[Callable[[], None]], None]
_TaskFactory = Callable[['BinaryView', 'ReplayCase', _Report], _Task]


def _error_message(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


class ReplayController:
    """Own one run per UI context. Only dispatch and reporting cross threads.

    Call start, cancel and detach on the UI thread. Detach is permanent; a
    different view gets a new controller rather than inheriting callbacks.
    """

    def __init__(
        self,
        make_task: _TaskFactory,
        post_to_ui: _PostToUI,
        on_progress: Callable[[RunProgress], None],
        on_result: Callable[[SymbexRunResult], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._make_task: _TaskFactory | None = make_task
        self._post_to_ui: _PostToUI | None = post_to_ui
        self._on_progress: Callable[[RunProgress], None] | None = on_progress
        self._on_result: Callable[[SymbexRunResult], None] | None = on_result
        self._on_error: Callable[[str], None] | None = on_error
        self._run_id: object | None = None
        self._task: _Task | None = None

    @property
    def running(self) -> bool:
        return self._run_id is not None

    def start(self, bv: BinaryView, case: ReplayCase) -> None:
        factory = self._make_task
        if factory is None:
            raise RuntimeError('Replay controller is detached')
        if self.running:
            raise RuntimeError('A replay is already running')

        run_id = self._run_id = object()
        owner = ref(self)

        def report(event: _Event) -> None:
            controller = owner()
            if controller is None or (post := controller._post_to_ui) is None:
                return

            def deliver() -> None:
                target = owner()
                if target is not None:
                    target._deliver(run_id, event)

            post(deliver)

        try:
            task = self._task = factory(bv, case, report)
            task.start()
        except Exception as exc:
            # Startup runs on the UI thread, so no dispatch is needed.
            self._deliver(run_id, _error_message(exc))

    def cancel(self) -> None:
        """Request cancellation; only the worker can acknowledge it in a result."""
        if self._task is not None:
            self._task.cancel()

    def detach(self) -> None:
        """Invalidate queued callbacks before cancelling, without waiting for the worker."""
        task, self._task = self._task, None
        self._run_id = None
        self._make_task = None
        self._post_to_ui = None
        self._on_progress = None
        self._on_result = None
        self._on_error = None
        if task is not None:
            task.cancel()

    def _deliver(self, run_id: object, event: _Event) -> None:
        if self._run_id is not run_id:
            return
        if isinstance(event, RunProgress):
            if self._on_progress is not None:
                self._on_progress(event)
            return

        self._run_id = None
        self._task = None
        if isinstance(event, str):
            if self._on_error is not None:
                self._on_error(event)
        elif self._on_result is not None:
            self._on_result(event)


def make_task(bv: BinaryView, case: ReplayCase, report: _Report) -> _Task:
    """Borrow this exact view for one replay; never reload or close it."""
    from binaryninja import BackgroundTaskThread

    class ReplayTask(BackgroundTaskThread):
        def start(self) -> None:
            try:
                super().start()
            except Exception:
                # BN normally finishes the status-bar task in the thread's finally block.
                self.finish()
                raise

        def run(self) -> None:
            try:
                from ragnar_analysis_framework.symbex.project import Project
                from ragnar_analysis_framework.symbex.runner import run_symbex

                def progress(snapshot: RunProgress) -> None:
                    self.progress = f'Replaying LLIL: {snapshot.steps} steps'
                    report(snapshot)

                result = run_symbex(
                    Project(bv), case.request, inputs=case.inputs,
                    on_progress=progress, is_cancelled=lambda: self.cancelled,
                )
            except Exception as exc:
                report(_error_message(exc))
            else:
                report(result)

    return ReplayTask('Replaying function in LLIL', can_cancel=True)


def post_to_ui(callback: Callable[[], None]) -> None:
    from binaryninja import execute_on_main_thread

    execute_on_main_thread(callback)
