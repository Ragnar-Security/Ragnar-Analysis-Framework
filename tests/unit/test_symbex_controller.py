"""Replay lifecycle tests with a deterministic UI queue and no Binary Ninja runtime."""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import pytest

from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.symbex.replay_case import DEFAULT_BUDGETS, ReplayCase
from ragnar_analysis_framework.symbex.run_types import (
    ReplayOutcome,
    RunProgress,
    SolvedInput,
    StopReason,
    SymbolicScalar,
    SymbexRunRequest,
    SymbexRunResult,
)

# Binary Ninja loads plugin/ from the repository root, not the installed library.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugin.symbex_task import ReplayController, make_task, post_to_ui  # noqa: E402


@pytest.fixture
def case():
    return ReplayCase(
        request=SymbexRunRequest(
            binary_sha256='1' * 64,
            bn_build='5000',
            architecture='x86_64',
            abi='sysv',
            il=ILLevel.LLIL,
            image_base=0x1000,
            function_address=0x1000,
            arguments=(SymbolicScalar(0, 'day', 8),),
            find=(0x1010,),
            avoid=(),
            budgets=DEFAULT_BUDGETS,
        ),
        inputs=(SolvedInput('day', 3),),
    )


class ManualTask:
    """Expose task emissions and cancellation without involving thread scheduling."""

    def __init__(self, report):
        self.report = report
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True


class Dispatch:
    def __init__(self):
        self.pending = deque()
        self.tasks = []
        self.progress = []
        self.results = []
        self.errors = []

    def make_task(self, bv, case, report):
        task = ManualTask(report)
        self.tasks.append(task)
        return task

    def controller(self, factory=None, post=None):
        return ReplayController(
            factory or self.make_task, post or self.pending.append,
            self.progress.append, self.results.append, self.errors.append,
        )

    def drain(self):
        while self.pending:
            self.pending.popleft()()


def completed(case):
    return SymbexRunResult(
        case.request, StopReason.REPLAY_FINISHED, RunProgress(steps=2),
        replay_outcome=ReplayOutcome.MISMATCH,
    )


def test_cancel_after_completion_is_queued_preserves_the_observed_result(case):
    dispatch = Dispatch()
    controller = dispatch.controller()
    controller.start(object(), case)
    task, = dispatch.tasks
    result = completed(case)
    task.report(result.progress)
    task.report(result)
    controller.cancel()

    assert task.cancelled
    assert controller.running
    assert not dispatch.progress and not dispatch.results
    with pytest.raises(RuntimeError):
        controller.start(object(), case)
    assert dispatch.tasks == [task]

    dispatch.drain()
    assert dispatch.progress == [result.progress]
    assert dispatch.results == [result]
    assert not dispatch.errors
    assert not controller.running


def test_detach_cancels_and_drops_widget_references_before_queued_delivery(case):
    dispatch = Dispatch()

    class Receiver:
        def update(self, event):
            pytest.fail('a detached widget received a callback')

    receiver = Receiver()
    weak_receiver = ref(receiver)
    controller = ReplayController(
        dispatch.make_task, dispatch.pending.append,
        receiver.update, receiver.update, receiver.update,
    )
    controller.start(object(), case)
    task, = dispatch.tasks
    result = completed(case)
    task.report(result.progress)
    task.report(result)

    controller.detach()
    del receiver
    assert weak_receiver() is None
    assert task.cancelled
    assert not controller.running
    with pytest.raises(RuntimeError):
        controller.start(object(), case)
    task.report('late worker error')
    dispatch.drain()


def test_previous_run_cannot_deliver_more_events_while_controller_is_reused(case):
    dispatch = Dispatch()
    controller = dispatch.controller()
    controller.start(object(), case)
    old_task, = dispatch.tasks
    old_result = completed(case)
    old_task.report(old_result)
    old_task.report('duplicate terminal event')
    dispatch.pending.popleft()()

    controller.start(object(), case)
    new_task = dispatch.tasks[-1]
    old_task.report(RunProgress(steps=99))
    old_task.report(old_result)
    new_result = SymbexRunResult(case.request, StopReason.CANCELLED, RunProgress(cancelled=1))
    new_task.report(new_result)
    dispatch.drain()

    assert dispatch.results == [old_result, new_result]
    assert not dispatch.progress and not dispatch.errors
    assert not controller.running


@pytest.mark.parametrize('failure', ['create', 'start'])
def test_start_failure_reports_once_and_allows_retry(case, failure):
    dispatch = Dispatch()
    calls = 0

    class BrokenTask(ManualTask):
        def start(self):
            raise RuntimeError('startup failure')

    def factory(bv, replay_case, report):
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure == 'create':
                raise RuntimeError('startup failure')
            return BrokenTask(report)
        return dispatch.make_task(bv, replay_case, report)

    controller = dispatch.controller(factory)
    controller.start(object(), case)
    assert dispatch.errors == ['startup failure']
    assert not controller.running

    controller.start(object(), case)
    task, = dispatch.tasks
    result = completed(case)
    task.report(result)
    dispatch.drain()
    assert dispatch.results == [result]
    assert dispatch.errors == ['startup failure']
    assert not controller.running


@pytest.fixture
def native_tasks(bn_module_doubles):
    """Keep the real adapter and runner; stand in for BN's status bar and thread."""
    dispatch = Dispatch()
    dispatch.fail_start = False

    class BackgroundTaskThread:
        def __init__(self, initial_progress_text, can_cancel=False):
            self.progress = initial_progress_text
            self.can_cancel = can_cancel
            self.cancelled = False
            self.finished = False
            dispatch.tasks.append(self)

        def start(self):
            if dispatch.fail_start:
                raise RuntimeError('thread did not start')
            # Tests invoke the adapter's run method explicitly.

        def cancel(self):
            self.cancelled = self.can_cancel

        def finish(self):
            self.finished = True

    bn_module_doubles['binaryninja'] = SimpleNamespace(
        BackgroundTaskThread=BackgroundTaskThread, execute_on_main_thread=dispatch.pending.append,
    )
    return dispatch


@pytest.mark.parametrize('source', ['status bar', 'sidebar'])
def test_native_task_acknowledges_cancellation_on_the_ui_queue(case, native_tasks, source):
    controller = native_tasks.controller(make_task, post_to_ui)
    controller.start(SimpleNamespace(), case)
    task, = native_tasks.tasks
    if source == 'status bar':
        task.cancel()
    else:
        controller.cancel()
    assert controller.running

    task.run()
    assert not native_tasks.results and not native_tasks.progress
    native_tasks.drain()

    result, = native_tasks.results
    assert result.status == 'CANCELLED'
    assert result.request is case.request
    assert native_tasks.progress == [result.progress]
    assert not native_tasks.errors
    assert not controller.running


def test_worker_exception_is_delivered_as_one_error_and_cleans_up(case, native_tasks):
    class BrokenView:
        @property
        def arch(self):
            raise RuntimeError('view failed')

    controller = native_tasks.controller(make_task, post_to_ui)
    controller.start(BrokenView(), case)
    task, = native_tasks.tasks
    task.run()
    assert not native_tasks.errors
    native_tasks.drain()

    assert native_tasks.errors == ['view failed']
    assert not native_tasks.results and not native_tasks.progress
    assert not controller.running


def test_native_task_finishes_status_item_if_thread_does_not_start(case, native_tasks):
    native_tasks.fail_start = True
    controller = native_tasks.controller(make_task, post_to_ui)
    controller.start(object(), case)

    task, = native_tasks.tasks
    assert task.finished
    assert native_tasks.errors == ['thread did not start']
    assert not controller.running


def test_native_task_hands_the_borrowed_view_and_explicit_case_to_runner(
    case, native_tasks, monkeypatch,
):
    from ragnar_analysis_framework.symbex import runner

    bv = SimpleNamespace()
    result = completed(case)

    def replay(project, request, *, inputs, on_progress, is_cancelled):
        assert project.bv is bv
        assert request is case.request
        assert inputs == (SolvedInput('day', 3),)
        assert not is_cancelled()
        on_progress(result.progress)
        return result

    monkeypatch.setattr(runner, 'run_symbex', replay)
    controller = native_tasks.controller(make_task, post_to_ui)
    controller.start(bv, case)
    task, = native_tasks.tasks
    task.run()
    native_tasks.drain()

    assert native_tasks.results == [result]
    assert native_tasks.progress == [result.progress]
    assert not native_tasks.errors
