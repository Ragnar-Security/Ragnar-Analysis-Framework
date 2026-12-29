"""The saved headless report and BN navigation must identify the *same call*."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.headless.cli import main


@pytest.mark.parametrize('analysis', ['emulate', 'taint'])
def test_saved_calendar_report_navigates_to_caller_not_marker(analysis, tmp_path, monkeypatch):
    bn = pytest.importorskip('binaryninja')
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    from ragnar_analysis_framework.headless.analysis_cli import report_rows, require_view_binding
    from plugin import analysis_reports

    image = root / 'tests/fixtures/elf-x86-64/calendar_class'
    output = tmp_path / 'report.json'
    args = [analysis, str(image), '--function', 'calendar_classify', '--report', str(output)]
    if analysis == 'taint':
        # Label the existing first argument; this benign marker is a call observation.
        args += ['--source', 'rdi:day', '--sink', 'calendar_other:rdi']
    assert main(args) == 0
    saved = json.loads(output.read_text(encoding='utf-8'))
    with bn.load(str(image)) as view:
        caller, = view.get_functions_by_name('calendar_classify')
        marker, = view.get_functions_by_name('calendar_other')
        callsite, = (r.address for r in view.get_code_refs(marker.start) if r.function.start == caller.start)
        report = require_view_binding(saved, view)
        rows = [r for r in report_rows(report) if r.machine_address == callsite]
        assert rows and all(r.caller_address == caller.start for r in rows)
        if analysis == 'taint':
            assert any(hit['machine_address'] == callsite and hit['callee_start'] == marker.start
                       for hit in report['hits'])
        navigated = []
        frame = SimpleNamespace(getCurrentViewInterface=lambda: SimpleNamespace(getData=lambda: view),
                                getCurrentView=lambda: 'Linear:ELF',
                                navigate=lambda surface, addr: navigated.append(addr) is None)
        monkeypatch.setattr(analysis_reports, '_current_frame', lambda: frame)
        analysis_reports._navigate(view, rows[0], saved['image_base'])
        assert navigated == [callsite] and callsite != marker.start
