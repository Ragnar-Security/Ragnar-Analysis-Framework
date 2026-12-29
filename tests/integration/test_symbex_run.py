"""End-to-end checks on the pinned calendar ELF. All target execution is emulated."""
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path

import pytest

from ragnar_analysis_framework import ILLevel, Project
from ragnar_analysis_framework.symbex.run_types import (
    RunBudgets, SolvedInput, SymbolicBuffer, SymbolicScalar, SymbexRunRequest,
)
from ragnar_analysis_framework.symbex.runner import run_symbex


@pytest.fixture(scope='module')
def calendar():
    bn = pytest.importorskip('binaryninja')
    pytest.importorskip('z3')
    script = Path(__file__).resolve().parents[2] / 'examples/calendar_witness.py'
    example = run_path(str(script))
    # Generate in the sealed example. Use a separately loaded view for the oracle.
    generation, witness = example['calendar_witness']()
    with bn.load(example['fixture_image']()) as bv:
        yield Project(bv), example['marker_callsite'], generation, witness


def assert_marker(result, accepted):
    """A return, approximation or cutoff must not pass for a clean rejected input."""
    assert result.progress.solver_queries == 0
    assert not result.search_complete
    if accepted:
        finding, = result.findings
        assert result.replay_outcome == 'MATCHED', result.diagnostics
        assert finding.certainty == 'CONFIRMED', finding.diagnostics
        assert finding.target_address == result.request.find[0]
    else:
        assert result.replay_outcome == 'MISMATCH', result.diagnostics
        assert not result.findings and result.progress.avoided == 1
        diagnostic, = result.diagnostics
        assert diagnostic.code == 'replay_mismatch'
        assert diagnostic.machine_address == result.request.avoid[0]


def test_generated_day_reaches_wednesday(calendar, record_testsuite_property):
    import binaryninja as bn

    _, _, generation, result = calendar
    assert generation.forks > 0 and generation.solver_queries > 0
    assert_marker(result, True)
    assert result.findings[0].model == (SolvedInput('day', 3),)
    record_testsuite_property('witness', json.dumps({
        'bn_version': str(bn.core_version()), 'generation': asdict(generation),
        'result': result.to_dict(),
    }))


def test_all_byte_values_match_calendar_oracle(calendar, record_testsuite_property):
    project, _, _, witness = calendar
    accepted_days = []
    for day in range(256):
        result = run_symbex(project, witness.request, inputs=(SolvedInput('day', day),))
        # This is the source contract, independent of the solver model and lifted IL.
        assert_marker(result, day == 3)
        if result.findings:
            accepted_days.append(day)
    record_testsuite_property('scalar_partition', json.dumps({
        'input_domain': [0, 255], 'accepted': accepted_days,
        'rejected_count': 256 - len(accepted_days), 'representative_rejection': result.to_dict(),
    }))


def test_buffer_contents_at_same_pointer_select_marker(calendar, record_testsuite_property):
    project, callsite, _, witness = calendar
    bv = project.bv
    caller, = bv.get_functions_by_name('calendar_tag')
    request = replace(
        witness.request, function_address=caller.start,
        arguments=(SymbolicBuffer(0, 'tag', length=2, address=0x60000000),),
        find=(callsite(bv, caller, 'calendar_wednesday'),),
        avoid=(callsite(bv, caller, 'calendar_other'),),
    )
    results = []
    # Mutate each byte independently and reverse the pair, without changing the pointer.
    for tag, accepted in ((b'\x00\xe3', True), (b'\x01\xe3', False),
                          (b'\x00\x00', False), (b'\xe3\x00', False)):
        result = run_symbex(project, request, inputs=(SolvedInput('tag', tag),))
        assert_marker(result, accepted)
        results.append(result.to_dict())
    record_testsuite_property('buffer_replays', json.dumps(results))


@pytest.fixture(scope='module')
def cli_calendar():
    bn = pytest.importorskip('binaryninja')
    root = Path(__file__).resolve().parents[2]
    example = run_path(str(root / 'examples/calendar_witness.py'))
    image = root / 'tests/fixtures/elf-x86-64/calendar_class'
    # Use the same bytes, but compare separate Python and CLI loads. No solver generation.
    with bn.load(example['fixture_image']()) as bv:
        function, = bv.get_functions_by_name('calendar_classify')
        callsite = example['marker_callsite']
        request = SymbexRunRequest(
            binary_sha256='a32c1fa3df0fa9434e9d5f3a2611ddd9919c5d2e111de774c66d865521f2919b',
            image_base=bv.image_base, bn_build=str(bn.core_build_id()),
            architecture='x86_64', abi='sysv', il=ILLevel.LLIL, function_address=function.start,
            arguments=(SymbolicScalar(0, 'day', 8),),
            find=(callsite(bv, function, 'calendar_wednesday'),),
            avoid=(callsite(bv, function, 'calendar_other'),),
            budgets=RunBudgets(64, 4, 2, 4, 0, 16, 500),
        )
        yield image, Project(bv), request


def _replay_cli(image, *args, exit_code):
    completed = subprocess.run(
        [sys.executable, '-m', 'ragnar_analysis_framework', 'symbex', str(image), *args, '--json'],
        capture_output=True, encoding='utf-8', timeout=30, check=False,
    )
    assert completed.returncode == exit_code, completed.stderr
    return json.loads(completed.stdout)


def _direct_cli_args(request, function, day):
    args = [
        '--function', function, '--find', hex(request.find[0]), '--avoid', hex(request.avoid[0]),
        '--arg', f'0:scalar:day:8:{day}',
    ]
    for name, value in asdict(request.budgets).items():
        args.extend((f'--{name.replace("_", "-")}', str(value)))
    return args


def _without_timing(payload):
    progress = {k: v for k, v in payload['progress'].items() if k != 'elapsed_ms'}
    return {**payload, 'progress': progress}


def test_symbex_cli_exports_and_imports_python_equivalent_replay(cli_calendar, tmp_path):
    image, project, request = cli_calendar
    expected = run_symbex(project, request, inputs=(SolvedInput('day', 3),))
    assert_marker(expected, True)

    exported = tmp_path / 'calendar-case.json'
    direct = _replay_cli(
        image, *_direct_cli_args(request, 'calendar_classify', 3),
        '--export-request', str(exported), exit_code=0,
    )
    assert json.loads(exported.read_text(encoding='utf-8')) == {
        'schema_version': 1, 'request': expected.to_dict()['request'], 'inputs': {'day': 3},
    }
    imported = _replay_cli(image, '--request', str(exported), exit_code=0)
    assert _without_timing(direct) == _without_timing(imported) == _without_timing(expected.to_dict())


@pytest.mark.parametrize(('day', 'max_steps', 'outcome', 'diagnostic'), [
    (3, 1, 'INCONCLUSIVE', 'budget_cutoff'),
    (2, 64, 'MISMATCH', 'replay_mismatch'),
])
def test_symbex_cli_miss_or_cutoff_is_incomplete(cli_calendar, day, max_steps, outcome, diagnostic):
    image, project, request = cli_calendar
    request = replace(request, budgets=replace(request.budgets, max_steps=max_steps))
    expected = run_symbex(project, request, inputs=(SolvedInput('day', day),))

    received = _replay_cli(
        image, *_direct_cli_args(request, hex(request.function_address), day), exit_code=3,
    )
    assert received['status'] == 'INCOMPLETE' and not received['search_complete']
    assert received['replay_outcome'] == outcome and not received['findings']
    assert [entry['code'] for entry in received['diagnostics']] == [diagnostic]
    assert _without_timing(received) == _without_timing(expected.to_dict())


def test_symbex_cli_rejects_imported_request_with_wrong_digest(cli_calendar, tmp_path):
    image, _, request = cli_calendar
    wrong_request = replace(request, binary_sha256='b' * 64).to_dict()
    imported = tmp_path / 'wrong-image.json'
    imported.write_text(json.dumps({
        'schema_version': 1, 'request': wrong_request, 'inputs': {'day': 3},
    }), encoding='utf-8')

    received = _replay_cli(image, '--request', str(imported), exit_code=2)
    assert received['status'] == 'ERROR'
    assert received['request']['binary_sha256'] == 'b' * 64
    assert [entry['code'] for entry in received['diagnostics']] == ['invalid_request']
