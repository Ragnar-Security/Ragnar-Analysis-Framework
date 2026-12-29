"""Exercise the CLI-to-plugin artifact boundary on the small, benign calendar fixture.

Only the display and prompt callbacks are replaced. No GUI or native execution is required.
"""
import json
from hashlib import sha256
from pathlib import Path

import pytest

from ragnar_analysis_framework.headless.cli import main


ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / 'tests/fixtures/elf-x86-64/calendar_class'


def test_gui_consumer_accepts_matching_cli_index_and_refuses_different_seed(tmp_path, monkeypatch):
    bn = pytest.importorskip('binaryninja')
    monkeypatch.syspath_prepend(str(ROOT))
    from plugin.commands import cmd_find_similar_functions
    from plugin.widgets import similar_functions

    shown = []
    errors = []
    monkeypatch.setattr(similar_functions, 'display_results', lambda fn, rows: shown.append((fn, rows)))
    monkeypatch.setattr(bn, 'log_error', errors.append)
    with bn.load(str(IMAGE)) as view:
        query, = view.get_functions_by_name('calendar_classify')
        for seed in (66, 101):
            path = tmp_path / f'{seed}.jsonl'
            assert main(['index', str(IMAGE), '--save', str(path), '--dim', '32', '--seed', str(seed)]) == 0
            answers = iter((str(path), '2'))
            monkeypatch.setattr(bn.interaction, 'get_text_line_input', lambda *args: next(answers))
            cmd_find_similar_functions(view, query)
            if seed == 66:
                assert not errors
                target, rows = shown.pop()
                assert target.binary_sha256 == sha256(IMAGE.read_bytes()).hexdigest()
                assert target.function_rva == query.start - view.image_base
                assert len(rows) == 2
                assert all(row.function_rva != target.function_rva for row, _ in rows)
            else:
                assert not shown and any('seed' in message.lower() for message in errors)


def test_trained_function_bundle_honors_dimension_and_level_in_gui(tmp_path, monkeypatch):
    bn = pytest.importorskip('binaryninja')
    pytest.importorskip('sklearn')
    monkeypatch.syspath_prepend(str(ROOT))
    from plugin._actions import classify_binary_report, classify_function_report

    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({
        'calendar_class::calendar_wednesday': 'marker', 'calendar_class::calendar_other': 'marker',
        'calendar_class::calendar_classify': 'classifier', 'calendar_class::calendar_tag': 'classifier',
    }), encoding='utf-8')
    bundle = tmp_path / 'trusted-model.zip'
    assert main(['classify', 'train', '--backend', 'logreg', '--level', 'function', '--dim', '32',
                 '--corpus', str(IMAGE), '--labels', str(labels), '--model-out', str(bundle)]) == 0
    monkeypatch.setenv('RAF_CLASSIFIER_TRUST_LOCAL', '1')
    with bn.load(str(IMAGE)) as view:
        query, = view.get_functions_by_name('calendar_classify')
        prediction = classify_function_report(view, query, str(bundle))
        assert 'confidence=' in prediction, prediction
        refusal = classify_binary_report(view, str(bundle))
        assert 'confidence=' not in refusal and 'function' in refusal.lower(), refusal
