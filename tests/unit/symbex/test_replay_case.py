"""Import/export must preserve the exact input bytes and original view identity."""
import json
from types import SimpleNamespace as NS

import pytest

from ragnar_analysis_framework.symbex import replay_case as codec


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(codec, '_image_identity', lambda bv: ('ab' * 32, 0x1000, '12345'))
    bv = NS(get_functions_by_name=lambda name: [NS(start=0x1010)] if name == 'calendar' else [])
    return codec.build_case(bv, function='calendar', find=[0x1030], avoid=[0x1050], arguments=[
        '2:buffer:tag:0x60000000:00e3', '0:int:0x42', '1:scalar:day:8:3',
    ])


def test_round_trip_preserves_case_identity_and_leading_zero(case):
    exported = codec.dump_case(case)
    doc = json.loads(exported)
    assert doc['inputs'] == {'day': 3, 'tag': '00e3'}
    original = codec.load_case(exported)
    assert original == case
    doc['request']['bn_build'] = 'other-build'
    assert codec.load_case(json.dumps(doc)).request.bn_build == 'other-build'


@pytest.mark.parametrize('field, value', [('schema_version', True), ('schema_version', 99),
                                         ('inputs', {'day': 3, 'tag': 'e3'}),
                                         ('inputs', {'day': '3', 'tag': '00e3'}),
                                         ('inputs', {'day': 3, 'extra': 2, 'tag': '00e3'})])
def test_case_import_rejects_incompatible_document(case, field, value):
    document = json.loads(codec.dump_case(case))
    document[field] = value
    with pytest.raises(ValueError):
        codec.load_case(json.dumps(document))


def test_duplicate_json_key_cannot_silently_replace_an_input(case):
    text = codec.dump_case(case).replace('"day": 3', '"day": 3, "day": 4')
    with pytest.raises(ValueError, match='uplicate'):
        codec.load_case(text)


def test_ambiguous_name_requires_exact_start():
    bv = NS(get_functions_by_name=lambda name: [NS(start=0x1000), NS(start=0x1010)])
    with pytest.raises(ValueError, match='address'):
        codec.build_case(bv, function='calendar', find=[0x1001])
