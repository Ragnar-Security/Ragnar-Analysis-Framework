"""BN-required end-to-end test for the headless CLI.

Drives `ragnar_analysis_framework.headless.cli.main` against the
committed fixture binaries, capturing stdout / a temp output file, and
asserts the JSONL output shape matches `FunctionFeatures`.

Skipped automatically when `binaryninja` isn't importable.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields

import pytest

binaryninja = pytest.importorskip("binaryninja")

from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures  # noqa: E402
from ragnar_analysis_framework.headless import cli as cli_module  # noqa: E402


_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)
_HELLO = os.path.join(_FIXTURE_DIR, "hello")
_BRANCHY = os.path.join(_FIXTURE_DIR, "branchy")


def _expected_field_names() -> set[str]:
    return {f.name for f in fields(FunctionFeatures)}


@pytest.mark.skipif(
    not (os.path.exists(_HELLO) and os.path.exists(_BRANCHY)),
    reason="requires both fixture binaries -- see tests/fixtures/README.md",
)
def test_cli_features_emits_jsonl_for_fixtures(capsys):
    rc = cli_module.main(["features", _HELLO, _BRANCHY])
    assert rc == 0

    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) > 0, "expected at least one JSONL row across fixtures"

    expected_fields = _expected_field_names()
    for line in lines:
        row = json.loads(line)  # each line must be valid JSON
        assert set(row.keys()) == expected_fields, (
            f"row keys {set(row.keys())} != expected {expected_fields}"
        )


@pytest.mark.skipif(
    not os.path.exists(_HELLO),
    reason="requires tests/fixtures/hello",
)
def test_cli_features_writes_to_output_file(tmp_path):
    out_file = tmp_path / "features.jsonl"
    rc = cli_module.main(
        ["features", _HELLO, "--output", str(out_file)]
    )
    assert rc == 0
    assert out_file.exists()

    contents = out_file.read_text().splitlines()
    lines = [line for line in contents if line.strip()]
    assert len(lines) > 0

    expected_fields = _expected_field_names()
    for line in lines:
        row = json.loads(line)
        assert set(row.keys()) == expected_fields
