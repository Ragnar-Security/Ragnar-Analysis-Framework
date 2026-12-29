"""End-to-end check against a real externally built wheel, without changing the user's venv.

Set RAF_COMPLEXITY_WHEEL to the sample wheel path to opt into this packaging gate.
Fresh processes model the documented discovery lifetime after install and uninstall.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/elf-x86-64/calendar_class"
NAME = "cyclomatic-complexity"


def test_external_wheel_appears_on_all_surfaces_then_disappears(tmp_path):
    pytest.importorskip("binaryninja")
    wheel = os.environ.get("RAF_COMPLEXITY_WHEEL")
    if not wheel:
        pytest.skip("set RAF_COMPLEXITY_WHEEL to the independently built sample wheel")
    assert Path(wheel).is_file(), wheel
    site = tmp_path / "extension-site"
    site.mkdir()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(site), str(ROOT), str(ROOT / "src")))}

    def execute(*args):
        completed = subprocess.run(args, env=env, capture_output=True, text=True, timeout=40)
        assert completed.returncode == 0, completed.stderr
        return completed.stdout

    def cli(*args):
        return json.loads(
            execute(sys.executable, "-m", "ragnar_analysis_framework", "analysis", *args, "--json")
        )

    assert NAME not in cli("list")
    # No dependency resolution: the separate target shadows neither the framework nor BN.
    execute(
        "uv",
        "pip",
        "install",
        "--no-deps",
        "--python",
        sys.executable,
        "--target",
        str(site),
        wheel,
    )
    assert {"block-count", NAME} <= set(cli("list"))
    command_result = cli("run", NAME, str(FIXTURE), "--function", "calendar_classify")

    # Only the picker and UI-thread dispatcher are replaced. The view, extension discovery,
    # plugin callback, metric calculation and serialization are the production paths.
    script = """
import json, sys
import binaryninja as bn
from ragnar_analysis_framework.analyses.extensions import run_analysis
from plugin.analysis_reports import run_registered_analysis
name = 'cyclomatic-complexity'
captured = []
with bn.load(sys.argv[1]) as view:
    function, = view.get_functions_by_name('calendar_classify')
    python_report = run_analysis(name, view, function).to_dict()
    def schedule(description, work):
        work(lambda: False)
    run_registered_analysis(view, function, choose=lambda names: names.index(name),
                            schedule=schedule, deliver=lambda bv, doc, base: captured.append(doc))
    print(json.dumps([python_report, captured, function.start]))
"""
    python_result, gui_results, start = json.loads(
        execute(sys.executable, "-c", script, str(FIXTURE))
    )
    assert gui_results == [python_result] == [command_result]
    assert command_result["analysis"] == NAME
    assert command_result["summary"] == "Cyclomatic complexity: 2"
    assert command_result["rows"][0]["machine_address"] == start

    execute(
        "uv",
        "pip",
        "uninstall",
        "--python",
        sys.executable,
        "--target",
        str(site),
        "raf-complexity-extension",
    )
    remaining = cli("list")
    assert NAME not in remaining and "block-count" in remaining
    assert cli("run", "block-count", str(FIXTURE), "--function", "calendar_classify")["rows"]
