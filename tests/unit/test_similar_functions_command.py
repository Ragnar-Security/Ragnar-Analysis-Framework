"""Unit tests for `plugin.commands` helpers for the find-similar command.

The full `cmd_find_similar_functions` callback wants a live BN
environment (it calls `binaryninja.interaction.get_text_line_input`
and `extract_function_features`), but its parsing/validation helpers
are pure-Python and easy to pin down here:

* `_parse_k` — defaults to 5 on empty input, rejects non-numeric and
  non-positive values with a clear `ValueError` so the command can
  surface a `log_error` line.
* `_validate_index_path` — raises `FileNotFoundError` with a tidy
  message when the user types a path that doesn't exist (instead of
  letting `Pipeline.load_index` crash with a less helpful `OSError`).
* `_default_index_path` — returns `<bv.filename>.embeddings.jsonl` when
  that file exists next to the loaded binary, else `None`. Lets the
  command suggest a sensible default without inventing one.
* The GUI accepts a matching CLI-built index (including a non-default
  dimension) and rejects incompatible preprocessing or seed before embedding.

No `binaryninja` is required: the helpers themselves don't touch BN,
and the tests construct fakes for the bv argument.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

# The `plugin/` directory lives at the repo root and is not installed
# as a package (it's loaded by Binary Ninja directly). Stitch its
# parent onto `sys.path` so we can `import plugin.commands` from the
# unit-test process.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugin.commands import (  # noqa: E402
    _default_index_path,
    _parse_k,
    _validate_index_path,
    cmd_find_similar_functions,
)

from ragnar_analysis_framework.analyses.ml import features  # noqa: E402
from ragnar_analysis_framework.headless import cli  # noqa: E402

# ----------------------------------------------------------------------
# _parse_k
# ----------------------------------------------------------------------
class TestParseK:
    """The k-value parser used by the find-similar command prompt."""

    def test_empty_input_defaults_to_five(self):
        """An empty prompt input means "use the documented default"."""
        assert _parse_k("") == 5

    def test_whitespace_only_input_defaults_to_five(self):
        """Whitespace-only input is treated as empty (user pressed enter)."""
        assert _parse_k("   ") == 5

    def test_none_like_input_defaults_to_five(self):
        """A `None` argument (e.g. BN's text-input cancelled) defaults to 5.

        The command callback coerces `None` -> `""` before calling
        `_parse_k`, but defending against `None` here keeps the helper
        usable from other call sites.
        """
        assert _parse_k(None) == 5  # type: ignore[arg-type]

    def test_numeric_input_parses_as_int(self):
        assert _parse_k("10") == 10

    def test_numeric_with_surrounding_whitespace(self):
        assert _parse_k("  3  ") == 3

    def test_non_numeric_raises_value_error(self):
        """Garbage input should produce a `ValueError` naming the bad value."""
        with pytest.raises(ValueError, match="k must be an integer"):
            _parse_k("abc")

    def test_zero_raises_value_error(self):
        """`k=0` is meaningless (no neighbors) — reject explicitly."""
        with pytest.raises(ValueError, match="positive integer"):
            _parse_k("0")

    def test_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="positive integer"):
            _parse_k("-3")

    def test_error_message_quotes_original_input(self):
        """The error message should echo the user's bad input verbatim.

        Helps the user spot copy-paste mistakes (trailing newlines, BOM,
        smart quotes, etc.) without re-reading the prompt.
        """
        with pytest.raises(ValueError, match="'not a number'"):
            _parse_k("not a number")


# ----------------------------------------------------------------------
# _validate_index_path
# ----------------------------------------------------------------------
class TestValidateIndexPath:
    """The "did the user point us at a real file?" pre-flight check."""

    def test_existing_file_passes(self, tmp_path):
        path = tmp_path / "index.jsonl"
        path.write_text("")
        # No assertion needed — the helper raises on failure, so a
        # silent return is the success signal.
        _validate_index_path(str(path))

    def test_missing_file_raises_file_not_found(self, tmp_path):
        path = tmp_path / "nope.jsonl"
        with pytest.raises(FileNotFoundError, match="does not exist"):
            _validate_index_path(str(path))

    def test_directory_is_rejected(self, tmp_path):
        """A directory isn't a valid index file even if it exists."""
        with pytest.raises(FileNotFoundError, match="does not exist or is not a file"):
            _validate_index_path(str(tmp_path))

    def test_error_message_quotes_path(self, tmp_path):
        """The error message should echo the bad path so the user can fix it."""
        bad = tmp_path / "missing.jsonl"
        # The helper echoes the path via repr ({path!r}); on Windows that doubles
        # the backslashes, so the full path won't match str(bad). Match the
        # backslash-free basename instead (re-escaped — match= is a regex).
        with pytest.raises(FileNotFoundError, match=re.escape(bad.name)):
            _validate_index_path(str(bad))


# ----------------------------------------------------------------------
# _default_index_path
# ----------------------------------------------------------------------
class TestDefaultIndexPath:
    """The convenience that suggests `<bv.filename>.embeddings.jsonl`."""

    def test_returns_existing_neighbor_file(self, tmp_path):
        binary_path = tmp_path / "example.bndb"
        binary_path.write_text("")
        index_path = tmp_path / "example.bndb.embeddings.jsonl"
        index_path.write_text("")

        bv = SimpleNamespace(filename=str(binary_path))
        assert _default_index_path(bv) == str(index_path)

    def test_returns_none_when_no_neighbor_file(self, tmp_path):
        binary_path = tmp_path / "example.bndb"
        binary_path.write_text("")
        bv = SimpleNamespace(filename=str(binary_path))
        assert _default_index_path(bv) is None

    def test_returns_none_when_bv_has_no_filename(self):
        bv = SimpleNamespace(filename=None)
        assert _default_index_path(bv) is None

    def test_returns_none_when_bv_filename_missing(self):
        """`getattr(bv, 'filename', None)` path — no attribute at all."""
        bv = SimpleNamespace()
        assert _default_index_path(bv) is None


@pytest.mark.parametrize("incompatible", [None, "seed", "preprocessing"])
def test_gui_checks_cli_index_before_embedding(tmp_path, monkeypatch, bn_module_doubles, incompatible):
    binary = tmp_path / "fixture.bin"
    binary.write_bytes(b"fixture")
    source = "d" * 64
    target = features.FunctionFeatures(
        binary=str(binary), function_name="stored_self", function_start=0x401000,
        cfg_nodes=1, cfg_edges=0, cyclomatic_complexity=1, callee_count=0,
        string_ref_count=0, binary_sha256=source, function_rva=0x1000,
    )
    neighbor = replace(
        target, function_name="neighbor", function_start=0x401100, function_rva=0x1100,
    )
    monkeypatch.setattr(cli, "_iter_features_for_path", lambda path: [target, neighbor])
    out = tmp_path / "index.jsonl"
    dim = "128" if incompatible == "seed" else "32"
    args = ["index", str(binary), "--dim", dim, "--save", str(out)]
    if incompatible == "seed":
        args.extend(["--seed", "101"])
    assert cli.main(args) == 0
    if incompatible == "preprocessing":
        header_text, *rows = out.read_text(encoding="utf-8").splitlines()
        header = json.loads(header_text)
        header["manifest"]["preprocessing"] = "different-preprocessing"
        out.write_text("\n".join([json.dumps(header), *rows]) + "\n", encoding="utf-8")

    errors = []
    info = []
    inputs = iter([str(out), ""])
    bn_module_doubles["binaryninja"] = SimpleNamespace(log_error=errors.append, log_info=info.append)
    bn_module_doubles["binaryninja.interaction"] = SimpleNamespace(get_text_line_input=lambda *args: next(inputs))
    extracted = []
    relocated = replace(
        target, binary="/relocated/copy", function_name="current", function_start=0x901000,
    )

    def extract(function):
        extracted.append(function)
        return relocated

    monkeypatch.setattr(features, "extract_function_features", extract)
    cmd_find_similar_functions(SimpleNamespace(), SimpleNamespace(name="current"))

    if incompatible:
        assert not extracted
        assert not info
        assert len(errors) == 1 and incompatible in errors[0]
    else:
        assert not errors
        assert len(extracted) == 1
        assert any("neighbor" in line and "1.000" in line for line in info)
        assert all("stored_self" not in line for line in info)
