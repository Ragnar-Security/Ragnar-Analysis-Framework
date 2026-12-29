"""Unit tests for `plugin.commands._parse_sources_sinks`.

The plugin layer's mini-language for taint specs is small, but it has
a tricky disambiguation between the inter-sink delimiter and the
inter-arg-register delimiter (both are `,`). These tests pin that
disambiguation down so future edits don't accidentally regress it.

No `binaryninja` is required: `_parse_sources_sinks` only imports
`TaintSource` / `TaintSink` from `analyses.taint`, which is BN-clean.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The `plugin/` directory lives at the repo root and is not installed
# as a package (it's loaded by Binary Ninja directly). Stitch its
# parent onto `sys.path` so we can `import plugin.commands` from the
# unit-test process.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plugin.commands import _parse_sources_sinks  # noqa: E402

from ragnar_analysis_framework.analyses.taint import (  # noqa: E402
    TaintSink,
    TaintSource,
)


# ----------------------------------------------------------------------
# Happy-path cases
# ----------------------------------------------------------------------
class TestHappyPath:
    """Specs that should parse cleanly."""

    def test_single_source_single_sink_default_args(self):
        """`x0:argv|system` — one source, one sink with default args."""
        sources, sinks = _parse_sources_sinks("x0:argv|system")
        assert sources == [TaintSource(register="x0", label="argv")]
        assert sinks == [TaintSink(symbol="system", arg_registers=())]

    def test_single_source_sink_with_explicit_args(self):
        """`x0:argv|system:x0,x1` — sink with explicit arg-register tuple.

        This is the canonical example; it must parse as
        ONE sink, not two sinks named `system:x0` and `x1`.
        """
        sources, sinks = _parse_sources_sinks("x0:argv|system:x0,x1")
        assert sources == [TaintSource(register="x0", label="argv")]
        assert sinks == [TaintSink(symbol="system", arg_registers=("x0", "x1"))]

    def test_multiple_sources_default_arg_sinks(self):
        """`x0:argv,x1:envp|system,exec` — two sources, two sinks."""
        sources, sinks = _parse_sources_sinks("x0:argv,x1:envp|system,exec")
        assert sources == [
            TaintSource(register="x0", label="argv"),
            TaintSource(register="x1", label="envp"),
        ]
        assert sinks == [
            TaintSink(symbol="system", arg_registers=()),
            TaintSink(symbol="exec", arg_registers=()),
        ]

    def test_multiple_sinks_with_explicit_args_uses_semicolon(self):
        """`x0:argv|system:x0;exec:x1` — semicolon separates sinks."""
        sources, sinks = _parse_sources_sinks(
            "x0:argv|system:x0;exec:x1"
        )
        assert sources == [TaintSource(register="x0", label="argv")]
        assert sinks == [
            TaintSink(symbol="system", arg_registers=("x0",)),
            TaintSink(symbol="exec", arg_registers=("x1",)),
        ]

    def test_whitespace_is_stripped(self):
        """Surrounding whitespace around entries should be tolerated."""
        sources, sinks = _parse_sources_sinks(
            " x0 : argv , x1 : envp | system : x0 , x1 "
        )
        assert sources == [
            TaintSource(register="x0", label="argv"),
            TaintSource(register="x1", label="envp"),
        ]
        assert sinks == [TaintSink(symbol="system", arg_registers=("x0", "x1"))]


# ----------------------------------------------------------------------
# Sad-path / error cases
# ----------------------------------------------------------------------
class TestErrorCases:
    """Specs that should raise `ValueError` with an informative message."""

    def test_missing_pipe_raises(self):
        """No `|` separator at all — the whole spec is unparseable."""
        with pytest.raises(ValueError, match=r"missing '\|' separator"):
            _parse_sources_sinks("x0:argv,system")

    def test_source_without_colon_raises(self):
        """A source missing the `register:label` shape is rejected."""
        with pytest.raises(ValueError, match="is not REGISTER:LABEL"):
            _parse_sources_sinks("justaname|system")

    def test_source_with_empty_register_raises(self):
        """`:argv` — colon present but register half is empty."""
        with pytest.raises(ValueError, match="is not REGISTER:LABEL"):
            _parse_sources_sinks(":argv|system")

    def test_source_with_empty_label_raises(self):
        """`x0:` — label half is empty."""
        with pytest.raises(ValueError, match="is not REGISTER:LABEL"):
            _parse_sources_sinks("x0:|system")


# ----------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------
class TestEdgeCases:
    """Empty sides, dangling commas, trailing whitespace."""

    def test_empty_sources_left_side(self):
        """Empty left side parses to an empty sources list.

        The command layer treats "no sources" as a user error (it logs
        and aborts), but the parser itself should not raise — that's a
        higher-level policy decision.
        """
        sources, sinks = _parse_sources_sinks("|system")
        assert sources == []
        assert sinks == [TaintSink(symbol="system", arg_registers=())]

    def test_empty_sinks_right_side(self):
        """Empty right side parses to an empty sinks list (no exception)."""
        sources, sinks = _parse_sources_sinks("x0:argv|")
        assert sources == [TaintSource(register="x0", label="argv")]
        assert sinks == []

    def test_dangling_comma_in_sources_is_ignored(self):
        """Trailing `,` shouldn't manufacture an empty source entry."""
        sources, sinks = _parse_sources_sinks("x0:argv,|system")
        assert sources == [TaintSource(register="x0", label="argv")]
        assert sinks == [TaintSink(symbol="system", arg_registers=())]

    def test_sink_with_no_args_uses_default(self):
        """A bare `system` (no colon) means "use the default arg regs"."""
        _, sinks = _parse_sources_sinks("x0:argv|system")
        assert sinks[0].arg_registers == ()

    def test_sink_with_only_colon_treats_args_as_empty(self):
        """`system:` — colon but no args. Treated as no explicit args.

        This intentionally does NOT raise — the user signalled "no
        explicit args", which is the same as the bare-symbol case.
        """
        _, sinks = _parse_sources_sinks("x0:argv|system:")
        assert sinks == [TaintSink(symbol="system", arg_registers=())]


@pytest.mark.parametrize(("text", "expected"), [
    ("rdi:user", ("rdi", "user")),
    (" rdi : user ", ("rdi", "user")),
    ("rdi:a:b", ("rdi", "a:b")),
    ("stack:0:user", ("stack:0", "user")),
    ("stack:12: a:b", ("stack:12", "a:b")),
])
def test_source_names_a_register_or_a_stack_argument(text, expected):
    from ragnar_analysis_framework.analyses.taint import parse_source
    from ragnar_analysis_framework.headless.analysis_cli import _source

    source = parse_source(text)
    assert (source.register, source.label) == expected
    assert _source(text) == expected


@pytest.mark.parametrize("text", [
    "", "rdi", "rdi:", ":user", "stack:0", "stack:0:", "stack:user", "stack::user", "stack:-1:user",
])
def test_incomplete_source_is_rejected(text):
    import argparse

    from ragnar_analysis_framework.headless.analysis_cli import _source

    with pytest.raises(argparse.ArgumentTypeError, match="stack:N:LABEL"):
        _source(text)
