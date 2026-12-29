"""Unit tests for `analyses.taint_presets` — the vulnerability-class presets.

These tests are BN-less: they reuse the same synthetic-IL fakes the existing
`test_taint_analysis.py` uses (a fake `BinaryView` with `get_function_at`, a
list-shaped `_FakeFunction`, single-RET callees).  They double as
documentation of the preset semantics — read top to bottom they describe what
each vuln class catches and, importantly, what the POSITION semantics buy you.

Coverage:

* One positive register-flow case per shipped vuln class (command-injection,
  format-string, buffer-overflow): a seeded parameter flows register->register
  into the dangerous arg of the sink and produces a `Finding` with the right
  class + dangerous register.
* The key NEGATIVE position-semantics case: taint reaching a *non-format*
  arg of `printf` does NOT flag (proving we pin the format position, not "any
  arg").
* sprintf classification: a tainted sprintf FORMAT arg (arg1) reports
  format-string, NOT buffer-overflow — the two presets use different registers
  for sprintf and there is no longer a collision.
* The result object: `find_dangerous_flows` returns a `DangerousFlowResult`
  that is iterable and has a length; `truncated` is surfaced correctly.
* The report format: `format_findings` output contains class title, source,
  sink, fix-hint, and the standing memory caveat — and the clean "no dangerous
  flows" message when empty; truncation warning appears when `.truncated`.
* Preset registry plumbing (`get_preset`, unknown-class error).
* Default source seeding seeds the parameter registers as `"input"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.analyses.taint import TaintSource
from ragnar_analysis_framework.analyses.taint_presets import (
    INPUT_LABEL,
    DangerousFlowResult,
    Finding,
    PRESETS,
    VulnPreset,
    find_dangerous_flows,
    format_findings,
    get_preset,
)


# ----------------------------------------------------------------------
# Fakes — same shapes as test_taint_analysis.py.
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _make_reg_info(full_width: str, offset: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


# x86_64-shaped register table so default-arg resolution lands on rdi/rsi/...
# (only the regs the tests touch need full_width info for width propagation).
_X86_64_REGS = {
    "rdi": _make_reg_info("rdi", 0, 8),
    "rsi": _make_reg_info("rsi", 0, 8),
    "rdx": _make_reg_info("rdx", 0, 8),
    "rcx": _make_reg_info("rcx", 0, 8),
}


@dataclass
class _FakeFunction:
    """List-shaped IL stand-in (the `_build_inner` fallback treats it as IL)."""

    instructions: list
    name: str = "handle"
    start: int = 0x1000
    # `parameter_vars` drives default source seeding. Two recovered params
    # by default -> seed rdi, rsi.
    parameter_vars: tuple = ("arg1", "arg2")

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


@dataclass
class _Callee:
    """Single-RET fake callee (engine pops straight back to the caller)."""

    name: str
    start: int = 0x4000

    def __post_init__(self):
        self.symbol = SimpleNamespace(short_name=self.name)
        self._body = [_make_inst("LLIL_RET")]

    def __getitem__(self, i):
        return self._body[i]

    def __len__(self):
        return len(self._body)


def _make_bv(callees: dict[int, Any], arch_name: str = "x86_64") -> SimpleNamespace:
    return SimpleNamespace(
        arch=SimpleNamespace(name=arch_name, regs=_X86_64_REGS),
        get_function_at=lambda addr: callees.get(addr),
    )


def _call_program(callee_addr: int = 0x4000) -> list:
    """`CALL <const_ptr callee_addr>; RET` — the minimal sink-reaching body."""
    dest = _make_inst("LLIL_CONST_PTR", constant=callee_addr, size=8)
    return [
        _make_inst("LLIL_CALL", dest=dest, size=8),
        _make_inst("LLIL_RET"),
    ]


# ----------------------------------------------------------------------
# Preset registry plumbing.
# ----------------------------------------------------------------------
class TestPresetRegistry:
    def test_three_presets_shipped(self):
        assert set(PRESETS) == {
            "command-injection",
            "format-string",
            "buffer-overflow",
        }

    def test_get_preset_returns_the_preset(self):
        p = get_preset("command-injection")
        assert isinstance(p, VulnPreset)
        assert p.title == "Command Injection"
        # system's dangerous arg is position 0.
        assert ("system", 0) in p.sinks

    def test_get_preset_unknown_raises_with_help(self):
        with pytest.raises(KeyError) as exc:
            get_preset("sql-injection")
        # The error lists the available presets so a typo self-corrects.
        assert "command-injection" in str(exc.value)

    def test_buffer_overflow_has_no_gets_or_scanf(self):
        """gets/scanf are always-dangerous (not taint-flow); must not appear."""
        bo = get_preset("buffer-overflow")
        sink_symbols = {sym for sym, _ in bo.sinks}
        assert "gets" not in sink_symbols, (
            "gets is an always-dangerous function (not a taint-flow sink); "
            "it must not appear in buffer-overflow preset sinks"
        )
        assert "scanf" not in sink_symbols, (
            "scanf's arg0 is the FORMAT, not the destination buffer; "
            "it must not appear in buffer-overflow preset sinks"
        )

    def test_sprintf_not_in_buffer_overflow(self):
        """sprintf arg1 is the FORMAT, already in format-string; must not
        be in buffer-overflow (which would cause a collision)."""
        bo = get_preset("buffer-overflow")
        sink_symbols = {sym for sym, _ in bo.sinks}
        assert "sprintf" not in sink_symbols, (
            "sprintf belongs only in format-string (arg1 is the FORMAT); "
            "it must not appear in buffer-overflow sinks"
        )

    def test_buffer_overflow_sinks_are_copy_family(self):
        """buffer-overflow preset must contain only the copy family."""
        bo = get_preset("buffer-overflow")
        sink_symbols = {sym for sym, _ in bo.sinks}
        assert sink_symbols == {"strcpy", "strcat", "memcpy"}


# ----------------------------------------------------------------------
# One positive register-flow case per vuln class.
# ----------------------------------------------------------------------
class TestPositiveFlows:
    def test_command_injection_input_reaches_system(self):
        """Seeded rdi (param 1) flows into system(rdi) -> command-injection."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        body = _call_program()
        body[0].address = 0
        fn = _FakeFunction(body, start=0)

        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])

        assert isinstance(result, DangerousFlowResult)
        assert len(result) == 1
        f = result.findings[0]
        assert isinstance(f, Finding)
        assert f.preset.name == "command-injection"
        assert f.callee_name == "system"
        assert f.address == 0
        assert f.machine_address == 0
        assert f.caller_function_address == 0
        assert f.hit.callee_start == 0x4000
        assert "@ 0x0" in f.describe(fn)
        # system's dangerous arg (position 0) is rdi on x86_64.
        assert f.dangerous_register == "rdi"
        assert f.source_labels == frozenset({INPUT_LABEL})

    def test_format_string_input_reaches_printf_format_arg(self):
        """Tainted rdi == printf's FORMAT arg (position 0) -> format-string."""
        bv = _make_bv({0x4000: _Callee("printf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn, vuln_classes=["format-string"])

        assert len(result) == 1
        assert result.findings[0].preset.name == "format-string"
        assert result.findings[0].callee_name == "printf"
        assert result.findings[0].dangerous_register == "rdi"

    def test_buffer_overflow_input_reaches_strcpy_source(self):
        """Tainted rsi == strcpy's SOURCE arg (position 1) -> buffer-overflow.

        strcpy(dst, src) copies arg1 (src, rsi) into arg0 (dst, rdi).  The
        source operand is the dangerous one, so the preset watches rsi.  We
        seed two params (rdi, rsi) by default, so rsi carries 'input'.
        """
        bv = _make_bv({0x4000: _Callee("strcpy", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn, vuln_classes=["buffer-overflow"])

        assert len(result) == 1
        assert result.findings[0].preset.name == "buffer-overflow"
        assert result.findings[0].callee_name == "strcpy"
        # strcpy's SOURCE (position 1) is rsi on x86_64.
        assert result.findings[0].dangerous_register == "rsi"

    def test_all_presets_run_when_vuln_classes_none(self):
        """vuln_classes=None runs every preset (here: catches system)."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn)  # no vuln_classes -> all

        assert len(result) == 1
        assert result.findings[0].preset.name == "command-injection"


# ----------------------------------------------------------------------
# The key NEGATIVE case — position semantics.
# ----------------------------------------------------------------------
class TestPositionSemantics:
    def test_taint_in_nonformat_printf_arg_is_not_flagged(self):
        """Taint reaching printf's VALUE arg (rsi) — not the format arg — must
        NOT be flagged as a format-string bug.

        This is the whole point of pinning the format POSITION: `printf("%s",
        tainted)` is safe; only `printf(tainted)` is the bug.  We seed ONLY
        rsi (printf arg 1, a value arg) and leave rdi (the format arg) clean,
        then assert zero findings.
        """
        bv = _make_bv({0x4000: _Callee("printf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        # Explicit source: taint the VALUE arg (rsi), NOT the format arg (rdi).
        result = find_dangerous_flows(
            bv,
            fn,
            vuln_classes=["format-string"],
            sources=[TaintSource(register="rsi", label=INPUT_LABEL)],
        )

        assert len(result) == 0, (
            "tainting printf's value arg (rsi) must NOT flag a format-string "
            "bug; only the format arg (rdi) is dangerous"
        )

    def test_taint_in_format_arg_is_flagged(self):
        """Control for the negative above: tainting rdi (the format arg) DOES
        flag — proving the negative case isn't just 'nothing ever fires'."""
        bv = _make_bv({0x4000: _Callee("printf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(
            bv,
            fn,
            vuln_classes=["format-string"],
            sources=[TaintSource(register="rdi", label=INPUT_LABEL)],
        )

        assert len(result) == 1
        assert result.findings[0].dangerous_register == "rdi"


# ----------------------------------------------------------------------
# sprintf collision fix — format-string only, not buffer-overflow.
# ----------------------------------------------------------------------
class TestSprintfClassification:
    def test_tainted_sprintf_format_arg_reports_format_string(self):
        """A tainted sprintf FORMAT arg (rsi, position 1) must be classified
        as format-string, NOT buffer-overflow.

        sprintf(buf, fmt, ...): arg0 is the output buffer, arg1 is the FORMAT.
        The format-string preset correctly watches arg1 (rsi on x86_64).
        The buffer-overflow preset must NOT list sprintf at all so there is no collision and the classification is
        unambiguous.
        """
        bv = _make_bv({0x4000: _Callee("sprintf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        # Seed rsi only (the FORMAT arg) so we test exactly the format position.
        result = find_dangerous_flows(
            bv,
            fn,
            vuln_classes=["format-string"],
            sources=[TaintSource(register="rsi", label=INPUT_LABEL)],
        )

        assert len(result) == 1, (
            "tainted sprintf FORMAT arg (rsi) must produce a format-string finding"
        )
        f = result.findings[0]
        assert f.preset.name == "format-string"
        assert f.callee_name == "sprintf"
        assert f.dangerous_register == "rsi"

    def test_tainted_sprintf_format_not_in_buffer_overflow(self):
        """The same tainted sprintf FORMAT arg must NOT fire buffer-overflow."""
        bv = _make_bv({0x4000: _Callee("sprintf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        # Run buffer-overflow preset only, taint the FORMAT position.
        result = find_dangerous_flows(
            bv,
            fn,
            vuln_classes=["buffer-overflow"],
            sources=[TaintSource(register="rsi", label=INPUT_LABEL)],
        )

        assert len(result) == 0, (
            "sprintf arg1 (FORMAT) must NOT fire buffer-overflow; "
            "sprintf is not in the buffer-overflow preset"
        )

    def test_tainted_sprintf_output_buf_not_flagged(self):
        """Tainting sprintf's output BUFFER (rdi, arg0) must not fire either
        preset — arg0 is neither the dangerous SOURCE for overflow (that's the
        input data, not the dest), nor is it the FORMAT arg."""
        bv = _make_bv({0x4000: _Callee("sprintf", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(
            bv,
            fn,
            sources=[TaintSource(register="rdi", label=INPUT_LABEL)],
        )

        # rdi is sprintf's output buffer (arg0); not a dangerous sink position
        # for either format-string (arg1) or buffer-overflow (not listed).
        assert len(result) == 0


# ----------------------------------------------------------------------
# DangerousFlowResult object and truncation.
# ----------------------------------------------------------------------
class TestDangerousFlowResult:
    def test_result_is_iterable(self):
        """DangerousFlowResult supports `for f in result` iteration."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])

        findings_via_iter = list(result)
        assert len(findings_via_iter) == 1
        assert findings_via_iter[0].preset.name == "command-injection"

    def test_result_has_len(self):
        """DangerousFlowResult supports `len(result)`."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])
        assert len(result) == 1

    def test_result_truncated_false_by_default(self):
        """Results from a normal (not budget-hitting) run have truncated=False."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])
        assert result.truncated is False

    def test_truncated_true_when_step_budget_hit(self):
        """When max_steps is tiny the engine halts early; truncated must be True
        and the warning must appear in the formatted report."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())

        # max_steps=1 forces the engine to halt almost immediately.
        result = find_dangerous_flows(
            bv, fn, vuln_classes=["command-injection"], max_steps=1
        )

        assert result.truncated is True, (
            "max_steps=1 should trigger halted_at_step_budget on the TaintReport"
        )
        report_text = format_findings(result)
        assert "step budget" in report_text.lower(), (
            "truncation warning must appear in the report when truncated=True"
        )

    def test_format_findings_accepts_result_object(self):
        """format_findings accepts a DangerousFlowResult directly."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())
        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])

        text = format_findings(result, fn)
        assert "Command Injection" in text

    def test_format_findings_accepts_plain_list(self):
        """format_findings also accepts a plain list[Finding] for ergonomics."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())
        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])

        text = format_findings(result.findings, fn)
        assert "Command Injection" in text

    def test_format_findings_truncated_kwarg(self):
        """Passing truncated=True to format_findings adds the budget warning."""
        text = format_findings([], truncated=True)
        assert "step budget" in text.lower()


# ----------------------------------------------------------------------
# Report rendering.
# ----------------------------------------------------------------------
class TestReportFormatting:
    def test_report_contains_class_source_sink_fix(self):
        """The readable report names the class, source, sink, and fix."""
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn = _FakeFunction(_call_program())
        result = find_dangerous_flows(bv, fn, vuln_classes=["command-injection"])

        text = format_findings(result, fn)

        # Class title + sink + register in the header.
        assert "Command Injection" in text
        assert "system(rdi)" in text
        assert "@ <unknown> (IL index 0)" in text
        assert "0x4000" not in text
        # Enclosing function name.
        assert "handle" in text
        other_function = SimpleNamespace(start=0x2000, name="entry")
        finding_text = result.findings[0].describe(other_function)
        assert "in function 0x1000" in finding_text
        assert "in 'entry'" not in finding_text
        # Source line names the label.
        assert "input" in text
        # Why + fix lines present.
        assert "why:" in text
        assert "fix:" in text
        assert "execve" in text  # from the command-injection fix hint
        # Standing memory caveat is always appended.  Currently
        # register flows, direct memory flows, AND libc copy-summary flows
        # (strcpy/strncpy/strcat/memcpy) ARE tracked; the remaining caveat is
        # about sprintf/snprintf variadic-data taint (format expansion).
        assert "copy summary" in text.lower() or "string-op" in text.lower()

    def test_no_findings_message_is_clean(self):
        """Empty findings -> a clean 'no dangerous flows' line, plus caveat."""
        fn = _FakeFunction(_call_program())
        text = format_findings([], fn)
        assert "No dangerous flows found" in text
        assert "handle" in text
        # Caveat still present so a clean run isn't mistaken for 'proven safe'.
        assert "not a proof of" in text.lower() or "not detected yet" in text.lower()

    def test_exhaustive_caveat_in_report(self):
        """The 'not exhaustive' note must appear in the memory caveat."""
        text = format_findings([])
        assert "not exhaustive" in text.lower() or "not proof of safety" in text.lower()

    def test_command_injection_why_mentions_shell_and_direct_exec(self):
        """Command-injection why_dangerous must distinguish shell-exec
        (system/popen) from direct-exec (execve/execl*)."""
        p = get_preset("command-injection")
        why = p.why_dangerous.lower()
        assert "shell" in why, "why_dangerous must mention shell execution"
        assert ("program" in why or "execve" in why or "direct" in why), (
            "why_dangerous must distinguish direct-exec (execve/execl*) "
            "from shell-exec"
        )


# ----------------------------------------------------------------------
# Default source seeding.
# ----------------------------------------------------------------------
class TestDefaultSourceSeeding:
    def test_default_sources_seed_parameter_registers(self):
        """With 2 recovered params, the default seeds rdi + rsi as 'input'.

        Verified indirectly: a one-param function whose single param (rdi)
        flows into system fires; a strcpy whose SOURCE is rsi (param 2) only
        fires when 2 params are recovered.
        """
        # One recovered param -> only rdi seeded. system(rdi) still fires.
        bv = _make_bv({0x4000: _Callee("system", start=0x4000)})
        fn_one = _FakeFunction(_call_program(), parameter_vars=("arg1",))
        result = find_dangerous_flows(bv, fn_one, vuln_classes=["command-injection"])
        assert len(result) == 1

        # strcpy watches rsi (param 2). With only ONE param recovered, rsi is
        # NOT seeded -> no finding (proves seeding is param-count driven).
        bv2 = _make_bv({0x4000: _Callee("strcpy", start=0x4000)})
        fn_one_strcpy = _FakeFunction(_call_program(), parameter_vars=("arg1",))
        result2 = find_dangerous_flows(
            bv2, fn_one_strcpy, vuln_classes=["buffer-overflow"]
        )
        assert len(result2) == 0

    def test_unknown_param_count_seeds_full_arg_tuple(self):
        """parameter_vars absent -> seed the full arg tuple (conservative)."""
        bv = _make_bv({0x4000: _Callee("strcpy", start=0x4000)})
        # No parameter_vars attribute at all -> _parameter_count returns None.
        fn = _FakeFunction(_call_program())
        del fn.parameter_vars
        result = find_dangerous_flows(bv, fn, vuln_classes=["buffer-overflow"])
        # rsi is in the full tuple, so strcpy's source-arg fires.
        assert len(result) == 1
        assert result.findings[0].dangerous_register == "rsi"
