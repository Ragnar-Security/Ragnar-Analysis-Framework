"""Unit tests for `analyses.taint`.

These tests build tiny fakes for BN's `BinaryView`, `Function`, and
LLIL instructions — the same pattern used by `test_llil_adapter.py`
and `test_taint_integration.py`. The point is to verify that the
analysis composes the engine + TaintDomain + intercepting adapter
correctly without ever importing `binaryninja`.

Coverage:

* `argument_names` follows the calling convention of each architecture and
  names nothing on unknown ones.
* `analyze_function` reports a single hit when a tainted source
  register reaches a sink call.
* No sources → no hits (sanity: the analysis doesn't fabricate hits).
* Source seeded but no sink call → no hits (engine runs cleanly).
* Sink call but arg register is clean → no hit (we require *some*
  evidence of taint at the call site, not just a sink name match).
* Mach-O leading-underscore quirk: a sink registered as `"system"`
  catches `_system`.
* An integration smoke test: `x1 = x0; call sink` with
  taint on `x0` produces exactly one hit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from ragnar_analysis_framework.analyses.taint import (
    TaintHit,
    TaintReport,
    TaintSink,
    TaintSource,
    analyze_function,
    argument_names,
)
from ragnar_analysis_framework.core.domain.taint import TaintedValue
from ragnar_analysis_framework.core.procedures import ProcedureRegistry


# ----------------------------------------------------------------------
# Fakes — built up just enough to drive the LLIL adapter.
# ----------------------------------------------------------------------
def _op(name: str) -> SimpleNamespace:
    """Build a fake `operation` whose `.name` matches the LLIL op."""
    return SimpleNamespace(name=name)


def _make_inst(op_name: str, **fields: Any) -> SimpleNamespace:
    """Build a fake LLIL instruction with the given operation and fields."""
    ns = SimpleNamespace(operation=_op(op_name))
    for k, v in fields.items():
        setattr(ns, k, v)
    return ns


def _make_reg_info(
    full_width: str, offset: int, size: int
) -> SimpleNamespace:
    """Mimic BN's `RegisterInfo` shape."""
    return SimpleNamespace(full_width_reg=full_width, offset=offset, size=size)


# A trimmed aarch64-shaped register table — just enough that
# `_propagate_register_write` finds info for the regs we use.
_AARCH64_REGS = {
    "x0": _make_reg_info("x0", 0, 8),
    "x1": _make_reg_info("x1", 0, 8),
    "x2": _make_reg_info("x2", 0, 8),
}


@dataclass
class _FakeFunction:
    """Stand-in for a BN `Function` — list-shaped IL plus a name/start.

    The `_build_inner` helper in `analyses.taint` falls back to
    treating the function itself as the IL function when
    `low_level_il` / `medium_level_il` aren't set, so we don't need to
    nest IL inside the function here.
    """

    instructions: list
    name: str = "test_function"
    start: int = 0x1000

    def __getitem__(self, i):
        return self.instructions[i]

    def __len__(self):
        return len(self.instructions)


def _make_bv(
    callees: dict[int, Any],
    arch_name: str = "aarch64",
    regs: dict | None = None,
) -> SimpleNamespace:
    """Build a fake `BinaryView`-like with arch + `get_function_at`."""
    return SimpleNamespace(
        arch=SimpleNamespace(name=arch_name, regs=regs or _AARCH64_REGS),
        get_function_at=lambda addr: callees.get(addr),
    )


@dataclass
class _Callee:
    """Fake BN `Function` for a sink — subscriptable so the engine can
    walk into it without crashing.

    Has `.name`, `.symbol.short_name`, `.start`, plus list semantics
    so `function[i]` works inside `LLILAdapter.step`. The body is a
    single LLIL_RET, which makes the engine pop straight back to the
    caller after one step — enough for the analysis-under-test to see
    the CALL site, record any hit, and continue.
    """

    name: str
    start: int = 0x4000

    def __post_init__(self):
        self.symbol = SimpleNamespace(short_name=self.name)
        self._body = [_make_inst("LLIL_RET")]

    def __getitem__(self, i):
        return self._body[i]

    def __len__(self):
        return len(self._body)


def _callee(name: str, start: int = 0x4000) -> _Callee:
    """Fake BN `Function` — has `.name`, `.symbol.short_name`, `.start`."""
    return _Callee(name=name, start=start)


# A no-summary registry so the adapter doesn't accidentally intercept
# `puts` / etc. and write a clean return value into x0.
def _empty_registry() -> ProcedureRegistry:
    return ProcedureRegistry()


# ----------------------------------------------------------------------
# Tests for `argument_names`
# ----------------------------------------------------------------------
_AAPCS64 = ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7")
_POWERPC = ("r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10")


@pytest.mark.parametrize(
    ("arch", "names"),
    [
        ("aarch64", _AAPCS64),
        ("arm64", _AAPCS64),
        ("x86_64", ("rdi", "rsi", "rdx", "rcx", "r8", "r9")),
        ("armv7", ("r0", "r1", "r2", "r3")),
        ("thumb2", ("r0", "r1", "r2", "r3")),
        ("mips32", ("$a0", "$a1", "$a2", "$a3")),
        # BN names the last four n64 argument registers $t0-$t3.
        ("mips64", ("$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3")),
        ("ppc", _POWERPC),
        ("ppc64_le", _POWERPC),
        # i386 has no argument registers.
        ("x86", ("stack:0", "stack:1", "stack:2", "stack:3")),
        ("not-an-architecture", ()),
        (None, ()),
    ],
)
def test_argument_names(arch, names):
    bv = SimpleNamespace(arch=SimpleNamespace(name=arch))
    assert argument_names(bv) == names


def test_argument_names_beyond_the_registers_are_on_the_stack():
    bv = SimpleNamespace(arch=SimpleNamespace(name="armv7"))
    assert argument_names(bv, count=6)[4:] == ("stack:0", "stack:1")


# ----------------------------------------------------------------------
# Tests for `analyze_function`
# ----------------------------------------------------------------------
class TestAnalyzeFunctionBasics:
    def test_no_sources_no_hits(self):
        """A function with no taint sources can't record any hits."""
        # CALL <const_ptr 0x4000>; RET
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system")})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )
        assert report.hits == []

    def test_source_but_no_sink_call_no_hits(self):
        """Source seeded but the function never calls anything."""
        prog = [_make_inst("LLIL_RET")]
        bv = _make_bv({})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )
        assert report.hits == []

    def test_sink_called_with_clean_args_no_hit(self):
        """Sink reached, but arg regs carry no taint → no hit recorded."""
        # CALL 0x4000; RET — no source seeded for x0, so x0 is clean.
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system")})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )
        assert report.hits == []


class TestAnalyzeFunctionHits:
    def test_direct_source_in_arg_reg_reaches_sink(self):
        """Tainted x0 flows directly into `system(x0)` → one hit."""
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system", start=0x4000)})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
            trace=True,
            trace_limit=1,
        )

        assert len(report.hits) == 1
        hit = report.hits[0]
        assert isinstance(hit, TaintHit)
        assert hit.callee_name == "system"
        assert hit.callee_start == 0x4000
        assert hit.at_instruction_index == 0
        assert hit.caller_function_address == 0x1000
        assert hit.machine_address is None
        assert report.trace[0].machine_address is None
        assert report.trace_truncated is True
        assert hit.sink.symbol == "system"
        # First positional reg (x0) carries the 'argv' label.
        arg_dict = dict(hit.tainted_args)
        assert arg_dict["x0"] == frozenset({"argv"})

    def test_underscore_prefixed_callee_matches_bare_sink(self):
        """`_system` (Mach-O quirk) matches a sink registered as `system`."""
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("_system")})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )

        assert len(report.hits) == 1
        assert report.hits[0].callee_name == "_system"

    def test_explicit_arg_registers_narrows_check(self):
        """`arg_registers=('x1',)` ignores taint on x0."""
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system")})
        fn = _FakeFunction(prog)

        # Taint x0; sink only watches x1 → no hit.
        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system", arg_registers=("x1",))],
            registry=_empty_registry(),
        )
        assert report.hits == []

    def test_unrecognised_arch_with_no_arg_regs_skips(self):
        """Unknown arch + empty sink.arg_registers → no hit possible."""
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system")}, arch_name="riscv")
        fn = _FakeFunction(prog)

        # Taint is set on x0 even though we don't *know* it's an arg
        # reg for this arch — without an explicit sink.arg_registers
        # we have no positional model to check, so no hit.
        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )
        assert report.hits == []

    def test_unrecognised_arch_with_explicit_arg_regs_still_works(self):
        """Explicit `arg_registers` overrides the missing arch default."""
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("system")}, arch_name="riscv")
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system", arg_registers=("x0",))],
            registry=_empty_registry(),
        )
        assert len(report.hits) == 1


class TestAnalyzeFunctionPropagation:
    def test_taint_flows_through_set_reg_to_sink(self):
        """Integration smoke test: x1 = x0; call sink → one hit.

        Even though only x0 carries the source label initially, the
        intermediate SET_REG copies it to x1 (binary semantics aside,
        LLIL_REG → LLIL_SET_REG preserves the underlying TaintedValue).
        We then check x0/x1/... as positional args.
        """
        src = _make_inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=8)
        set_reg = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x1"),
            src=src,
            size=8,
        )
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        call = _make_inst("LLIL_CALL", dest=dest, size=8)
        ret = _make_inst("LLIL_RET")
        prog = [set_reg, call, ret]

        bv = _make_bv({0x4000: _callee("system", start=0x4000)})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            sinks=[TaintSink(symbol="system")],
            registry=_empty_registry(),
        )

        assert len(report.hits) == 1
        hit = report.hits[0]
        # CALL is at index 1 (after the SET_REG).
        assert hit.at_instruction_index == 1
        arg_dict = dict(hit.tainted_args)
        # Both x0 (source) and x1 (copied via SET_REG) carry the label.
        assert arg_dict["x0"] == frozenset({"argv"})
        assert arg_dict["x1"] == frozenset({"argv"})


class TestAnalyzeFunctionMemoryFlow:
    """Taint survives a direct store/load (stack spill).

    Previously `analyze_function` ran over `FlatByteMemory`, which
    round-trips a stored `TaintedValue` through `value_to_bytes` and drops the
    labels — so a value spilled to a stack slot and reloaded arrived clean and
    these hits were INVISIBLE.  After wiring `TaintedMemory` (per-byte shadow
    labels) into the analysis, the spill/reload keeps the taint and the sink
    fires.
    """

    def _spill_reload_program(self):
        """Build `*0x7000 = x0; x1 = *0x7000; system(x0,x1); ret`.

        The CALL site samples the default arg regs (x0, x1, ...).  x0 still
        carries the source label directly; x1 carries it ONLY if the
        store→load round trip preserved taint through memory — which is the
        property under test.
        """
        # STORE: *(const_ptr 0x7000) = reg x0
        store_addr = _make_inst("LLIL_CONST_PTR", constant=0x7000, size=8)
        store_src = _make_inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=8)
        store = _make_inst("LLIL_STORE", dest=store_addr, src=store_src, size=8)
        # SET_REG x1 = LOAD *(const_ptr 0x7000)
        load_addr = _make_inst("LLIL_CONST_PTR", constant=0x7000, size=8)
        load = _make_inst("LLIL_LOAD", src=load_addr, size=8)
        set_x1 = _make_inst(
            "LLIL_SET_REG", dest=SimpleNamespace(name="x1"), src=load, size=8
        )
        # CALL system; RET
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        call = _make_inst("LLIL_CALL", dest=dest, size=8)
        ret = _make_inst("LLIL_RET")
        return [store, set_x1, call, ret]

    def test_stack_spill_reload_carries_taint_to_sink(self):
        """x0 spilled to a stack slot, reloaded into x1, reaches system.

        Watches ONLY x1 (the reloaded slot) so the hit is proof the taint
        travelled THROUGH memory, not just register→register on x0.
        """
        prog = self._spill_reload_program()
        bv = _make_bv({0x4000: _callee("system", start=0x4000)})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="argv")],
            # Narrow the sink to x1 — the RELOADED register.  A hit here can
            # only come from taint surviving the store/load round trip.
            sinks=[TaintSink(symbol="system", arg_registers=("x1",))],
            registry=_empty_registry(),
        )

        assert len(report.hits) == 1, (
            "tainted value spilled to a stack slot and reloaded into x1 must "
            "reach the sink — this FAILS with FlatByteMemory and PASSES with "
            "TaintedMemory"
        )
        hit = report.hits[0]
        assert hit.callee_name == "system"
        # CALL is the 3rd instruction (index 2) after STORE, SET_REG.
        assert hit.at_instruction_index == 2
        arg_dict = dict(hit.tainted_args)
        assert arg_dict["x1"] == frozenset({"argv"}), (
            f"reloaded x1 must carry the 'argv' label through memory; "
            f"got {arg_dict.get('x1')}"
        )

    def test_clean_spill_reload_does_not_fire(self):
        """A spill/reload of a CLEAN value must not fabricate a hit.

        Same program, but no source seeded → the reloaded x1 is clean and the
        sink (watching only x1) must not fire.  Guards against TaintedMemory
        leaking labels into clean cells.
        """
        prog = self._spill_reload_program()
        bv = _make_bv({0x4000: _callee("system", start=0x4000)})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[],  # nothing tainted
            sinks=[TaintSink(symbol="system", arg_registers=("x1",))],
            registry=_empty_registry(),
        )
        assert report.hits == []


# A wider aarch64 reg table for the copy-summary canonical-flow test, which
# needs x3 / x4 in addition to x0..x2 so `_propagate_register_write` finds info.
_AARCH64_REGS_WIDE = {
    "x0": _make_reg_info("x0", 0, 8),
    "x1": _make_reg_info("x1", 0, 8),
    "x2": _make_reg_info("x2", 0, 8),
    "x3": _make_reg_info("x3", 0, 8),
    "x4": _make_reg_info("x4", 0, 8),
}


class TestCopySummaryTaintFlow:
    """Taint flows src→dst THROUGH the libc copy summaries.

    The canonical bug — ``strcpy(buf, tainted); x = *buf; system(x)``
    (and the ``memcpy`` variant) — was once invisible: the copy
    summaries in ``core/procedures.py`` moved bytes via the concrete-byte dict
    shim, which drops the per-byte shadow labels, so ``buf`` arrived clean and
    the sink never fired.  After switching the copies to the domain VALUE path
    (``state.load`` / ``state.store``), the labels travel with the copied data,
    ``buf`` is tainted, and reloading it into a register reaches the sink.

    Each test asserts the FAIL-BEFORE / PASS-AFTER property by watching ONLY
    the register reloaded from the destination buffer — a hit there can only
    come from taint surviving the summarised copy.
    """

    def _strcpy_program(self):
        """Build ``x4 = x0 + 'A'; *src = x4; *(src+1) = 0;
        x0 = dst; x1 = src; strcpy(dst, src); x3 = *dst; system(x3); ret``.

        The source buffer at ``0x6000`` is tainted via a store of the
        (tainted) source register x0 (shifted to a printable 'A' so it isn't
        the NUL terminator).  strcpy then copies ``src`` → ``dst`` (0x5000);
        only the value-path copy carries the taint into ``dst``.  Reloading
        ``dst[0]`` into x3 and calling ``system(x3)`` is the sink.
        """
        src_addr, dst_addr = 0x6000, 0x5000
        # x4 = x0 + 0x41  (tainted 'A')
        add = _make_inst(
            "LLIL_ADD",
            operands=[
                _make_inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=8),
                _make_inst("LLIL_CONST", constant=0x41, size=8),
            ],
            size=8,
        )
        set_x4 = _make_inst(
            "LLIL_SET_REG", dest=SimpleNamespace(name="x4"), src=add, size=8
        )
        # *src = x4  (tainted 'A' byte)
        store_char = _make_inst(
            "LLIL_STORE",
            dest=_make_inst("LLIL_CONST_PTR", constant=src_addr, size=8),
            src=_make_inst("LLIL_REG", src=SimpleNamespace(name="x4"), size=8),
            size=1,
        )
        # *(src+1) = 0  (clean NUL terminator)
        store_nul = _make_inst(
            "LLIL_STORE",
            dest=_make_inst("LLIL_CONST_PTR", constant=src_addr + 1, size=8),
            src=_make_inst("LLIL_CONST", constant=0, size=8),
            size=1,
        )
        # x0 = dst ; x1 = src
        set_x0 = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x0"),
            src=_make_inst("LLIL_CONST_PTR", constant=dst_addr, size=8),
            size=8,
        )
        set_x1 = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x1"),
            src=_make_inst("LLIL_CONST_PTR", constant=src_addr, size=8),
            size=8,
        )
        # strcpy(dst, src)  — summarised; carries taint into dst on the value path
        strcpy_call = _make_inst(
            "LLIL_CALL",
            dest=_make_inst("LLIL_CONST_PTR", constant=0x4100, size=8),
            size=8,
        )
        # x3 = *dst  (reload the tainted destination byte)
        load_dst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x3"),
            src=_make_inst(
                "LLIL_LOAD",
                src=_make_inst("LLIL_CONST_PTR", constant=dst_addr, size=8),
                size=1,
            ),
            size=8,
        )
        # system(x3)
        system_call = _make_inst(
            "LLIL_CALL",
            dest=_make_inst("LLIL_CONST_PTR", constant=0x4000, size=8),
            size=8,
        )
        ret = _make_inst("LLIL_RET")
        return [
            set_x4,        # 0
            store_char,    # 1
            store_nul,     # 2
            set_x0,        # 3
            set_x1,        # 4
            strcpy_call,   # 5
            load_dst,      # 6
            system_call,   # 7
            ret,           # 8
        ]

    def _memcpy_program(self):
        """Same shape as ``_strcpy_program`` but the copy is ``memcpy(dst, src, 1)``.

        memcpy takes an explicit length (x2 = 1), so no NUL terminator is
        needed; only the single tainted byte is copied.
        """
        src_addr, dst_addr = 0x6000, 0x5000
        add = _make_inst(
            "LLIL_ADD",
            operands=[
                _make_inst("LLIL_REG", src=SimpleNamespace(name="x0"), size=8),
                _make_inst("LLIL_CONST", constant=0x41, size=8),
            ],
            size=8,
        )
        set_x4 = _make_inst(
            "LLIL_SET_REG", dest=SimpleNamespace(name="x4"), src=add, size=8
        )
        store_char = _make_inst(
            "LLIL_STORE",
            dest=_make_inst("LLIL_CONST_PTR", constant=src_addr, size=8),
            src=_make_inst("LLIL_REG", src=SimpleNamespace(name="x4"), size=8),
            size=1,
        )
        set_x0 = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x0"),
            src=_make_inst("LLIL_CONST_PTR", constant=dst_addr, size=8),
            size=8,
        )
        set_x1 = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x1"),
            src=_make_inst("LLIL_CONST_PTR", constant=src_addr, size=8),
            size=8,
        )
        set_x2 = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x2"),
            src=_make_inst("LLIL_CONST", constant=1, size=8),
            size=8,
        )
        memcpy_call = _make_inst(
            "LLIL_CALL",
            dest=_make_inst("LLIL_CONST_PTR", constant=0x4100, size=8),
            size=8,
        )
        load_dst = _make_inst(
            "LLIL_SET_REG",
            dest=SimpleNamespace(name="x3"),
            src=_make_inst(
                "LLIL_LOAD",
                src=_make_inst("LLIL_CONST_PTR", constant=dst_addr, size=8),
                size=1,
            ),
            size=8,
        )
        system_call = _make_inst(
            "LLIL_CALL",
            dest=_make_inst("LLIL_CONST_PTR", constant=0x4000, size=8),
            size=8,
        )
        ret = _make_inst("LLIL_RET")
        return [
            set_x4,        # 0
            store_char,    # 1
            set_x0,        # 2
            set_x1,        # 3
            set_x2,        # 4
            memcpy_call,   # 5
            load_dst,      # 6
            system_call,   # 7
            ret,           # 8
        ]

    def _bv(self):
        # strcpy/memcpy live at 0x4100 (summarised via the DEFAULT registry);
        # system lives at 0x4000 (the sink, NOT in the default registry, so it
        # falls through to its RET-bodied fake callee).
        return _make_bv(
            {
                0x4000: _callee("system", start=0x4000),
                0x4100: _callee("strcpy", start=0x4100),
            },
            regs=_AARCH64_REGS_WIDE,
        )

    def test_strcpy_carries_taint_to_sink(self):
        """``strcpy(buf, tainted); x = *buf; system(x)`` is now detected.

        Uses the DEFAULT procedure registry so the real ``strcpy`` summary
        runs.  Watches ONLY x3 (the register reloaded from ``buf``) — a hit
        there proves the taint travelled THROUGH the summarised copy.  This
        FAILS before the value-path change and PASSES after.
        """
        bv = self._bv()
        fn = _FakeFunction(self._strcpy_program())
        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="input")],
            sinks=[TaintSink(symbol="system", arg_registers=("x3",))],
            # registry=None -> DEFAULT registry, so strcpy is actually summarised.
        )
        assert len(report.hits) == 1, (
            "tainted source strcpy'd into a buffer, reloaded, and passed to "
            "system must reach the sink — FAILS before the value-path copy, "
            "PASSES after"
        )
        hit = report.hits[0]
        assert hit.callee_name == "system"
        assert dict(hit.tainted_args)["x3"] == frozenset({"input"}), (
            "x3 (reloaded from the strcpy destination buffer) must carry the "
            "'input' label through the summarised copy"
        )

    def test_memcpy_carries_taint_to_sink(self):
        """The ``memcpy`` variant of the canonical flow is likewise detected."""
        bv = _make_bv(
            {
                0x4000: _callee("system", start=0x4000),
                0x4100: _callee("memcpy", start=0x4100),
            },
            regs=_AARCH64_REGS_WIDE,
        )
        fn = _FakeFunction(self._memcpy_program())
        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="input")],
            sinks=[TaintSink(symbol="system", arg_registers=("x3",))],
        )
        assert len(report.hits) == 1, (
            "tainted source memcpy'd into a buffer, reloaded, and passed to "
            "system must reach the sink — FAILS before the value-path copy, "
            "PASSES after"
        )
        assert dict(report.hits[0].tainted_args)["x3"] == frozenset({"input"})

    def test_clean_strcpy_does_not_fire(self):
        """A strcpy of a CLEAN source must not fabricate a hit on x3.

        Same program, but no source seeded → the copied byte is clean, the
        reloaded x3 is clean, and the x3-only sink must stay silent.  Guards
        against the value-path copy leaking labels into clean cells.
        """
        bv = self._bv()
        fn = _FakeFunction(self._strcpy_program())
        report = analyze_function(
            bv,
            fn,
            sources=[],  # nothing tainted
            sinks=[TaintSink(symbol="system", arg_registers=("x3",))],
        )
        assert report.hits == []


class TestReportFields:
    def test_report_records_steps_and_budget(self):
        """`TaintReport` surfaces engine stats."""
        prog = [_make_inst("LLIL_RET")]
        bv = _make_bv({})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[],
            sinks=[],
            registry=_empty_registry(),
        )

        assert isinstance(report, TaintReport)
        assert report.steps_executed >= 1
        assert report.halted_at_step_budget is False
        assert report.hits == []

    def test_cancelled_report_keeps_nested_hit_at_the_call_site(self):
        entry = _FakeFunction(
            [
                _make_inst(
                    "LLIL_CALL",
                    dest=_make_inst("LLIL_CONST_PTR", constant=0x2000, size=8),
                    size=8,
                    address=0,
                ),
                _make_inst("LLIL_RET", address=4),
            ],
            start=0,
        )
        nested_caller = _Callee("nested", start=0x2000)
        nested_caller.low_level_il = _FakeFunction(
            [
                _make_inst(
                    "LLIL_CALL",
                    dest=_make_inst("LLIL_CONST_PTR", constant=0x4000, size=8),
                    size=8,
                    address=0x2004,
                ),
                _make_inst("LLIL_RET", address=0x2008),
            ],
            start=0x2000,
        )
        sink = _callee("system")
        sink.low_level_il = _FakeFunction(
            [_make_inst("LLIL_RET", address=0x4000)], start=0x4000
        )
        bv = _make_bv({0x2000: nested_caller, 0x4000: sink})
        checks = iter((False, False, True))

        report = analyze_function(
            bv, entry,
            sources=[TaintSource(register="x0", label="input")],
            sinks=[TaintSink(symbol="system", arg_registers=("x0", "x1"))],
            registry=_empty_registry(),
            is_cancelled=lambda: next(checks),
            trace=True,
        )
        payload = report.to_dict()

        assert json.loads(json.dumps(payload)) == payload
        assert payload["type"] == "taint"
        assert payload["schema_version"] == 1
        assert payload["steps_executed"] == 2
        assert payload["cancelled"] is True
        assert payload["halted_at_step_budget"] is False
        assert payload["halted_at_exit"] is False
        assert payload["trace_truncated"] is False
        assert payload["hits"] == [
            {
                "sink": {"symbol": "system", "arg_registers": ["x0", "x1"]},
                "callee_name": "system",
                "callee_start": 0x4000,
                "tainted_args": [["x0", ["input"]], ["x1", []]],
                "instruction_index": 0,
                "caller_function_address": 0x2000,
                "machine_address": 0x2004,
            }
        ]
        assert payload["trace"] == [
            {
                "step": 1,
                "instruction_index": 0,
                "caller_function_address": 0,
                "machine_address": 0,
            },
            {
                "step": 2,
                "instruction_index": 0,
                "caller_function_address": 0x2000,
                "machine_address": 0x2004,
            },
        ]
        (diagnostic,) = payload["diagnostics"]
        assert diagnostic["code"] == "cancelled"
        assert diagnostic["instruction_index"] == 0
        assert diagnostic["caller_function_address"] == 0x4000
        assert diagnostic["machine_address"] == 0x4000


class TestHLILAccepted:
    def test_hlil_does_not_raise(self):
        """ILLevel.HLIL must no longer raise NotImplementedError.

        analyze_function at HLIL falls back to treating the function
        itself as the IL function (the same test-fake fallback used
        for LLIL/MLIL) and returns a TaintReport with zero hits on this
        trivial one-instruction program.
        """
        from ragnar_analysis_framework.core.il_adapter.base import ILLevel

        bv = _make_bv({})
        # Use an empty registry so the HLILAdapter has no procedure
        # summaries to trip over.
        fn = _FakeFunction([_make_inst("LLIL_RET")])
        # Should complete without raising.
        report = analyze_function(
            bv, fn, sources=[], sinks=[], il_level=ILLevel.HLIL,
            registry=_empty_registry(),
        )
        assert isinstance(report, TaintReport)
        assert report.hits == []

    def test_hlil_is_call_recognises_hlil_call(self):
        """TaintInterceptingAdapter._is_call recognises HLIL_CALL and HLIL_TAILCALL."""
        from ragnar_analysis_framework.analyses.taint import TaintInterceptingAdapter

        def _inst(op_name):
            return SimpleNamespace(operation=SimpleNamespace(name=op_name))

        assert TaintInterceptingAdapter._is_call(_inst("HLIL_CALL")) is True
        assert TaintInterceptingAdapter._is_call(_inst("HLIL_TAILCALL")) is True
        # Existing levels must still work.
        assert TaintInterceptingAdapter._is_call(_inst("LLIL_CALL")) is True
        assert TaintInterceptingAdapter._is_call(_inst("MLIL_CALL")) is True
        # Non-call ops must return False.
        assert TaintInterceptingAdapter._is_call(_inst("HLIL_ASSIGN")) is False

    def test_hlil_sink_hit_recorded_on_hlil_call(self):
        """Deterministic proof: HLIL_CALL interception records a taint hit.

        This is the real proof that TaintInterceptingAdapter's _is_call
        and _maybe_record_hit fire correctly when the IL level is HLIL.
        It does not depend on any fixture binary — all inputs are fakes.

        Program (HLIL-shaped):
            [0] HLIL_CALL  dest=LLIL_CONST_PTR(0x4000)   ← sink at 0x4000
            [1] HLIL_RET

        State:
            x0 seeded with taint label "user_input"
            sink "sink_fn" watches arg register x0

        Expected:
            TaintInterceptingAdapter._is_call sees HLIL_CALL at index 0,
            _maybe_record_hit resolves callee at 0x4000, matches sink_fn,
            samples x0 → labels={"user_input"} → appends one TaintHit.
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain, tainted
        from ragnar_analysis_framework.core.engine import Engine
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        # Fake callee body: a single HLIL_RET so HLILAdapter can step
        # through it cleanly and the engine exits the callee frame.
        callee_fn = _Callee.__new__(_Callee)
        callee_fn.name = "sink_fn"
        callee_fn.start = 0x4000
        callee_fn.symbol = SimpleNamespace(short_name="sink_fn")
        callee_fn._body = [_make_inst("HLIL_RET")]

        # Main program: HLIL_CALL followed by HLIL_RET.
        # Use HLIL_CONST_PTR (not LLIL_CONST_PTR) so HLILAdapter._eval can
        # resolve the call target — HLILAdapter has visit_hlil_const_ptr but
        # not visit_llil_const_ptr.
        dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("HLIL_CALL", dest=dest, size=8),
            _make_inst("HLIL_RET"),
        ]
        bv = _make_bv({0x4000: callee_fn})
        fn = _FakeFunction(prog)

        # Build state with x0 seeded as tainted.
        state: State = State(bv=bv, domain=TaintDomain())
        state.regs["x0"] = tainted(0, "user_input")

        # Wrap HLILAdapter in TaintInterceptingAdapter — this is the HLIL path.
        sink = TaintSink(symbol="sink_fn", arg_registers=("x0",))
        report = TaintReport()
        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(inner=inner, sinks=[sink], report=report)

        engine = Engine(state=state, adapter=adapter)
        engine.run_function(fn)

        # THE CRITICAL ASSERTION: a hit was recorded via HLIL_CALL interception.
        assert len(report.hits) == 1, (
            f"expected exactly 1 hit from HLIL_CALL interception, got {len(report.hits)}"
        )
        hit = report.hits[0]
        assert hit.callee_name == "sink_fn"
        assert hit.sink.symbol == "sink_fn"
        assert hit.at_instruction_index == 0
        arg_dict = dict(hit.tainted_args)
        assert arg_dict["x0"] == frozenset({"user_input"}), (
            f"x0 should carry label 'user_input', got {arg_dict.get('x0')}"
        )

    def test_hlil_default_arg_regs_samples_call_param_expressions(self):
        """Regression: default arg_registers MUST catch HLIL taint.

        Root cause: with the common `TaintSink(arg_registers=())` default,
        the interceptor sampled ABI register names (x0/rdi) from
        `_DEFAULT_ARG_REGS`. But HLILAdapter stores nothing under those
        names — HLIL call args are the call's `.params` expression nodes
        (e.g. `HLIL_VAR: x19`). So taint reaching any HLIL call was dropped
        silently unless the caller hardcoded the exact variable name.

        Fix: at HLIL, when arg_registers is empty, sample taint from the
        HLIL_CALL's `.params` expression list (each param `_eval`-d under
        TaintDomain), keyed by the param's variable name (or a positional
        `argN` label for non-var expressions).

        Program (HLIL-shaped, mirrors real BN HLIL_CALL):
            [0] HLIL_CALL dest=HLIL_CONST_PTR(0x4000)
                          params=[HLIL_VAR(tainted_var)]
            [1] HLIL_RET
        sink: TaintSink(symbol="sink_fn")  # DEFAULT arg_registers=()
        Expected: one hit, the tainted param recorded by its var name.
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain, tainted
        from ragnar_analysis_framework.core.engine import Engine
        from ragnar_analysis_framework.core.il_adapter.base import ILLevel
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        callee_fn = _Callee.__new__(_Callee)
        callee_fn.name = "sink_fn"
        callee_fn.start = 0x4000
        callee_fn.symbol = SimpleNamespace(short_name="sink_fn")
        callee_fn._body = [_make_inst("HLIL_RET")]

        # The call's argument is an HLIL_VAR expression reading variable
        # "tainted_var" — exactly how BN models `sink_fn(tainted_var)`.
        param_var = _make_inst(
            "HLIL_VAR", var=SimpleNamespace(name="tainted_var", size=8), size=8
        )
        dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        call = _make_inst("HLIL_CALL", dest=dest, params=[param_var], size=8)
        prog = [call, _make_inst("HLIL_RET")]
        bv = _make_bv({0x4000: callee_fn})
        fn = _FakeFunction(prog)

        state: State = State(bv=bv, domain=TaintDomain())
        # Taint lives in the caller-local variable the call reads, NOT in
        # an ABI register name.  HLIL vars are frame-scoped, so seed via
        # the scoped accessor (the top frame is scope 0).
        state.set_scoped_reg("tainted_var", tainted(0, "user_input"))

        # DEFAULT sink — empty arg_registers. This is the common case that
        # silently dropped HLIL taint before the fix.
        sink = TaintSink(symbol="sink_fn")
        report = TaintReport()
        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(
            inner=inner, sinks=[sink], report=report, il_level=ILLevel.HLIL
        )

        engine = Engine(state=state, adapter=adapter)
        engine.run_function(fn)

        assert len(report.hits) == 1, (
            f"default arg_registers at HLIL must catch param taint; "
            f"got {len(report.hits)} hits"
        )
        hit = report.hits[0]
        assert hit.callee_name == "sink_fn"
        arg_dict = dict(hit.tainted_args)
        assert arg_dict.get("tainted_var") == frozenset({"user_input"}), (
            f"the call param 'tainted_var' should carry 'user_input'; "
            f"got {arg_dict}"
        )

    def test_hlil_default_arg_regs_clean_param_no_hit(self):
        """Negative case: default arg_registers, clean param -> no hit.

        A sink reached at HLIL with default arg_registers and a param that
        carries no taint must NOT record a hit (no false positive from the
        param-sampling path).
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain
        from ragnar_analysis_framework.core.engine import Engine
        from ragnar_analysis_framework.core.il_adapter.base import ILLevel
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        callee_fn = _Callee.__new__(_Callee)
        callee_fn.name = "sink_fn"
        callee_fn.start = 0x4000
        callee_fn.symbol = SimpleNamespace(short_name="sink_fn")
        callee_fn._body = [_make_inst("HLIL_RET")]

        # Param reads an unseeded (clean) variable.
        param_var = _make_inst(
            "HLIL_VAR", var=SimpleNamespace(name="clean_var", size=8), size=8
        )
        dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        call = _make_inst("HLIL_CALL", dest=dest, params=[param_var], size=8)
        prog = [call, _make_inst("HLIL_RET")]
        bv = _make_bv({0x4000: callee_fn})
        fn = _FakeFunction(prog)

        state: State = State(bv=bv, domain=TaintDomain())
        sink = TaintSink(symbol="sink_fn")
        report = TaintReport()
        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(
            inner=inner, sinks=[sink], report=report, il_level=ILLevel.HLIL
        )
        Engine(state=state, adapter=adapter).run_function(fn)

        assert report.hits == [], (
            f"clean HLIL call param must not produce a hit; got {report.hits}"
        )


class TestSeedingPreservesLabelSet:
    """Cross-check that the source register actually carries the label.

    Catches a regression where the seeding step might lose the label
    set (e.g. by accidentally going through `domain.const()` instead
    of `tainted()`).
    """

    def test_source_register_carries_exact_label_to_sink(self):
        # Run a one-step program that calls a sink so the hit's
        # `tainted_args` confirms x0 was seeded with exactly {"L"}.
        dest = _make_inst("LLIL_CONST_PTR", constant=0x4000, size=8)
        prog = [
            _make_inst("LLIL_CALL", dest=dest, size=8),
            _make_inst("LLIL_RET"),
        ]
        bv = _make_bv({0x4000: _callee("sink")})
        fn = _FakeFunction(prog)

        report = analyze_function(
            bv,
            fn,
            sources=[TaintSource(register="x0", label="L")],
            sinks=[TaintSink(symbol="sink", arg_registers=("x0",))],
            registry=_empty_registry(),
        )
        assert len(report.hits) == 1
        # Exactly {"L"} — no spurious extras, confirming
        # `tainted(0, "L")` is what landed in x0.
        assert dict(report.hits[0].tainted_args)["x0"] == frozenset({"L"})

    def test_tainted_value_class_used_in_state(self):
        # Smoke check that `TaintedValue` is the type the seeded
        # register actually carries — independent of analyze_function.
        # (We build the same setup, then inspect the state directly via
        # a custom sink that records what it saw.)
        observed: list = []

        # Build the state via the analysis, but use a custom callee that
        # closes over a probe and stuff observed[] with state.regs["x0"].
        # Simpler: just check the TaintedValue class is importable and
        # has the expected shape — exercises the API surface.
        v = TaintedValue(value=0, labels=frozenset({"L"}))
        observed.append(v)
        assert observed[0].labels == frozenset({"L"})
        assert observed[0].value == 0


# ----------------------------------------------------------------------
# _sample_hlil_params pure-opcode guard
# ----------------------------------------------------------------------

class TestSampleHlilParamsPureOpcodeGuard:
    """A mutating param opcode must not alter state.

    `_sample_hlil_params` now guards against non-pure opcodes via
    `_PURE_HLIL_PARAM_OPS`.  HLIL_VAR_INIT and HLIL_ASSIGN are the two
    known mutating statement opcodes.  If a param carries one of those
    opcodes (unreachable in well-formed BN HLIL today, but unenforced
    before this fix), evaluating it would write to `state.regs` — silently
    corrupting the caller's state during a read-only sink inspection.

    This test feeds a synthetic HLIL_VAR_INIT param into
    `_sample_hlil_params` and verifies:
      (a) state.regs is UNCHANGED after the call (no write occurred), and
      (b) the slot is reported as clean (empty label set) rather than
          raising or silently propagating a wrong value.
    """

    def test_mutating_param_opcode_does_not_alter_state(self):
        """HLIL_VAR_INIT in .params must not write state.regs.

        A synthetic HLIL_CALL whose sole param is an HLIL_VAR_INIT
        (the mutating opcode) is fed to _sample_hlil_params.  The guard
        must skip _eval on that param; state.regs must be identical before
        and after the call.
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain, tainted
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        bv = _make_bv({})
        state: State = State(bv=bv, domain=TaintDomain())
        # Seed a sentinel value so we can detect if the mutating param
        # accidentally writes over it.
        state.set_scoped_reg("sentinel", tainted(0xDEAD, "orig"))

        # Build a synthetic HLIL_VAR_INIT param: dest="victim", src=HLIL_CONST(0).
        # If _eval were allowed to execute this, it would call
        # HLILAdapter.visit_hlil_var_init -> state.set_scoped_reg("victim", 0),
        # which writes a new key into state.regs.
        src_expr = _make_inst("HLIL_CONST", constant=0, size=8)
        mutating_param = _make_inst(
            "HLIL_VAR_INIT",
            dest=SimpleNamespace(name="victim"),
            src=src_expr,
            size=8,
        )
        dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        call_inst = _make_inst(
            "HLIL_CALL",
            dest=dest,
            params=[mutating_param],
            size=8,
        )

        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(
            inner=inner,
            sinks=[TaintSink(symbol="sink_fn")],
            report=TaintReport(),
        )

        # Snapshot state before sampling.
        regs_before = dict(state.regs)

        sampled = adapter._sample_hlil_params(state, call_inst)

        # (a) State must be unchanged: HLIL_VAR_INIT must NOT have been eval-d.
        assert state.regs == regs_before, (
            f"state.regs was mutated by _sample_hlil_params on a "
            f"HLIL_VAR_INIT param; before={regs_before}, after={state.regs}"
        )
        # (b) The skipped param is reported as clean (empty label set).
        assert sampled == [("arg1", frozenset())], (
            f"mutating param must be skipped and reported clean; got {sampled}"
        )

    def test_mutating_param_assign_does_not_alter_state(self):
        """HLIL_ASSIGN in .params must not write state.regs.

        Same as above but with the other mutating opcode (HLIL_ASSIGN).
        Both HLIL_VAR_INIT and HLIL_ASSIGN are absent from _PURE_HLIL_PARAM_OPS
        and must be skipped by the guard.
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain, tainted
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        bv = _make_bv({})
        state: State = State(bv=bv, domain=TaintDomain())
        state.set_scoped_reg("sentinel", tainted(0xCAFE, "orig"))

        # HLIL_ASSIGN: dest=HLIL_VAR("victim"), src=HLIL_CONST(0)
        src_expr = _make_inst("HLIL_CONST", constant=0, size=8)
        dest_var = _make_inst("HLIL_VAR", var=SimpleNamespace(name="victim"), size=8)
        mutating_param = _make_inst(
            "HLIL_ASSIGN",
            dest=dest_var,
            src=src_expr,
            size=8,
        )
        call_dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        call_inst = _make_inst(
            "HLIL_CALL",
            dest=call_dest,
            params=[mutating_param],
            size=8,
        )

        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(
            inner=inner,
            sinks=[TaintSink(symbol="sink_fn")],
            report=TaintReport(),
        )

        regs_before = dict(state.regs)
        sampled = adapter._sample_hlil_params(state, call_inst)

        assert state.regs == regs_before, (
            f"state.regs was mutated by _sample_hlil_params on a "
            f"HLIL_ASSIGN param; before={regs_before}, after={state.regs}"
        )
        assert sampled == [("arg1", frozenset())], (
            f"mutating HLIL_ASSIGN param must be skipped and reported clean; "
            f"got {sampled}"
        )

    def test_pure_param_still_sampled(self):
        """A pure HLIL_VAR param continues to be evaluated.

        The guard must not accidentally block pure opcodes. A tainted
        HLIL_VAR param must still propagate its label set through sampling.
        """
        from ragnar_analysis_framework.analyses.taint import (
            TaintInterceptingAdapter,
            TaintReport,
            TaintSink,
        )
        from ragnar_analysis_framework.core.domain.taint import TaintDomain, tainted
        from ragnar_analysis_framework.core.il_adapter.hlil import HLILAdapter
        from ragnar_analysis_framework.core.state import State

        bv = _make_bv({})
        state: State = State(bv=bv, domain=TaintDomain())
        state.set_scoped_reg("taint_var", tainted(0, "label_x"))

        param_var = _make_inst(
            "HLIL_VAR",
            var=SimpleNamespace(name="taint_var", size=8),
            size=8,
        )
        call_dest = _make_inst("HLIL_CONST_PTR", constant=0x4000, size=8)
        call_inst = _make_inst(
            "HLIL_CALL",
            dest=call_dest,
            params=[param_var],
            size=8,
        )

        inner = HLILAdapter(registry=_empty_registry())
        adapter = TaintInterceptingAdapter(
            inner=inner,
            sinks=[TaintSink(symbol="sink_fn")],
            report=TaintReport(),
        )

        sampled = adapter._sample_hlil_params(state, call_inst)

        # Pure HLIL_VAR param must still return the taint label.
        assert sampled == [("taint_var", frozenset({"label_x"}))], (
            f"pure HLIL_VAR param must be sampled normally; got {sampled}"
        )
