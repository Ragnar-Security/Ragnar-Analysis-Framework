"""Coverage-gap unit tests for `analyses.ml.features`.

Two contracts not covered by `test_features_helpers.py`:

* `extract_binary_features` must isolate per-function exceptions: a
  single pathological function must not abort the whole-binary sweep.
* `features_to_dict` / JSON round-trip must survive populated nested
  histograms (existing tests only cover empty histograms).

This module must NOT import `binaryninja` — these are pure unit tests
that fake the BN seams.
"""

from __future__ import annotations

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.analyses.ml import features as features_module
from ragnar_analysis_framework.analyses.ml.features import (
    FunctionFeatures,
    extract_binary_features,
    extract_function_features,
    features_to_dict,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _BadFunction:
    """Raises on any attribute access used by `extract_function_features`.

    `extract_function_features` reaches for `function.view` first, so a
    descriptor that blows up on that single attribute is enough to make
    the per-function extraction fail. The whole-binary sweep should
    catch the exception, log it, and keep going.
    """

    name = "bad"
    start = 0xBAD

    @property
    def view(self):
        raise RuntimeError("simulated BN failure on .view")


class _BlockEdge:
    pass


class _BasicBlock:
    def __init__(self, edges: int):
        self.outgoing_edges = [_BlockEdge() for _ in range(edges)]


class _GoodFunction:
    """Sensible fake whose attributes return plausible values.

    Mirrors the shape `extract_function_features` reads but with cheap
    stand-ins. The `view` attribute is set by `_FakeBinaryView` so
    `function.view is bv` matches a real BN linkage.
    """

    def __init__(self, name: str = "good", start: int = 0x1000):
        self.name = name
        self.start = start
        self.basic_blocks = [_BasicBlock(1), _BasicBlock(0)]
        self.callees: list = []
        self.view = None  # populated by `_FakeBinaryView`

    def get_code_refs_from(self):
        return []


class _FakeFile:
    filename = "/tmp/fake.bin"


class _FakeBinaryView:
    """Bare-minimum stand-in for `binaryninja.BinaryView`."""

    def __init__(self, functions):
        self.functions = list(functions)
        self.file = _FakeFile()
        for fn in self.functions:
            # `_BadFunction.view` is a property that raises on read, so
            # `hasattr` would trip it. Only mutate `.view` on plain
            # instances that already declare it as a writable attribute.
            if "view" in vars(fn):
                fn.view = self

    def get_string_at(self, addr):  # pragma: no cover - not reached by fakes
        return None


# ---------------------------------------------------------------------------
# Isolation contract
# ---------------------------------------------------------------------------


def test_extract_binary_features_isolates_per_function_exceptions(monkeypatch):
    """One pathological function must not kill the whole-binary sweep.

    Builds a fake `bv` whose `.functions` yields a bad function followed
    by a good one. The good function must appear in the result; the bad
    one must not; and a warning must be logged.
    """
    # Force the LLIL/MLIL/HLIL walks to return empty rather than hitting
    # `il_function_for` (which would touch `binaryninja`).
    monkeypatch.setattr(features_module, "_il_op_histogram", lambda fn, lvl: {})

    warnings: list[str] = []
    monkeypatch.setattr(
        features_module, "_log_warn", lambda msg: warnings.append(msg)
    )

    bad = _BadFunction()
    good = _GoodFunction(name="ok", start=0x2000)
    bv = _FakeBinaryView([bad, good])

    result = extract_binary_features(bv)

    assert len(result) == 1
    assert result[0].function_name == "ok"
    assert result[0].function_start == 0x2000

    # The bad function should have produced exactly one warning that
    # mentions its name so log readers can find the offending function.
    assert any("bad" in msg for msg in warnings), (
        f"expected a warning mentioning the bad function; got {warnings!r}"
    )


def test_raw_image_digest_is_shared_and_rva_uses_live_image_base(monkeypatch):
    monkeypatch.setattr(features_module, "_il_op_histogram", lambda fn, lvl: {})
    raw_bytes = b"raw file bytes"
    reads = []

    def read_raw(address, size):
        reads.append((address, size))
        return raw_bytes[address : address + size]

    raw = SimpleNamespace(start=0, length=len(raw_bytes), read=read_raw)

    def view_at(base):
        bv = _FakeBinaryView([
            _GoodFunction(name="a", start=base + 0x2110),
            _GoodFunction(name="b", start=base + 0x2120),
        ])
        bv.image_base = base
        bv.file.raw = raw
        bv.get_data_offset_for_address = lambda address: address - base - 0x2000
        return bv

    rows = extract_binary_features(view_at(0x400000))
    assert reads == [(0, len(raw_bytes))]
    assert [row.binary_sha256 for row in rows] == [sha256(raw_bytes).hexdigest()] * 2
    assert [row.function_rva for row in rows] == [0x2110, 0x2120]
    relocated = extract_function_features(view_at(0x900000).functions[0])
    assert relocated.binary_sha256 == rows[0].binary_sha256
    assert relocated.function_rva == rows[0].function_rva
    assert relocated.function_start == 0x902110


# ---------------------------------------------------------------------------
# Populated-histogram JSON round trip
# ---------------------------------------------------------------------------


def test_features_to_dict_round_trips_with_populated_histograms():
    """Existing tests cover the empty-histogram case only."""
    feat = FunctionFeatures(
        binary="/tmp/example.bin",
        function_name="main",
        function_start=0x1000,
        cfg_nodes=5,
        cfg_edges=7,
        cyclomatic_complexity=4,
        callee_count=2,
        string_ref_count=3,
        llil_op_histogram={"LLIL_ADD": 4, "LLIL_CONST": 2, "LLIL_RET": 1},
        mlil_op_histogram={"MLIL_CALL": 2, "MLIL_SET_VAR": 5},
        hlil_op_histogram={"HLIL_IF": 1, "HLIL_RET": 1, "HLIL_CALL": 2},
    )

    d = features_to_dict(feat)
    encoded = json.dumps(d, sort_keys=True)
    decoded = json.loads(encoded)
    rebuilt = FunctionFeatures(**decoded)

    assert rebuilt == feat
    assert rebuilt.llil_op_histogram == feat.llil_op_histogram
    assert rebuilt.mlil_op_histogram == feat.mlil_op_histogram
    assert rebuilt.hlil_op_histogram == feat.hlil_op_histogram


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
