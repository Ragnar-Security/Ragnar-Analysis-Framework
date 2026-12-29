"""BN-required integration tests for `analyses.ml.features`.

Loads the committed fixture binaries under `tests/fixtures/` through a
real Binary Ninja instance and asserts structural properties of the
extracted `FunctionFeatures` records. Assertions use inequalities so
compiler-version / optimization differences don't break the suite.

Skipped automatically when `binaryninja` isn't importable or the
required fixture binary hasn't been committed.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields

import pytest

binaryninja = pytest.importorskip("binaryninja")

from ragnar_analysis_framework.analyses.ml.features import (  # noqa: E402
    FunctionFeatures,
    extract_binary_features,
    features_to_dict,
)


_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)
_HELLO = os.path.join(_FIXTURE_DIR, "hello")
_BRANCHY = os.path.join(_FIXTURE_DIR, "branchy")


def _load(path: str):
    """Load `path` via `binaryninja.load`; caller is responsible for cleanup."""
    return binaryninja.load(path)


def _close(bv) -> None:
    """Best-effort `bv.file.close()` — BN's API is liberal on teardown."""
    if bv is None:
        return
    file_obj = getattr(bv, "file", None)
    closer = getattr(file_obj, "close", None) if file_obj is not None else None
    if closer is None:
        return
    try:
        closer()
    except Exception:
        pass


def _find_function(features, name: str):
    """Look up a feature record by function name.

    macOS Mach-O binaries expose the C-level `main` as `_main` (leading
    underscore from the System V mangling), while Linux ELFs typically
    keep `main` as-is. Accept both so the same test file runs against
    either fixture flavor.
    """
    candidates = {name, f"_{name}"}
    for feat in features:
        if feat.function_name in candidates:
            return feat
    return None


@pytest.mark.skipif(
    not os.path.exists(_HELLO),
    reason="requires tests/fixtures/hello -- see tests/fixtures/README.md",
)
def test_features_extracts_for_hello():
    bv = _load(_HELLO)
    try:
        features = extract_binary_features(bv)
    finally:
        _close(bv)

    assert len(features) > 0, "expected at least one function in hello"
    main = _find_function(features, "main")
    assert main is not None, (
        f"expected a `main` or `_main` function; got "
        f"{[f.function_name for f in features]}"
    )


@pytest.mark.skipif(
    not os.path.exists(_BRANCHY),
    reason="requires tests/fixtures/branchy -- see tests/fixtures/README.md",
)
def test_features_extracts_for_branchy():
    bv = _load(_BRANCHY)
    try:
        features = extract_binary_features(bv)
    finally:
        _close(bv)

    classify = _find_function(features, "classify")
    assert classify is not None, (
        f"expected a `classify` or `_classify` function; got "
        f"{[f.function_name for f in features]}"
    )
    # clang -Os on arm64 lowers the two
    # conditional checks to branchless conditional-select / conditional-negate
    # sequences, so `classify` may have only 1 machine basic block (and thus
    # cyclomatic_complexity == 1 and cfg_nodes == 1 at the machine level).
    # The LLIL still captures the original branchy structure — assert on that
    # instead of the machine-level CFG, which is codegen-dependent.
    assert classify.llil_op_histogram.get("LLIL_IF", 0) >= 2, (
        f"expected at least 2 LLIL_IF ops in classify; "
        f"llil_op_histogram={classify.llil_op_histogram}"
    )


@pytest.mark.skipif(
    not os.path.exists(_BRANCHY),
    reason="requires tests/fixtures/branchy",
)
def test_branchy_main_has_callees():
    bv = _load(_BRANCHY)
    try:
        features = extract_binary_features(bv)
    finally:
        _close(bv)

    main = _find_function(features, "main")
    assert main is not None
    # `main` calls `classify` and `printf` — at least one resolved callee.
    assert main.callee_count >= 1


@pytest.mark.skipif(
    not os.path.exists(_HELLO),
    reason="requires tests/fixtures/hello",
)
def test_hello_main_has_string_refs():
    bv = _load(_HELLO)
    try:
        features = extract_binary_features(bv)
    finally:
        _close(bv)

    main = _find_function(features, "main")
    assert main is not None
    # The `"hello, framework"` literal is reachable from main's outgoing
    # code refs.
    assert main.string_ref_count >= 1


@pytest.mark.skipif(
    not (os.path.exists(_HELLO) and os.path.exists(_BRANCHY)),
    reason="requires both fixture binaries",
)
def test_llil_histograms_populated():
    for path in (_HELLO, _BRANCHY):
        bv = _load(path)
        try:
            features = extract_binary_features(bv)
        finally:
            _close(bv)

        assert len(features) > 0
        for feat in features:
            # LLIL is the lowest level and should always be populated
            # for a function BN considers analyzable.
            assert feat.llil_op_histogram, (
                f"expected non-empty LLIL histogram for {feat.function_name} "
                f"in {path}"
            )


@pytest.mark.skipif(
    not os.path.exists(_BRANCHY),
    reason="requires tests/fixtures/branchy",
)
def test_features_to_dict_round_trips_via_json():
    bv = _load(_BRANCHY)
    try:
        features = extract_binary_features(bv)
    finally:
        _close(bv)

    assert features
    field_names = {f.name for f in fields(FunctionFeatures)}

    for feat in features:
        encoded = json.dumps(features_to_dict(feat), sort_keys=True)
        decoded = json.loads(encoded)
        # Every dataclass field must be present in the dict form.
        assert set(decoded.keys()) == field_names
        # Reconstruct via the dataclass and re-serialize; equal dicts
        # imply a clean round trip.
        rebuilt = FunctionFeatures(**decoded)
        assert rebuilt == feat


@pytest.mark.skipif(
    not os.path.exists(_HELLO),
    reason="requires tests/fixtures/hello",
)
def test_extraction_is_deterministic():
    """Loading the same binary twice yields identical feature sets.

    Compares the sorted dict representations because BN's iteration
    order over `bv.functions` is stable in practice but the contract
    we care about is order-independent equality.
    """

    def _features_sorted(path: str):
        bv = _load(path)
        try:
            feats = extract_binary_features(bv)
        finally:
            _close(bv)
        return sorted(
            (features_to_dict(f) for f in feats),
            key=lambda d: (d["function_start"], d["function_name"]),
        )

    first = _features_sorted(_HELLO)
    second = _features_sorted(_HELLO)
    assert first == second
