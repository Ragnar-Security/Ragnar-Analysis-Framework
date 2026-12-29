"""Pure-Python contract checks; these tests never compile or execute a fixture."""

import json
import runpy
from pathlib import Path

import pytest

CORPUS = Path(__file__).resolve().parents[2] / "benchmarks" / "retrieval"
BUILDER = runpy.run_path(str(CORPUS / "build_corpus.py"))


def test_frozen_matrix_has_disjoint_semantics_and_independent_sources():
    spec = BUILDER["_load_corpus"](CORPUS / "corpus.json")
    expected = {
        (split, role, opt): "clang" if (split, role) == ("holdout", "query") else "gcc"
        for split in ("dev", "holdout")
        for role in ("gallery", "query")
        for opt in ("-O0", "-O2")
    }
    assert {
        (build["split"], build["role"], build["optimization"]): build["compiler"]
        for build in spec["builds"]
    } == expected
    assert len(spec["builds"]) == len(expected)

    classes = spec["classes"]
    assert sum(item["split"] == "dev" for item in classes) == 4
    assert sum(item["split"] == "holdout" for item in classes) == 12
    dev_families = {item["family"] for item in classes if item["split"] == "dev"}
    holdout_families = {item["family"] for item in classes if item["split"] == "holdout"}
    assert not dev_families & holdout_families
    assert len({item["label"] for item in classes}) == 16
    assert len({lineage for item in classes for lineage in item["lineages"].values()}) == 32

    for build in spec["builds"]:
        symbols = BUILDER["_symbols"](build, classes)
        source = BUILDER["_render_source"](CORPUS, build, symbols)
        assert source.count("uint32_t fixture_") == len(symbols)
        assert set(symbols) == {
            line.split()[2] for line in source.splitlines() if line.startswith("#define fixture_")
        }
        assert not any(item["label"] in source for item in classes)


@pytest.mark.parametrize(
    ("defect", "message"),
    [("family", "crosses splits"), ("lineage", "duplicate lineage")],
)
def test_frozen_spec_rejects_leakage(tmp_path, defect, message):
    spec = json.loads((CORPUS / "corpus.json").read_text(encoding="utf-8"))
    dev = next(item for item in spec["classes"] if item["split"] == "dev")
    holdout = next(item for item in spec["classes"] if item["split"] == "holdout")
    if defect == "family":
        holdout["family"] = dev["family"]
    else:
        holdout["lineages"]["query"] = dev["lineages"]["gallery"]
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        BUILDER["_load_corpus"](path)


def test_layout_order_is_build_specific_and_ignores_label_and_input_order():
    spec = BUILDER["_load_corpus"](CORPUS / "corpus.json")
    builds = [
        build
        for build in spec["builds"]
        if (build["split"], build["role"]) == ("holdout", "gallery")
    ]
    classes = spec["classes"]
    symbols = BUILDER["_symbols"](builds[0], classes)
    relabeled = [dict(item, label=f"new-{n}") for n, item in enumerate(reversed(classes))]

    assert list(symbols) == sorted(symbols)
    assert list(symbols) == list(BUILDER["_symbols"](builds[0], relabeled))
    other_build = BUILDER["_symbols"](builds[1], classes)
    assert not symbols.keys() & other_build.keys()
    assert [item["lineage"] for item in symbols.values()] != [
        item["lineage"] for item in other_build.values()
    ]


LOADS = """  LOAD 0x000000 0x0000000000400000 0x0000000000400000 0x000120 0x000120 R   0x1000
  LOAD 0x001000 0x0000000000401000 0x0000000000401000 0x000030 0x000030 R E 0x1000
  GNU_STACK 0x000000 0x0000 0x0000 0x000000 0x000000 RW 0x10
"""
SYMBOLS = {
    "f_0011": {"lineage": "first", "label": "left"},
    "f_1234": {"lineage": "second", "label": "right"},
}


def test_ground_truth_uses_executable_ranges_and_image_relative_addresses():
    loads = BUILDER["_load_segments"](LOADS)
    records = BUILDER["_function_records"](
        "__bss_start T 402000 \nf_1234 T 401020 10\nf_0011 T 401000 13\n", loads, SYMBOLS
    )
    assert records == [
        {"rva": 0x1000, "lineage": "first", "label": "left"},
        {"rva": 0x1020, "lineage": "second", "label": "right"},
    ]


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ("f_1234 T 401010 10", "order or overlap"),
        ("f_1234 T 401000 13", "order or overlap"),
        ("f_1234 T 400010 10", "outside executable"),
        ("f_1234 T 401020 11", "outside executable"),
        ("", "missing fixture symbols"),
    ],
)
def test_ground_truth_rejects_invalid_symbol_ranges(second, message):
    loads = BUILDER["_load_segments"](LOADS)
    with pytest.raises(ValueError, match=message):
        BUILDER["_function_records"](f"f_0011 T 401000 13\n{second}", loads, SYMBOLS)
