"""Test benchmark scoring with synthetic vectors and probe observations, without BN."""

from hashlib import sha256
from math import sqrt
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

MEASURE = Path(__file__).resolve().parents[2] / "benchmarks" / "retrieval" / "measure.py"


@pytest.fixture(scope="module")
def measure():
    return SimpleNamespace(**run_path(str(MEASURE)))


def _build(split, role, compiler, functions):
    name = f"{split}-{role}"
    return {
        "path": name,
        "sha256": sha256(name.encode("ascii")).hexdigest(),
        "split": split,
        "role": role,
        "compiler": compiler,
        "functions": [
            {"rva": rva, "lineage": f"{name}-{rva}", "label": label} for rva, label in functions
        ],
    }


def _manifest(queries=((1, "same"),), gallery=((11, "same"),)):
    return {
        "builds": [
            _build("dev", "query", "gcc", [(1, "dev-family")]),
            _build("dev", "gallery", "gcc", [(11, "dev-family")]),
            _build("holdout", "query", "clang", queries),
            _build("holdout", "gallery", "gcc", gallery),
        ]
    }


def _agreement(left, right):
    # Synthetic one-probe boundary; the benchmark receives None for no shared reading.
    return None if left[0] is None or right[0] is None else float(left[0] == right[0])


def _evaluate(measure, data, vectors, observations, *, clock=None):
    def static(key):
        vector = vectors.get(key.rva)
        return measure.StaticReading(vector, "function_not_found" if vector is None else None)

    return measure.evaluate(
        measure.parse_manifest(data),
        static=static,
        observe=lambda key: observations.get(key.rva, (None,)),
        agreement=_agreement,
        **({} if clock is None else {"clock": clock}),
    )


@pytest.mark.parametrize(
    ("field", "destination", "source", "error"),
    [
        ("label", (2, 0), (0, 0), "semantic labels"),
        ("lineage", (2, 0), (0, 0), "source lineages"),
        ("lineage", (3, 0), (2, 0), "source lineages"),
        ("lineage", (1, 0), (0, 0), "source lineages"),
        ("compiler", (2, None), (3, None), "compiler separation"),
        ("sha256", (2, None), (3, None), "identical binaries"),
    ],
)
def test_rejects_manifest_leakage(measure, field, destination, source, error):
    data = _manifest()

    def record(location):
        build_index, function_index = location
        build = data["builds"][build_index]
        return build if function_index is None else build["functions"][function_index]

    record(destination)[field] = record(source)[field]
    with pytest.raises(ValueError, match=error):
        measure.parse_manifest(data)


def test_rejects_a_query_without_a_scheduled_equivalent(measure):
    with pytest.raises(ValueError, match="no scheduled gallery equivalent"):
        measure.parse_manifest(_manifest(gallery=((11, "different"),)))


def test_snapshot_hash_mismatch_is_not_a_missing_function(measure, tmp_path):
    data = _manifest()
    for build in data["builds"]:
        (tmp_path / build["path"]).write_bytes(build["path"].encode("ascii"))
    path = tmp_path / data["builds"][2]["path"]
    path.write_bytes(b"changed")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        measure.read_snapshots(tmp_path, measure.parse_manifest(data))


def test_recall_keeps_missing_queries_and_missing_relevant_gallery_in_denominator(measure):
    data = _manifest(((1, "same"), (2, "same")), ((11, "same"), (12, "same")))
    report = _evaluate(measure, data, {1: (1.0,), 11: (1.0,)}, {})

    for mode in report["modes"].values():
        assert mode["query_count"] == 2
        assert mode["hits_at_5"] == 1
        assert mode["recall_at_5"] == 0.5
        assert mode["fractional_relevant_recall_at_5"] == 0.25
    missing = next(row for row in report["queries"] if row["rva"] == 2)
    assert missing["static_missing_reason"] == "function_not_found"
    assert not any(missing["rankings"].values())
    missing_neighbor = next(row for row in report["gallery"] if row["rva"] == 12)
    assert missing_neighbor["static_missing_reason"] == "function_not_found"
    assert report["coverage"]["gallery"]["static_available"] == 1
    assert report["coverage"]["query"]["function_resolved"] == 1
    assert report["ship_gate"]["timed_shortlist_queries"] == 1


def test_reranks_exactly_the_static_top_ten_with_explicit_missing_fallback(measure):
    # The last candidate is identical by observation but must not enter the shortlist.
    gallery = [(rva, "same" if rva in {19, 20} else "different") for rva in range(10, 21)]
    scores = [0.95, 0.94, 0.925, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85]
    vectors = {rva: (score, sqrt(1 - score**2)) for (rva, _), score in zip(gallery, scores)}
    vectors[1] = (1.0, 0.0)
    observations = dict.fromkeys(range(10, 19), (0,))
    observations.update({1: (3,), 12: (None,), 19: (3,), 20: (3,)})
    report = _evaluate(measure, _manifest(gallery=gallery), vectors, observations)
    static, evidence, combined = (
        report["queries"][0]["rankings"][mode]
        for mode in ("static_only", "evidence_only", "combined")
    )
    assert [row["rva"] for row in static] == list(range(10, 21))
    assert [row["rva"] for row in evidence[:2]] == [19, 12]
    assert [row["rva"] for row in combined[:2]] == [19, 12]
    assert {row["rva"] for row in combined} == set(range(10, 20))
    assert static[-1]["evidence_status"] == "not_requested"
    assert combined[0]["agreement"] == 1.0
    assert combined[0]["score"] == pytest.approx(0.93)
    assert combined[1]["score"] == pytest.approx(0.925)
    assert combined[1]["evidence_missing"] is True
    assert combined[1]["evidence_fallback"] is True
    assert combined[1]["observation"] == (None,)
    assert report["modes"]["static_only"]["recall_at_5"] == 0.0
    assert report["modes"]["combined"]["recall_at_5"] == 1.0
    assert report["modes"]["combined"]["fractional_relevant_recall_at_5"] == 0.5


def test_tied_ranks_ignore_input_order_lineages_and_labels(measure):
    data = _manifest(gallery=((11, "same"), (12, "other"), (13, "other")))
    vectors = dict.fromkeys((1, 11, 12, 13), (1.0,))
    observations = dict.fromkeys((1, 11, 12, 13), (0,))
    original = _evaluate(measure, data, vectors, observations)
    gallery = data["builds"][3]["functions"]
    digest = data["builds"][3]["sha256"]
    gallery.reverse()
    for row in gallery:
        row["lineage"] = f"renamed-{row['rva']}"
        row["label"] = "same" if row["rva"] == 13 else "other"
    data["builds"].reverse()
    renamed = _evaluate(measure, data, vectors, observations)

    expected = sorted((11, 12, 13), key=lambda rva: sha256(f"{digest}:{rva:x}".encode()).digest())
    for mode in ("static_only", "evidence_only", "combined"):
        assert [row["rva"] for row in original["queries"][0]["rankings"][mode]] == expected
        assert [row["rva"] for row in renamed["queries"][0]["rankings"][mode]] == expected


def test_gate_rejects_a_tie_in_recall_even_with_zero_reranking_cost(measure):
    report = _evaluate(measure, _manifest(), {1: (1.0,), 11: (1.0,)}, {}, clock=lambda: 0)

    assert report["ship_gate"]["decision"] == "no-ship"
    assert report["ship_gate"]["strict_recall_improvement"] is False
    assert report["ship_gate"]["within_latency_budget"] is True


@pytest.mark.parametrize(
    ("probe_ns", "query_extra_ns", "expected_ms", "decision"),
    [(15_000_000, 0, 105.0, "no-ship"), (14_000_000, 2_000_000, 100.0, "ship")],
)
def test_gate_charges_uncached_query_and_gallery_evidence_per_request(
    measure, probe_ns, query_extra_ns, expected_ms, decision
):
    data = _manifest(
        ((1, "same"), (2, "same")),
        [(rva, "different") for rva in range(10, 15)] + [(15, "same")],
    )

    class Clock:
        ns = 0

        def ticking_probe(self, key):
            self.ns += probe_ns + (query_extra_ns if key.rva in {1, 2} else 0)
            return (3 if key.rva in {1, 2, 15} else 0,)

        def read(self):
            return self.ns

    clock = Clock()
    vectors = {
        1: (1.0, 0.0),
        2: (1.0, 0.0),
        **dict.fromkeys(range(10, 15), (1.0, 0.0)),
        15: (0.8, 0.6),
    }
    report = measure.evaluate(
        measure.parse_manifest(data),
        static=lambda key: measure.StaticReading(vectors[key.rva]),
        observe=clock.ticking_probe,
        agreement=_agreement,
        clock=clock.read,
    )

    assert report["modes"]["combined"]["recall_at_5"] == 1.0
    assert report["modes"]["static_only"]["recall_at_5"] == 0.0
    assert report["timing_ms"]["combined_rerank_online"]["p95"] == expected_ms
    assert report["timing_ms"]["combined_rerank_online"]["median"] == expected_ms
    assert report["ship_gate"]["decision"] == decision
    assert report["ship_gate"]["strict_recall_improvement"] is True
    assert report["ship_gate"]["within_latency_budget"] is (decision == "ship")
