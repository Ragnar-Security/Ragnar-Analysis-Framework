"""Measure retrieval on the trusted, stripped arithmetic fixtures from this directory."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from binaryninja import Function

DIM = 128
SEED = 66
SHORTLIST = 10
RECALL_K = 5
P95_BUDGET_MS = 100.0
MODES = ("static_only", "evidence_only", "combined")

Vector = tuple[float, ...]
Signature = tuple[int | None, ...]


@dataclass(frozen=True, order=True)
class FunctionKey:
    binary_sha256: str
    rva: int

    def tie_break(self) -> bytes:
        return sha256(f"{self.binary_sha256}:{self.rva:x}".encode("ascii")).digest()

    def identity(self) -> dict:
        return {"binary_sha256": self.binary_sha256, "rva": self.rva}


@dataclass(frozen=True)
class FunctionRecord:
    key: FunctionKey
    lineage: str
    label: str


@dataclass(frozen=True)
class Build:
    path: str
    digest: str
    split: str
    role: str
    compiler: str
    functions: tuple[FunctionRecord, ...]


@dataclass(frozen=True)
class StaticReading:
    vector: Vector | None
    missing_reason: str | None = None

    def coverage(self) -> dict:
        return {
            "function_resolved": self.missing_reason
            not in {"view_unavailable", "function_not_found"},
            "static_available": self.vector is not None,
            "static_missing_reason": self.missing_reason,
        }


def _text(row: object, field: str) -> str:
    value = row.get(field) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest requires nonempty {field}")
    return value


def parse_manifest(data: object) -> tuple[Build, ...]:
    """Validate split and role isolation before handing any bytes to Binary Ninja."""
    if not isinstance(data, dict) or not isinstance(data.get("builds"), list):
        raise ValueError("manifest requires a builds array")
    builds = []
    seen_digests = set()
    for row in data["builds"]:
        path = _text(row, "path")
        relative = PurePosixPath(path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in path or ":" in path:
            raise ValueError(f"build path must be relative to the manifest: {path}")
        digest = _text(row, "sha256").lower()
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"invalid SHA-256: {path}")
        if digest in seen_digests:
            raise ValueError(f"manifest schedules identical binaries: {path}")
        seen_digests.add(digest)
        split, role, compiler = (_text(row, name) for name in ("split", "role", "compiler"))
        if split not in {"dev", "holdout"} or role not in {"query", "gallery"}:
            raise ValueError(f"invalid split or role: {path}")
        if not isinstance(row.get("functions"), list) or not row["functions"]:
            raise ValueError(f"build requires a nonempty functions array: {path}")
        functions = []
        seen_rvas = set()
        for entry in row["functions"]:
            label, lineage = (_text(entry, name) for name in ("label", "lineage"))
            rva = entry.get("rva")
            if type(rva) is not int or not 0 <= rva < 2**64 or rva in seen_rvas:
                raise ValueError(f"invalid or duplicate function RVA: {path}: {rva!r}")
            seen_rvas.add(rva)
            functions.append(FunctionRecord(FunctionKey(digest, rva), lineage, label))
        builds.append(Build(path, digest, split, role, compiler, tuple(functions)))

    groups = {
        (split, role): [build for build in builds if (build.split, build.role) == (split, role)]
        for split in ("dev", "holdout")
        for role in ("query", "gallery")
    }
    if not all(groups.values()):
        raise ValueError("manifest requires query and gallery builds in both splits")

    def members(split, role, field):
        return {
            getattr(function, field)
            for build in groups[split, role]
            for function in build.functions
        }

    for field, description in (("label", "semantic labels"), ("lineage", "source lineages")):
        dev = members("dev", "query", field) | members("dev", "gallery", field)
        holdout = members("holdout", "query", field) | members("holdout", "gallery", field)
        if dev & holdout:
            raise ValueError(f"dev and holdout share {description}")
    for split in ("dev", "holdout"):
        if members(split, "query", "lineage") & members(split, "gallery", "lineage"):
            raise ValueError(f"{split} query and gallery share source lineages")
    expected_compilers = {"query": {"clang"}, "gallery": {"gcc"}}
    for role, expected in expected_compilers.items():
        actual = {build.compiler for build in groups["holdout", role]}
        if actual != expected:
            raise ValueError(f"holdout compiler separation requires {role}: {sorted(expected)}")
    if members("holdout", "query", "label") - members("holdout", "gallery", "label"):
        raise ValueError("holdout query has no scheduled gallery equivalent")
    return tuple(sorted(builds, key=lambda build: build.digest))


def read_snapshots(directory: Path, builds: tuple[Build, ...]) -> dict[str, bytes]:
    """Check all claimed digests, retaining the exact verified bytes for heldout analysis."""
    directory = directory.resolve()
    snapshots = {}
    for build in builds:
        path = (directory / build.path).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"build path escapes the manifest directory: {build.path}")
        snapshot = path.read_bytes()
        if sha256(snapshot).hexdigest() != build.digest:
            raise ValueError(f"build SHA-256 mismatch: {build.path}")
        if build.split == "holdout":
            snapshots[build.digest] = snapshot
    return snapshots


def _elapsed_ms(started: int, clock: Callable[[], int]) -> float:
    return (clock() - started) / 1_000_000


def _timing(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "sample_count": len(samples),
        "median": median(ordered) if ordered else None,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def _extraction_coverage(rows: list[dict]) -> dict:
    return {
        "scheduled": len(rows),
        "function_resolved": sum(row["function_resolved"] for row in rows),
        "static_available": sum(row["static_available"] for row in rows),
        "static_missing_reasons": dict(
            Counter(row["static_missing_reason"] for row in rows if row["static_missing_reason"])
        ),
    }


def _observation_status(observation: Signature | None) -> str:
    if observation is None:
        return "not_requested"
    known = sum(value is not None for value in observation)
    if known == 0:
        return "unavailable"
    return "available" if known == len(observation) else "partial"


def _rank(
    scores: dict[FunctionKey, float], tie_breaks: dict[FunctionKey, bytes]
) -> list[FunctionKey]:
    return sorted(scores, key=lambda candidate: (-scores[candidate], tie_breaks[candidate]))


def _shortlist_scores(mode, static_scores, agreements):
    """Apply one frozen policy. Missing observations use cosine, never a fabricated zero."""
    scored = {}
    for candidate, agreement in agreements.items():
        cosine = static_scores[candidate]
        if agreement is None:
            scored[candidate] = cosine
        elif mode == "evidence_only":
            scored[candidate] = agreement
        elif mode == "combined":
            scored[candidate] = 0.5 * cosine + 0.5 * agreement
        else:
            raise ValueError(f"unknown shortlist ranking policy: {mode}")
    return scored


def _query_metrics(ranking, gallery_labels, query_label, scheduled_relevant):
    """The denominator includes relevant rows that extraction could not recover."""
    retrieved = sum(gallery_labels[candidate] == query_label for candidate in ranking[:RECALL_K])
    return {
        "hit_at_5": retrieved > 0,
        "relevant_at_5": retrieved,
        "fractional_relevant_recall_at_5": retrieved / scheduled_relevant,
    }


def _summarize_metrics(per_mode):
    """Every scheduled query contributes, including queries that returned no neighbors."""
    summary = {}
    for mode, metrics in per_mode.items():
        count = len(metrics)
        hits = sum(row["hit_at_5"] for row in metrics)
        summary[mode] = {
            "query_count": count,
            "hits_at_5": hits,
            "recall_at_5": hits / count,
            "fractional_relevant_recall_at_5": (
                math.fsum(row["fractional_relevant_recall_at_5"] for row in metrics) / count
            ),
        }
    return summary


def evaluate(
    builds: tuple[Build, ...],
    *,
    static: Callable[[FunctionKey], StaticReading],
    observe: Callable[[FunctionKey], Signature],
    agreement: Callable[[Signature, Signature], float | None],
    clock: Callable[[], int] = perf_counter_ns,
) -> dict:
    """Run the frozen comparison; extraction and ranking receive identities, never labels."""
    holdout = [build for build in builds if build.split == "holdout"]
    gallery = {
        fn.key: fn.label for build in holdout if build.role == "gallery" for fn in build.functions
    }
    query = {
        fn.key: fn.label for build in holdout if build.role == "query" for fn in build.functions
    }
    gallery_counts = Counter(gallery.values())
    gallery_rows = []
    gallery_vectors = {}
    gallery_extraction = []
    for key in sorted(gallery):
        started = clock()
        reading = static(key)
        gallery_extraction.append(_elapsed_ms(started, clock))
        gallery_rows.append({**key.identity(), **reading.coverage()})
        if reading.vector is not None:
            gallery_vectors[key] = reading.vector
    tie_breaks = {key: key.tie_break() for key in gallery_vectors}

    rows = []
    per_mode: dict[str, list[dict]] = {mode: [] for mode in MODES}
    query_times: dict[str, list[float]] = {mode: [] for mode in MODES}
    rerank_times: dict[str, list[float]] = {mode: [] for mode in MODES[1:]}
    observation_times = []
    query_observation_counts: Counter[str] = Counter()
    gallery_observation_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    queries_with_agreement = 0
    for key in sorted(query):
        static_started = clock()
        reading = static(key)
        scores = {}
        if reading.vector is not None:
            # FeatureHashEmbedding emits L2-normalized vectors, so cosine is a dot product.
            scores = {
                candidate: sum(a * b for a, b in zip(reading.vector, vector))
                for candidate, vector in gallery_vectors.items()
            }
        static_ranking = _rank(scores, tie_breaks)
        static_ms = _elapsed_ms(static_started, clock)
        shortlist = static_ranking[:SHORTLIST]
        query_observation = None
        observations = {}
        agreements = {}
        observation_ms = None
        if shortlist:
            started = clock()
            # Never cache signatures across requests, even for frequently retrieved candidates.
            query_observation = observe(key)
            observations = {candidate: observe(candidate) for candidate in shortlist}
            agreements = {
                candidate: agreement(query_observation, observations[candidate])
                for candidate in shortlist
            }
            observation_ms = _elapsed_ms(started, clock)
            observation_times.append(observation_ms)
        query_status = _observation_status(query_observation)
        candidate_statuses = {
            candidate: _observation_status(value) for candidate, value in observations.items()
        }
        query_observation_counts[query_status] += 1
        gallery_observation_counts.update(candidate_statuses.values())
        pair_counts.update(
            "missing" if value is None else "available" for value in agreements.values()
        )
        queries_with_agreement += int(any(value is not None for value in agreements.values()))

        rankings = {"static_only": static_ranking}
        mode_scores = {"static_only": scores}
        online_ms = {"static_only": static_ms}
        rerank_ms = {}
        for mode in MODES[1:]:
            started = clock()
            reranker = _shortlist_scores(mode, scores, agreements)
            rankings[mode] = _rank(reranker, tie_breaks)
            mode_scores[mode] = reranker
            # Extraction is shared experimentally, but charged in full to either mode.
            cost = (
                observation_ms + _elapsed_ms(started, clock) if observation_ms is not None else None
            )
            rerank_ms[mode] = cost
            online_ms[mode] = static_ms + (cost if cost is not None else 0.0)
            if cost is not None:
                rerank_times[mode].append(cost)

        # Only now join labels for metrics; no label participates in sorting or timing.
        label = query[key]
        relevant_total = gallery_counts[label]
        rendered = {}
        metrics = {}
        for mode, ranking in rankings.items():
            query_times[mode].append(online_ms[mode])
            metrics[mode] = _query_metrics(ranking, gallery, label, relevant_total)
            per_mode[mode].append(metrics[mode])
            rendered[mode] = [
                {
                    **candidate.identity(),
                    "score": mode_scores[mode][candidate],
                    "static_score": scores[candidate],
                    "agreement": agreements.get(candidate),
                    "observation": observations.get(candidate),
                    "evidence_status": candidate_statuses.get(candidate, "not_requested"),
                    "evidence_missing": candidate in agreements and agreements[candidate] is None,
                    "evidence_fallback": mode != "static_only" and agreements[candidate] is None,
                    "relevant": gallery[candidate] == label,
                }
                for candidate in ranking
            ]
        rows.append(
            {
                **key.identity(),
                **reading.coverage(),
                "scheduled_relevant_gallery": relevant_total,
                "observation": query_observation,
                "evidence_status": query_status,
                "rankings": rendered,
                "metrics": metrics,
                "online_ms": online_ms,
                "rerank_online_ms": rerank_ms,
                "observations_and_agreement_online_ms": observation_ms,
            }
        )

    modes = _summarize_metrics(per_mode)
    timing = {
        "gallery_static_extraction_offline": {
            **_timing(gallery_extraction),
            "total": math.fsum(gallery_extraction),
        },
        "observations_and_agreement_online": _timing(observation_times),
        **{f"{mode}_online": _timing(samples) for mode, samples in query_times.items()},
        **{f"{mode}_rerank_online": _timing(samples) for mode, samples in rerank_times.items()},
    }
    strict_improvement = modes["combined"]["hits_at_5"] > modes["static_only"]["hits_at_5"]
    p95 = timing["combined_rerank_online"]["p95"]
    within_budget = p95 is not None and p95 <= P95_BUDGET_MS
    return {
        "modes": modes,
        "queries": rows,
        "gallery": gallery_rows,
        "coverage": {
            "query": _extraction_coverage(rows),
            "gallery": _extraction_coverage(gallery_rows),
            "query_observations": dict(query_observation_counts),
            "candidate_observations_per_request": dict(gallery_observation_counts),
            "shortlist_pairs": {
                "total": sum(pair_counts.values()),
                "available": pair_counts["available"],
                "missing": pair_counts["missing"],
            },
            "queries_with_at_least_one_agreement": queries_with_agreement,
        },
        "timing_ms": timing,
        "ship_gate": {
            "decision": "ship" if strict_improvement and within_budget else "no-ship",
            "strict_recall_improvement": strict_improvement,
            "within_latency_budget": within_budget,
            "combined_rerank_online_p95_ms": p95,
            "timed_shortlist_queries": len(rerank_times["combined"]),
            "budget_ms": P95_BUDGET_MS,
        },
    }


def run_benchmark(manifest: Path) -> dict:
    manifest_bytes = manifest.read_bytes()
    builds = parse_manifest(json.loads(manifest_bytes))
    snapshots = read_snapshots(manifest.parent, builds)

    started = perf_counter_ns()
    import binaryninja as bn

    bn_import_ms = _elapsed_ms(started, perf_counter_ns)
    from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
    from ragnar_analysis_framework.analyses.ml.features import extract_function_features

    if __package__:
        from . import behavior
    else:
        import behavior

    embed = FeatureHashEmbedding(dim=DIM, seed=SEED).embed_one
    bn_builds = []
    resolved: dict[FunctionKey, Function] = {}
    missing: dict[FunctionKey, str] = {}
    with ExitStack() as views:
        for build in builds:
            if build.split != "holdout":
                continue
            started = perf_counter_ns()
            # Load the same immutable bytes that were hashed, not a reopened path or a BNDB.
            bv = bn.load(snapshots[build.digest])
            load_ms = _elapsed_ms(started, perf_counter_ns)
            if bv is not None:
                views.enter_context(bv)
            started = perf_counter_ns()
            base = bv.image_base if bv is not None else None
            for function in build.functions:
                key = function.key
                if bv is None or base is None:
                    missing[key] = "view_unavailable"
                    continue
                target = bv.get_function_at(base + key.rva)
                if target is None:
                    missing[key] = "function_not_found"
                else:
                    resolved[key] = target
            bn_builds.append(
                {
                    "binary_sha256": build.digest,
                    "role": build.role,
                    "compiler": build.compiler,
                    "image_base": base,
                    "load_and_analysis_ms": load_ms,
                    "resolve_rvas_ms": _elapsed_ms(started, perf_counter_ns),
                }
            )

        def static(key: FunctionKey) -> StaticReading:
            if key in missing:
                return StaticReading(None, missing[key])
            target = resolved[key]
            features = extract_function_features(
                target, source=(key.binary_sha256, target.view.image_base)
            )
            if not features.cfg_nodes or not (
                features.llil_op_histogram
                or features.mlil_op_histogram
                or features.hlil_op_histogram
            ):
                return StaticReading(None, "static_features_unavailable")
            vector = embed(features)
            if not any(vector):
                return StaticReading(None, "static_features_unavailable")
            return StaticReading(vector)

        def observe(key: FunctionKey) -> Signature:
            target = resolved[key]
            return behavior.observe(target.view, target)

        report = evaluate(builds, static=static, observe=observe, agreement=behavior.agreement)
    report["manifest_sha256"] = sha256(manifest_bytes).hexdigest()
    report["protocol"] = {
        "split": "holdout",
        "static_model": "FeatureHashEmbedding",
        "dimension": DIM,
        "seed": SEED,
        "shortlist_size": SHORTLIST,
        "k": RECALL_K,
        "recall_at_5": "fraction of scheduled queries with at least one equivalent in the top 5",
        "fractional_relevant_recall_at_5": "mean top-5 relevant count / scheduled relevant count",
        "combined_static_weight": 0.5,
        "combined_agreement_weight": 0.5,
        "missing_agreement": "fallback to static cosine in both rerankers",
        "tie_break": "ascending SHA-256 of '<binary sha256>:<RVA in lowercase hex>'",
        "probes": behavior.PROBES,
        "max_steps_per_probe": behavior.MAX_STEPS,
        "latency_gate_scope": "uncached evidence, agreement and sort for queries with a shortlist",
        "p95_quantile": "nearest rank",
    }
    report["binary_ninja"] = {
        "core_build_id": str(bn.core_build_id()),
        "import_ms": bn_import_ms,
        "builds": bn_builds,
        "load_and_analysis_ms": _timing([build["load_and_analysis_ms"] for build in bn_builds]),
        "resolve_rvas_ms": _timing([build["resolve_rvas_ms"] for build in bn_builds]),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
