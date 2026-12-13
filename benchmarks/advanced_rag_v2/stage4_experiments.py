"""Bounded, development-only Stage 4 experiments for Advanced RAG v2.

All index storage is temporary/ephemeral. Experimental ranking is injected only
inside this process and never changes Mikoni's production retrieval defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
import math
import os
import platform
import random
import re
import statistics
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT = BENCHMARK_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import evaluate as evaluator  # noqa: E402
import mikoni_retrieval as retrieval  # noqa: E402

_BASE_RERANKER = retrieval.rerank_candidates

TOP_K = 5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261213
TARGET_RELATIVE_MISS_REDUCTION = 0.30
BASELINE_NAME = "C0-control"
RERANKER_WEIGHTS = {
    "title_coverage": 0.10,
    "heading_coverage": 0.05,
    "body_coverage": 0.05,
    "technical_identifier_match": 0.15,
}
_TOKEN_RE = re.compile(r"[^\W_]+(?:[_-][^\W_]+)*", re.UNICODE)
_IDENTIFIER_RE = re.compile(r"(?<!\w)[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+(?!\w)")


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(token.casefold() for token in _TOKEN_RE.findall(text)))


def technical_identifiers(text: str) -> frozenset[str]:
    return frozenset(match.casefold() for match in _IDENTIFIER_RE.findall(text))


def deterministic_rerank(
    candidates: Sequence[Any],
    *,
    query: str,
    intent: Any,
    coverage_weight: float,
    depth: int,
    use_title_heading: bool = True,
    use_identifier: bool = True,
) -> tuple[list[Any], float]:
    """Rerank at most depth candidates using fixed lexical/title features."""
    if depth < 1:
        raise ValueError("reranker depth must be positive")
    shortlisted = list(candidates[:depth])
    if not shortlisted:
        return [], 0.0
    query_terms = set(tokenize(query))
    denominator = max(1, len(query_terms))
    default_ranked = _BASE_RERANKER(
        shortlisted,
        query=query,
        intent=intent,
        coverage_weight=coverage_weight,
    )
    default_scores = {item.candidate_id: item.score for item in default_ranked}
    max_score = max((abs(value) for value in default_scores.values()), default=1.0) or 1.0
    feature_started = time.perf_counter()
    identifier_terms = technical_identifiers(query)
    output = []
    for candidate in shortlisted:
        title_terms = set(tokenize(candidate.title or ""))
        heading_terms = set(tokenize(candidate.section_path or ""))
        body_terms = set(tokenize(candidate.content))
        title_coverage = len(query_terms & title_terms) / denominator
        heading_coverage = len(query_terms & heading_terms) / denominator
        body_coverage = len(query_terms & body_terms) / denominator
        identifier_match = bool(
            identifier_terms
            & technical_identifiers(
                f"{candidate.title or ''} {candidate.section_path or ''} {candidate.content}"
            )
        )
        score = default_scores.get(candidate.candidate_id, candidate.rrf_score) / max_score
        if use_title_heading:
            score += RERANKER_WEIGHTS["title_coverage"] * title_coverage
            score += RERANKER_WEIGHTS["heading_coverage"] * heading_coverage
        score += RERANKER_WEIGHTS["body_coverage"] * body_coverage
        if use_identifier:
            score += RERANKER_WEIGHTS["technical_identifier_match"] * float(identifier_match)
        features = list(candidate.explanation)
        if title_coverage:
            features.append("stage4-title-coverage")
        if heading_coverage:
            features.append("stage4-heading-coverage")
        if body_coverage:
            features.append("stage4-body-coverage")
        if use_identifier and identifier_match:
            features.append("stage4-exact-technical-identifier")
        output.append(replace(candidate, score=score, explanation=tuple(dict.fromkeys(features))))
    ranked = sorted(output, key=lambda item: (-item.score, -item.rrf_score, item.candidate_id))
    return ranked, (time.perf_counter() - feature_started) * 1000


def _configuration_grid(stage2_candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the immutable, explicitly bounded configuration grid."""
    baseline = evaluator.load_retrieval_config(BENCHMARK_DIR / "configs" / "baseline.json")

    def variant(
        name: str,
        description: str,
        *,
        fts_depth: int = 40,
        vector_depth: int = 30,
        rrf_k: int = 60,
        weights: Mapping[str, float] | None = None,
        max_cosine_distance: float | None = None,
        allow_uncalibrated_vectors: bool = True,
        query_expansion_enabled: bool = False,
        reranker_depth: int | None = None,
        use_title_heading: bool = True,
        use_identifier: bool = True,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "description": description,
            "channel_limits": {"structured": 80, "fts5": fts_depth, "vector": vector_depth},
            "rrf_weights": dict(weights or baseline["rrf_weights"]),
            "rrf_k": rrf_k,
            "max_cosine_distance": max_cosine_distance,
            "allow_uncalibrated_vectors": allow_uncalibrated_vectors,
            "rerank_coverage_weight": baseline["rerank_coverage_weight"],
            "query_expansion_enabled": query_expansion_enabled,
            "experimental_reranker": (
                None if reranker_depth is None else {
                    "depth": reranker_depth,
                    "weights": dict(RERANKER_WEIGHTS),
                    "use_title_heading": use_title_heading,
                    "use_identifier": use_identifier,
                    "tie_break": ["score_desc", "rrf_score_desc", "candidate_id_asc"],
                }
            ),
        }

    grid = [
        variant(BASELINE_NAME, "Unmodified development baseline control."),
        variant("D10-depth-only", "Baseline ranking with FTS5/vector candidate limits set to 10.", fts_depth=10, vector_depth=10),
        variant("D20-depth-only", "Baseline ranking with FTS5/vector candidate limits set to 20.", fts_depth=20, vector_depth=20),
        variant("F10K20-fusion", "Depth 10 with baseline RRF weights and k=20.", fts_depth=10, vector_depth=10, rrf_k=20),
        variant(
            "F20V12-vector-weight",
            "Depth 20 with vector RRF weight 1.2; other weights and k unchanged.",
            fts_depth=20,
            vector_depth=20,
            weights={"structured": 1.5, "fts5": 1.0, "vector": 1.2},
        ),
        variant("R10-deterministic", "Fixed-feature experimental reranker over top 10 fused candidates.", reranker_depth=10),
        variant("R20-deterministic", "Same fixed-feature experimental reranker over top 20 fused candidates.", reranker_depth=20),
        variant("R10-no-title-heading", "R10 ablation with title and heading features disabled.", reranker_depth=10, use_title_heading=False),
        variant("R10-no-identifier", "R10 ablation with exact technical-identifier feature disabled.", reranker_depth=10, use_identifier=False),
    ]
    grid.extend(
        [
            variant("QE-query-expansion", "Existing deterministic query expansion only.", query_expansion_enabled=True),
            variant("CF-cosine-filter", "Existing cosine distance threshold 0.6 only.", max_cosine_distance=0.6, allow_uncalibrated_vectors=False),
            {
                **stage2_candidate,
                "name": "QE-CF-stage2-candidate",
                "description": "Existing stage4_candidate.json settings, unchanged.",
                "channel_limits": {"structured": 80, "fts5": 40, "vector": 30},
                "experimental_reranker": None,
            },
        ]
    )
    names = [row["name"] for row in grid]
    if len(names) != len(set(names)):
        raise ValueError("Experiment names must be unique")
    return grid


def _retrieval_config(row: Mapping[str, Any]) -> Any:
    from mikoni_retrieval import RetrievalConfig

    return RetrievalConfig(
        channel_limits=dict(row["channel_limits"]),
        rrf_weights=dict(row["rrf_weights"]),
        rrf_k=int(row["rrf_k"]),
        max_cosine_distance=row["max_cosine_distance"],
        allow_uncalibrated_vectors=bool(row["allow_uncalibrated_vectors"]),
        rerank_coverage_weight=float(row["rerank_coverage_weight"]),
        query_expansion_enabled=bool(row["query_expansion_enabled"]),
    )


def _run_queries(engine: Any, queries: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    experimental = row.get("experimental_reranker")
    elapsed: list[float] = []
    reranker_elapsed: list[float] = []
    original_rerank = _BASE_RERANKER
    active: dict[str, Any] = {"mode": "default", "duration": 0.0, "additional_duration": 0.0}

    def timed_rerank(candidates: Sequence[Any], *, query: str, intent: Any, coverage_weight: float) -> list[Any]:
        started = time.perf_counter()
        if active["mode"] == "experimental":
            settings = active["settings"]
            ranked, additional_ms = deterministic_rerank(
                candidates,
                query=query,
                intent=intent,
                coverage_weight=coverage_weight,
                depth=settings["depth"],
                use_title_heading=settings["use_title_heading"],
                use_identifier=settings["use_identifier"],
            )
            active["additional_duration"] += additional_ms
            result = ranked
        else:
            result = original_rerank(candidates, query=query, intent=intent, coverage_weight=coverage_weight)
        active["duration"] += (time.perf_counter() - started) * 1000
        return result

    retrieval.rerank_candidates = timed_rerank
    try:
        rows: list[dict[str, Any]] = []
        for query in queries:
            active["mode"] = "experimental" if experimental else "default"
            active["settings"] = experimental or {}
            active["duration"] = 0.0
            active["additional_duration"] = 0.0
            started = time.perf_counter()
            result = engine.retrieve(query["query"], token_budget=100_000)
            elapsed.append((time.perf_counter() - started) * 1000)
            reranker_elapsed.append(float(active["duration"]))
            ranked = [candidate for candidate in result.candidates if candidate.document_id is not None]
            ids = [candidate.document_id for candidate in ranked]
            if len(ids) != len(set(ids)):
                raise RuntimeError(f"Duplicate result document ID for {query['query_id']}")
            rows.append(
                {
                    "query_id": query["query_id"],
                    "split": "development",
                    "category": query["category"],
                    "topic_id": query["topic_id"],
                    "query": query["query"],
                    "relevant_document_ids": list(query["relevant_document_ids"]),
                    "hard_negative_document_ids": list(query["hard_negative_document_ids"]),
                    "ranked_document_ids": ids[:TOP_K],
                    "relevant_ranks": [i for i, doc_id in enumerate(ids[:TOP_K], 1) if doc_id in set(query["relevant_document_ids"])],
                    "retrieval_time_ms": elapsed[-1],
                    "reranker_time_ms": reranker_elapsed[-1],
                    "stage4_additional_rerank_ms": float(active["additional_duration"]),
                    "candidate_count": len(ranked),
                    "stage_timings_ms": dict(result.diagnostics.stage_ms),
                    "channel_counts": dict(result.diagnostics.channel_counts),
                }
            )
    finally:
        retrieval.rerank_candidates = original_rerank
    return rows, elapsed, reranker_elapsed


def _metric_summary(query_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    metrics = evaluator.calculate_metrics(query_rows, k=TOP_K)
    unanswerable = [row for row in query_rows if not row["relevant_document_ids"]]
    hard_negative_hits = sum(
        bool(set(row["hard_negative_document_ids"]) & set(row["ranked_document_ids"]))
        for row in unanswerable
    )
    return {
        **metrics,
        "miss_rate_at_5": 1.0 - metrics["recall_at_5"],
        "complete_answerable_query_rate": _complete_rate(query_rows),
        "answerable_query_failure_rate": _failure_rate(query_rows),
        "multi_document_completeness": _multi_document_completeness(query_rows),
        "unanswerable_query_count": len(unanswerable),
        "unanswerable_empty_result_queries": sum(not row["ranked_document_ids"] for row in unanswerable),
        "unanswerable_hard_negative_hit_queries": hard_negative_hits,
        "unanswerable_hard_negative_hit_rate": hard_negative_hits / len(unanswerable) if unanswerable else None,
    }


def _complete_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    answerable = [row for row in rows if row["relevant_document_ids"]]
    return sum(set(row["relevant_document_ids"]).issubset(row["ranked_document_ids"]) for row in answerable) / max(1, len(answerable))


def _failure_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    answerable = [row for row in rows if row["relevant_document_ids"]]
    return sum(not set(row["relevant_document_ids"]) & set(row["ranked_document_ids"]) for row in answerable) / max(1, len(answerable))


def _multi_document_completeness(rows: Sequence[Mapping[str, Any]]) -> float | None:
    multi = [row for row in rows if len(row["relevant_document_ids"]) > 1]
    if not multi:
        return None
    return sum(set(row["relevant_document_ids"]).issubset(row["ranked_document_ids"]) for row in multi) / len(multi)


def _bootstrap_quality(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    if [row["query_id"] for row in baseline] != [row["query_id"] for row in candidate]:
        raise ValueError("Paired bootstrap requires identical query order")
    rng = random.Random(BOOTSTRAP_SEED)
    deltas: dict[str, list[float]] = {key: [] for key in ("precision_at_5", "recall_at_5", "miss_rate_at_5", "relative_miss_rate_reduction")}
    if resamples < 1:
        raise ValueError("bootstrap resamples must be positive")
    for _ in range(resamples):
        indices = [rng.randrange(len(baseline)) for _ in baseline]
        base = [baseline[i] for i in indices]
        cand = [candidate[i] for i in indices]
        bm = evaluator.calculate_metrics(base, k=TOP_K)
        cm = evaluator.calculate_metrics(cand, k=TOP_K)
        base_miss, cand_miss = 1.0 - bm["recall_at_5"], 1.0 - cm["recall_at_5"]
        deltas["precision_at_5"].append(cm["precision_at_5"] - bm["precision_at_5"])
        deltas["recall_at_5"].append(cm["recall_at_5"] - bm["recall_at_5"])
        deltas["miss_rate_at_5"].append(cand_miss - base_miss)
        if base_miss > 0:
            deltas["relative_miss_rate_reduction"].append((base_miss - cand_miss) / base_miss)
    return {key: _interval(values) for key, values in deltas.items()}


def _interval(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"lower_95": None, "upper_95": None}
    ordered = sorted(values)
    return {
        "lower_95": ordered[int(0.025 * (len(ordered) - 1))],
        "upper_95": ordered[int(0.975 * (len(ordered) - 1))],
    }


def _paired_counts(base: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"improved": 0, "degraded": 0, "unchanged": 0}
    for first, second in zip(base, candidate):
        relevant = set(first["relevant_document_ids"])
        if not relevant:
            continue
        base_recall = len(relevant & set(first["ranked_document_ids"])) / len(relevant)
        candidate_recall = len(relevant & set(second["ranked_document_ids"])) / len(relevant)
        counts["improved" if candidate_recall > base_recall else "degraded" if candidate_recall < base_recall else "unchanged"] += 1
    return counts


def _latency_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(values),
        "p95_ms": float(np.percentile(np.asarray(values), 95)),
    }


def _classify_latency_gate(point_increase: float, interval: Mapping[str, float | None], limit: float) -> str:
    lower, upper = interval.get("lower_95"), interval.get("upper_95")
    if lower is None or upper is None:
        return "inconclusive"
    if lower > limit:
        return "fail"
    if upper <= limit:
        return "pass"
    return "inconclusive"


def _latency_bootstrap(base: Sequence[Sequence[float]], candidate: Sequence[Sequence[float]], *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Hierarchical paired bootstrap over rounds and query identities."""
    base_array, cand_array = np.asarray(base, dtype=float), np.asarray(candidate, dtype=float)
    if base_array.shape != cand_array.shape or base_array.ndim != 2:
        raise ValueError("Latency bootstrap arrays must be paired rounds by queries")
    rng = np.random.default_rng(seed)
    rounds, queries = base_array.shape
    round_indices = rng.integers(0, rounds, size=(resamples, rounds))
    query_indices = rng.integers(0, queries, size=(resamples, rounds, queries))
    deltas: dict[str, list[float]] = {"median_delta_ms": [], "p95_delta_ms": [], "median_relative_increase": [], "p95_relative_increase": []}
    for sample in range(resamples):
        b_values: list[float] = []
        c_values: list[float] = []
        for picked_round, round_index in enumerate(round_indices[sample]):
            indexes = query_indices[sample, picked_round]
            b_values.extend(base_array[round_index, indexes].tolist())
            c_values.extend(cand_array[round_index, indexes].tolist())
        b = _latency_summary(b_values)
        c = _latency_summary(c_values)
        deltas["median_delta_ms"].append(c["median_ms"] - b["median_ms"])
        deltas["p95_delta_ms"].append(c["p95_ms"] - b["p95_ms"])
        deltas["median_relative_increase"].append(c["median_ms"] / b["median_ms"] - 1 if b["median_ms"] else math.inf)
        deltas["p95_relative_increase"].append(c["p95_ms"] / b["p95_ms"] - 1 if b["p95_ms"] else math.inf)
    return {key: _interval(values) for key, values in deltas.items()}


def run_development_grid(selected_names: set[str] | None = None) -> dict[str, Any]:
    """Run the fixed grid on development only; outputs are exclusive new files."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    documents_all, queries_all = evaluator.load_benchmark()
    documents = sorted((d for d in documents_all if d["split"] == "development"), key=lambda d: d["document_id"])
    queries = sorted((q for q in queries_all if q["split"] == "development"), key=lambda q: q["query_id"])
    if not queries or any(q["split"] != "development" for q in queries):
        raise RuntimeError("Stage 4 runner is restricted to development")
    stage2 = evaluator.load_retrieval_config(BENCHMARK_DIR / "configs" / "stage4_candidate.json")
    grid = _configuration_grid(stage2)
    if selected_names is not None:
        known_names = {row["name"] for row in grid}
        unknown = selected_names - known_names
        if unknown:
            raise ValueError(f"Unknown experiment selection: {sorted(unknown)}")
        selected_names = selected_names | {BASELINE_NAME}
        grid = [row for row in grid if row["name"] in selected_names]
    original_baseline = json.loads((BENCHMARK_DIR / "results" / "baseline_development_stage4_preflight.json").read_text(encoding="utf-8"))
    expected_base_rows = original_baseline["query_results"]

    from huggingface_hub import snapshot_download
    from mikoni_retrieval import RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider
    import torch

    torch.set_num_threads(4)

    cold_started = time.perf_counter()
    snapshot_started = time.perf_counter()
    snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    snapshot_lookup_ms = (time.perf_counter() - snapshot_started) * 1000
    provider_started = time.perf_counter()
    provider = SentenceTransformerProvider(snapshot)
    provider_init_ms = (time.perf_counter() - provider_started) * 1000
    try:
        from stage4_preflight import _working_set_bytes

        working_set_after_model = _working_set_bytes()
    except (ImportError, OSError):
        working_set_after_model = None
    import tempfile

    with tempfile.TemporaryDirectory(prefix="mikoni-rag-stage4-") as temp_name:
        sqlite_started = time.perf_counter()
        repository, vector_store, client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        sqlite_setup_ms = (time.perf_counter() - sqlite_started) * 1000
        records = repository.get_indexable_chunks()
        embedding_started = time.perf_counter()
        corpus_embeddings = provider.embed([record["chunk"].text for record in records])
        corpus_embedding_ms = (time.perf_counter() - embedding_started) * 1000
        index_started = time.perf_counter()
        vector_store.upsert(records, corpus_embeddings)
        vector_index_ms = (time.perf_counter() - index_started) * 1000
        cold_setup_total_ms = (time.perf_counter() - cold_started) * 1000

        engines = {
            row["name"]: RetrievalEngine(
                repository,
                vector_store=vector_store,
                embedding_provider=provider,
                config=_retrieval_config(row),
            )
            for row in grid
        }
        # One warm-up per configuration; outputs discarded.
        for row in grid:
            _run_queries(engines[row["name"]], queries, row)

        measured: dict[str, list[list[dict[str, Any]]]] = {row["name"]: [] for row in grid}
        paired_latency: dict[str, list[list[float]]] = {row["name"]: [] for row in grid}
        paired_rerank: dict[str, list[list[float]]] = {row["name"]: [] for row in grid}
        paired_base_latency: dict[str, list[list[float]]] = {row["name"]: [] for row in grid}
        paired_base_rerank: dict[str, list[list[float]]] = {row["name"]: [] for row in grid}
        controls = [row for row in grid if row["name"] != BASELINE_NAME]
        expected_baseline_ranking = [row["ranked_document_ids"] for row in expected_base_rows]
        for round_index in range(5):
            rows, times, rerank_times = _run_queries(engines[BASELINE_NAME], queries, grid[0])
            if [row["ranked_document_ids"] for row in rows] != expected_baseline_ranking:
                raise RuntimeError("Repeated C0 control no longer matches the saved development baseline")
            measured[BASELINE_NAME].append(rows)
            paired_latency[BASELINE_NAME].append(times)
            paired_rerank[BASELINE_NAME].append(rerank_times)
        paired_base_latency[BASELINE_NAME] = paired_latency[BASELINE_NAME]
        paired_base_rerank[BASELINE_NAME] = paired_rerank[BASELINE_NAME]
        for row in controls:
            name = row["name"]
            for round_index in range(5):
                if round_index % 2 == 0:
                    base_rows, base_times, base_rerank = _run_queries(engines[BASELINE_NAME], queries, grid[0])
                    candidate_rows, candidate_times, candidate_rerank = _run_queries(engines[name], queries, row)
                else:
                    candidate_rows, candidate_times, candidate_rerank = _run_queries(engines[name], queries, row)
                    base_rows, base_times, base_rerank = _run_queries(engines[BASELINE_NAME], queries, grid[0])
                if [item["ranked_document_ids"] for item in base_rows] != expected_baseline_ranking:
                    raise RuntimeError("Paired C0 control no longer matches the saved development baseline")
                measured[name].append(candidate_rows)
                paired_latency[name].append(candidate_times)
                paired_rerank[name].append(candidate_rerank)
                paired_base_latency[name].append(base_times)
                paired_base_rerank[name].append(base_rerank)

        # Each variant is executed once per paired round; select first deterministic
        # quality result after verifying all repeated top-five rankings match.
        quality_rows: dict[str, list[dict[str, Any]]] = {BASELINE_NAME: measured[BASELINE_NAME][0]}
        for row in controls:
            runs = measured[row["name"]]
            ranked = [run for run in runs]
            if any([[r["ranked_document_ids"] for r in run] != [r["ranked_document_ids"] for r in ranked[0]] for run in ranked[1:]]):
                raise RuntimeError(f"Non-deterministic rankings detected for {row['name']}")
            quality_rows[row["name"]] = ranked[0]
        if [r["ranked_document_ids"] for r in quality_rows[BASELINE_NAME]] != [r["ranked_document_ids"] for r in expected_base_rows]:
            raise RuntimeError("Stage 4 C0 did not reproduce the saved baseline rankings")
        if _metric_summary(quality_rows[BASELINE_NAME]) != _metric_summary(expected_base_rows):
            raise RuntimeError("Stage 4 C0 did not reproduce the saved baseline metrics")

        baseline_quality = _metric_summary(quality_rows[BASELINE_NAME])
        runtime = {
            "local_snapshot_revision": Path(snapshot).name,
            "cold_setup_ms": {
                "snapshot_lookup_ms": snapshot_lookup_ms,
                "provider_initialization_ms": provider_init_ms,
                "temporary_sqlite_setup_and_corpus_insert_ms": sqlite_setup_ms,
                "corpus_embedding_ms": corpus_embedding_ms,
                "ephemeral_chroma_index_insert_ms": vector_index_ms,
                "total_ms": cold_setup_total_ms,
                "process_working_set_after_model_init_bytes": working_set_after_model,
                "memory_measurement_note": "process-wide approximate working set; not model-only",
            },
            "warmup_passes_per_configuration": 1,
            "paired_latency_rounds": 5,
            "query_count_per_round": len(queries),
            "execution_order": "alternate baseline-first and candidate-first rounds; candidate order reverses on odd rounds",
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cpu": platform.processor(),
                "torch_device": "cpu",
                "torch_threads": __import__("torch").get_num_threads(),
                "chromadb": importlib.metadata.version("chromadb"),
                "sentence_transformers": importlib.metadata.version("sentence-transformers"),
                "torch": importlib.metadata.version("torch"),
            },
        }
        run_reports: list[dict[str, Any]] = []
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        for row in grid:
            name = row["name"]
            qrows = quality_rows[name]
            quality = _metric_summary(qrows)
            miss_reduction = (
                (baseline_quality["miss_rate_at_5"] - quality["miss_rate_at_5"]) / baseline_quality["miss_rate_at_5"]
                if baseline_quality["miss_rate_at_5"] else None
            )
            quality["relative_miss_rate_reduction"] = miss_reduction
            if name == BASELINE_NAME:
                candidate_lat = paired_latency[name]
                candidate_rerank = paired_rerank[name]
                baseline_for_variant = paired_base_latency[name]
                baseline_rerank_for_variant = paired_base_rerank[name]
                latency_ci = {"median_delta_ms": {"lower_95": 0.0, "upper_95": 0.0}, "p95_delta_ms": {"lower_95": 0.0, "upper_95": 0.0}, "median_relative_increase": {"lower_95": 0.0, "upper_95": 0.0}, "p95_relative_increase": {"lower_95": 0.0, "upper_95": 0.0}}
            else:
                candidate_lat = paired_latency[name]
                candidate_rerank = paired_rerank[name]
                baseline_for_variant = paired_base_latency[name]
                baseline_rerank_for_variant = paired_base_rerank[name]
                latency_ci = _latency_bootstrap(baseline_for_variant, candidate_lat, seed=BOOTSTRAP_SEED)
            flat_latency = [value for run in candidate_lat for value in run]
            flat_rerank = [value for run in candidate_rerank for value in run]
            additional_rerank_flat = [
                float(query_row["stage4_additional_rerank_ms"])
                for run in measured[name]
                for query_row in run
            ]
            baseline_latency_flat = [value for run in baseline_for_variant for value in run]
            baseline_rerank_flat = [value for run in baseline_rerank_for_variant for value in run]
            latency = _latency_summary(flat_latency)
            base_latency = _latency_summary(baseline_latency_flat)
            latency["median_absolute_delta_ms"] = latency["median_ms"] - base_latency["median_ms"]
            latency["p95_absolute_delta_ms"] = latency["p95_ms"] - base_latency["p95_ms"]
            latency["median_relative_increase"] = latency["median_ms"] / base_latency["median_ms"] - 1 if base_latency["median_ms"] else None
            latency["p95_relative_increase"] = latency["p95_ms"] / base_latency["p95_ms"] - 1 if base_latency["p95_ms"] else None
            latency["paired_bootstrap_95_ci"] = latency_ci
            rerank_summary = _latency_summary(flat_rerank)
            rerank_summary["median_delta_vs_control_ms"] = rerank_summary["median_ms"] - statistics.median(baseline_rerank_flat)
            rerank_summary["p95_delta_vs_control_ms"] = rerank_summary["p95_ms"] - float(np.percentile(baseline_rerank_flat, 95))
            additional_rerank_summary = _latency_summary(additional_rerank_flat)
            bootstrap = _bootstrap_quality(quality_rows[BASELINE_NAME], qrows)
            counts = _paired_counts(quality_rows[BASELINE_NAME], qrows)
            median_latency_state = _classify_latency_gate(
                latency["median_relative_increase"],
                latency_ci["median_relative_increase"],
                0.10,
            )
            p95_latency_state = _classify_latency_gate(
                latency["p95_relative_increase"],
                latency_ci["p95_relative_increase"],
                0.20,
            )
            guardrails = {
                "precision_at_5": quality["precision_at_5"] >= baseline_quality["precision_at_5"],
                "mrr_at_5": quality["mrr_at_5"] >= baseline_quality["mrr_at_5"],
                "median_latency_within_10_percent": median_latency_state,
                "p95_latency_within_20_percent": p95_latency_state,
                "latency_classification": "pass" if median_latency_state == p95_latency_state == "pass" else "fail" if "fail" in {median_latency_state, p95_latency_state} else "inconclusive",
            }
            result_payload = {
                "benchmark": "advanced_rag_v2",
                "schema_version": 1,
                "experiment_id": name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "split": "development",
                "dataset": {
                    "corpus_sha256": evaluator._sha256(evaluator.CORPUS_PATH),
                    "judgments_sha256": evaluator._sha256(evaluator.QUERIES_PATH),
                },
                "protocol": {
                    "primary_metric": "answerable macro MissRate@5 = 1 - Recall@5",
                    "target_relative_error_reduction": TARGET_RELATIVE_MISS_REDUCTION,
                    "quality_guardrails": {"precision_at_5_min": baseline_quality["precision_at_5"], "mrr_at_5_min": baseline_quality["mrr_at_5"]},
                    "latency_guardrails": {"median_relative_increase_max": 0.10, "p95_relative_increase_max": 0.20},
                    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                },
                "configuration": row,
                "metrics": quality,
                "absolute_deltas_vs_baseline": {
                    "precision_at_5": quality["precision_at_5"] - baseline_quality["precision_at_5"],
                    "recall_at_5": quality["recall_at_5"] - baseline_quality["recall_at_5"],
                    "mrr_at_5": quality["mrr_at_5"] - baseline_quality["mrr_at_5"],
                    "miss_rate_at_5": quality["miss_rate_at_5"] - baseline_quality["miss_rate_at_5"],
                },
                "bootstrap_95_ci": bootstrap,
                "paired_query_recall_counts": counts,
                "latency": latency,
                "reranker_latency": rerank_summary,
                "additional_experimental_reranking_latency": additional_rerank_summary,
                "guardrails": guardrails,
                "runtime": runtime,
                "storage_isolation": {"sqlite": "temporary directory", "chroma": "EphemeralClient", "split_guard": "development-only", "heldout_query_level_data_used": False, "production_paths_used": False},
                "query_results": qrows,
            }
            slug = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
            result_path = BENCHMARK_DIR / "results" / f"stage4_{timestamp}_{slug}.json"
            saved_path = evaluator.write_result(result_payload, result_path)
            run_reports.append({"experiment_id": name, "result_path": saved_path.relative_to(ROOT).as_posix(), "metrics": quality, "latency": latency, "reranker_latency": rerank_summary, "additional_experimental_reranking_latency": additional_rerank_summary, "guardrails": guardrails, "paired_query_recall_counts": counts, "bootstrap_95_ci": bootstrap})

        # Hard-coded bounded eligibility/selection rule for the only combination.
        reranker_reports = [report for report in run_reports if report["experiment_id"] in {"R10-deterministic", "R20-deterministic", "R10-no-title-heading", "R10-no-identifier"}]
        stage2_reports = [report for report in run_reports if report["experiment_id"] in {"QE-query-expansion", "CF-cosine-filter", "QE-CF-stage2-candidate"}]
        reranker_eligible = [report for report in reranker_reports if report["guardrails"]["precision_at_5"] and report["guardrails"]["mrr_at_5"] and report["guardrails"]["latency_classification"] == "pass"]
        stage2_eligible = [report for report in stage2_reports if report["guardrails"]["precision_at_5"] and report["guardrails"]["mrr_at_5"] and report["guardrails"]["latency_classification"] == "pass"]
        combo_decision = "skipped: no individually eligible reranker and Stage 2 candidate both reduced development MissRate point estimate"
        if reranker_eligible and stage2_eligible:
            best_rerank = min(reranker_eligible, key=lambda item: item["metrics"]["miss_rate_at_5"])
            best_stage2 = min(stage2_eligible, key=lambda item: item["metrics"]["miss_rate_at_5"])
            if best_rerank["metrics"]["miss_rate_at_5"] < baseline_quality["miss_rate_at_5"] and best_stage2["metrics"]["miss_rate_at_5"] < baseline_quality["miss_rate_at_5"]:
                stage2_row = next(row for row in grid if row["name"] == best_stage2["experiment_id"])
                rerank_row = next(row for row in grid if row["name"] == best_rerank["experiment_id"])
                combo_row = {
                    **stage2_row,
                    "name": "COMBO-conditional",
                    "description": f"Conditional combination of {stage2_row['name']} with {rerank_row['name']}; preregistered selection rule.",
                    "experimental_reranker": rerank_row["experimental_reranker"],
                    "combined_components": [stage2_row["name"], rerank_row["name"]],
                }
                combo_engine = RetrievalEngine(
                    repository,
                    vector_store=vector_store,
                    embedding_provider=provider,
                    config=_retrieval_config(combo_row),
                )
                _run_queries(engines[BASELINE_NAME], queries, grid[0])
                _run_queries(combo_engine, queries, combo_row)
                combo_base_rounds: list[list[float]] = []
                combo_latency_rounds: list[list[float]] = []
                combo_reranker_rounds: list[list[float]] = []
                combo_rankings: list[list[dict[str, Any]]] = []
                combo_base_rows: list[dict[str, Any]] = []
                for round_index in range(5):
                    if round_index % 2 == 0:
                        combo_base_rows, base_times, base_rerank = _run_queries(engines[BASELINE_NAME], queries, grid[0])
                        combo_rows, combo_times, combo_rerank = _run_queries(combo_engine, queries, combo_row)
                    else:
                        combo_rows, combo_times, combo_rerank = _run_queries(combo_engine, queries, combo_row)
                        combo_base_rows, base_times, base_rerank = _run_queries(engines[BASELINE_NAME], queries, grid[0])
                    combo_rankings.append(combo_rows)
                    combo_base_rounds.append(base_times)
                    combo_latency_rounds.append(combo_times)
                    combo_reranker_rounds.append(combo_rerank)
                first_combo = combo_rankings[0]
                if any(
                    [r["ranked_document_ids"] for r in run]
                    != [r["ranked_document_ids"] for r in first_combo]
                    for run in combo_rankings[1:]
                ):
                    raise RuntimeError("Conditional combination produced non-deterministic rankings")
                combo_metrics = _metric_summary(first_combo)
                combo_metrics["relative_miss_rate_reduction"] = (
                    (baseline_quality["miss_rate_at_5"] - combo_metrics["miss_rate_at_5"])
                    / baseline_quality["miss_rate_at_5"]
                    if baseline_quality["miss_rate_at_5"]
                    else None
                )
                combo_ci = _latency_bootstrap(combo_base_rounds, combo_latency_rounds, seed=BOOTSTRAP_SEED)
                base_lat_flat = [v for run in combo_base_rounds for v in run]
                combo_lat_flat = [v for run in combo_latency_rounds for v in run]
                base_rerank_flat = [v for run in combo_reranker_rounds for v in run]
                # The custom reranker is timed within the combined execution.
                combo_rerank_flat = [row["reranker_time_ms"] for run in combo_rankings for row in run]
                combo_additional_rerank_flat = [row["stage4_additional_rerank_ms"] for run in combo_rankings for row in run]
                combo_latency = _latency_summary(combo_lat_flat)
                combo_base_latency = _latency_summary(base_lat_flat)
                combo_latency.update({
                    "median_absolute_delta_ms": combo_latency["median_ms"] - combo_base_latency["median_ms"],
                    "p95_absolute_delta_ms": combo_latency["p95_ms"] - combo_base_latency["p95_ms"],
                    "median_relative_increase": combo_latency["median_ms"] / combo_base_latency["median_ms"] - 1,
                    "p95_relative_increase": combo_latency["p95_ms"] / combo_base_latency["p95_ms"] - 1,
                    "paired_bootstrap_95_ci": combo_ci,
                })
                combo_med_state = _classify_latency_gate(combo_latency["median_relative_increase"], combo_ci["median_relative_increase"], 0.10)
                combo_p95_state = _classify_latency_gate(combo_latency["p95_relative_increase"], combo_ci["p95_relative_increase"], 0.20)
                combo_guardrails = {
                    "precision_at_5": combo_metrics["precision_at_5"] >= baseline_quality["precision_at_5"],
                    "mrr_at_5": combo_metrics["mrr_at_5"] >= baseline_quality["mrr_at_5"],
                    "median_latency_within_10_percent": combo_med_state,
                    "p95_latency_within_20_percent": combo_p95_state,
                    "latency_classification": "pass" if combo_med_state == combo_p95_state == "pass" else "fail" if "fail" in {combo_med_state, combo_p95_state} else "inconclusive",
                }
                combo_rerank_summary = _latency_summary(combo_rerank_flat)
                combo_rerank_summary["median_delta_vs_control_ms"] = combo_rerank_summary["median_ms"] - statistics.median(base_rerank_flat)
                combo_rerank_summary["p95_delta_vs_control_ms"] = combo_rerank_summary["p95_ms"] - float(np.percentile(base_rerank_flat, 95))
                combo_additional_rerank_summary = _latency_summary(combo_additional_rerank_flat)
                combo_path = BENCHMARK_DIR / "results" / f"stage4_{timestamp}_combo_conditional.json"
                combo_payload = {
                    "benchmark": "advanced_rag_v2",
                    "schema_version": 1,
                    "experiment_id": "COMBO-conditional",
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "split": "development",
                    "dataset": {"corpus_sha256": evaluator._sha256(evaluator.CORPUS_PATH), "judgments_sha256": evaluator._sha256(evaluator.QUERIES_PATH)},
                    "protocol": {"primary_metric": "answerable macro MissRate@5 = 1 - Recall@5", "target_relative_error_reduction": TARGET_RELATIVE_MISS_REDUCTION, "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED, "latency_guardrails": {"median_relative_increase_max": 0.10, "p95_relative_increase_max": 0.20}},
                    "configuration": combo_row,
                    "metrics": combo_metrics,
                    "absolute_deltas_vs_baseline": {key: combo_metrics[key] - baseline_quality[key] for key in ("precision_at_5", "recall_at_5", "mrr_at_5", "miss_rate_at_5")},
                    "bootstrap_95_ci": _bootstrap_quality(quality_rows[BASELINE_NAME], first_combo),
                    "paired_query_recall_counts": _paired_counts(quality_rows[BASELINE_NAME], first_combo),
                    "latency": combo_latency,
                    "reranker_latency": combo_rerank_summary,
                    "additional_experimental_reranking_latency": combo_additional_rerank_summary,
                    "guardrails": combo_guardrails,
                    "runtime": runtime,
                    "storage_isolation": {"sqlite": "temporary directory", "chroma": "EphemeralClient", "split_guard": "development-only", "heldout_query_level_data_used": False, "production_paths_used": False},
                    "query_results": first_combo,
                }
                combo_saved = evaluator.write_result(combo_payload, combo_path)
                run_reports.append({"experiment_id": "COMBO-conditional", "result_path": combo_saved.relative_to(ROOT).as_posix(), "metrics": combo_metrics, "latency": combo_latency, "reranker_latency": combo_rerank_summary, "additional_experimental_reranking_latency": combo_additional_rerank_summary, "guardrails": combo_guardrails, "paired_query_recall_counts": combo_payload["paired_query_recall_counts"], "bootstrap_95_ci": combo_payload["bootstrap_95_ci"]})
                combo_decision = f"executed once from {stage2_row['name']} + {rerank_row['name']} after both passed individual eligibility; see {combo_saved.relative_to(ROOT).as_posix()}"
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "split": "development",
            "baseline_reproduced": True,
            "baseline_metrics": baseline_quality,
            "experiment_count": len(run_reports),
            "experiments": run_reports,
            "conditional_combination_decision": combo_decision,
            "no_heldout_evaluation": True,
        }
        summary_path = BENCHMARK_DIR / "results" / f"stage4_{timestamp}_grid_summary.json"
        summary["summary_result_path"] = evaluator.write_result(summary, summary_path).relative_to(ROOT).as_posix()
        return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development",), default="development")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-best", action="store_true", help="Repeat the best observed development configuration with paired latency measurements.")
    mode.add_argument("--measure-reranker-costs", action="store_true", help="Measure the four pre-registered reranker variants and their Stage 4 feature-scoring cost.")
    args = parser.parse_args(argv)
    if args.verify_best:
        selected = {"R10-no-identifier"}
    elif args.measure_reranker_costs:
        selected = {"R10-deterministic", "R20-deterministic", "R10-no-title-heading", "R10-no-identifier"}
    else:
        selected = None
    report = run_development_grid(selected)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
