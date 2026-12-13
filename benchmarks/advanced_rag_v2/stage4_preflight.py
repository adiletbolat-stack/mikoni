"""Development-only Stage 4 pre-approval timing and candidate-oracle analysis."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


BENCHMARK_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = BENCHMARK_DIR.parents[1]
DEFAULT_OUTPUT = BENCHMARK_DIR / "diagnostics" / "stage4_preapproval_candidate_pool.json"
BASELINE_RESULT = BENCHMARK_DIR / "results" / "baseline_development_stage4_preflight.json"
ORACLE_DEPTHS = (5, 10, 15, 20, 30)
FULL_DEVELOPMENT_DEPTH = 55
TOP_K = 5

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import evaluate as evaluator  # noqa: E402


def relative_error_reduction(baseline_miss_rate: float, observed_miss_rate: float) -> float | None:
    """Return relative error reduction, or None when its denominator is zero."""
    if baseline_miss_rate < 0 or observed_miss_rate < 0:
        raise ValueError("Miss rates must be non-negative")
    if baseline_miss_rate == 0:
        return None
    return (baseline_miss_rate - observed_miss_rate) / baseline_miss_rate


def calculate_oracle_metrics(
    queries: Sequence[Mapping[str, Any]],
    available_document_ids: Mapping[str, set[str]],
    *,
    k: int = TOP_K,
) -> dict[str, Any]:
    """Compute perfect-reranker ceilings using only documents in each pool."""
    if not queries:
        raise ValueError("At least one query is required")
    if k < 1:
        raise ValueError("k must be positive")

    metric_rows: list[dict[str, Any]] = []
    candidate_recall_values: list[float] = []
    complete_count = 0
    available_relevant_total = 0
    relevant_total = 0
    for query in queries:
        query_id = query["query_id"]
        relevant = query["relevant_document_ids"]
        pool = available_document_ids.get(query_id, set())
        available_relevant = sorted(set(relevant) & pool)
        relevant_total += len(relevant)
        available_relevant_total += len(available_relevant)
        if relevant:
            candidate_recall_values.append(len(available_relevant) / len(relevant))
            if len(available_relevant) == len(relevant) and len(relevant) <= k:
                complete_count += 1
        # The oracle places every available relevant item first. The evaluator
        # retains its fixed five-slot precision and answerable-only recall.
        metric_rows.append(
            {
                "relevant_document_ids": list(relevant),
                "ranked_document_ids": available_relevant[:k],
            }
        )

    metrics = evaluator.calculate_metrics(metric_rows, k=k)
    oracle_miss_rate = 1.0 - metrics["recall_at_5"]
    return {
        "candidate_recall_at_pool": statistics.mean(candidate_recall_values),
        "oracle_precision_at_5": metrics["precision_at_5"],
        "oracle_recall_at_5": metrics["recall_at_5"],
        "oracle_miss_rate_at_5": oracle_miss_rate,
        "max_relative_miss_rate_reduction": None,
        "oracle_complete_answerable_queries": complete_count,
        "answerable_query_count": metrics["answerable_query_count"],
        "relevant_pairs_available": available_relevant_total,
        "relevant_pair_count": relevant_total,
    }


class _StageProfiler:
    """Time existing call boundaries without changing retrieval behavior."""

    def __init__(self) -> None:
        self.current: dict[str, float] | None = None
        self._restorers: list[tuple[Any, str, Any]] = []

    def _wrap(self, owner: Any, name: str, label: str) -> None:
        original = getattr(owner, name)

        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = (time.perf_counter() - started) * 1000
                if self.current is not None:
                    self.current[label] = self.current.get(label, 0.0) + elapsed

        self._restorers.append((owner, name, original))
        setattr(owner, name, timed)

    def install(self, provider: Any, vector_store: Any) -> None:
        import mikoni_retrieval as retrieval_module

        self._wrap(provider, "embed", "query_embedding")
        self._wrap(vector_store, "search", "vector_search_inclusive")
        self._wrap(retrieval_module, "reciprocal_rank_fusion", "rrf_fusion")
        self._wrap(retrieval_module, "deduplicate_candidates", "deduplication")
        self._wrap(retrieval_module, "rerank_candidates", "existing_reranker")

    def start(self) -> None:
        self.current = {}

    def finish(self) -> dict[str, float]:
        row = self.current or {}
        self.current = None
        return dict(row)

    def restore(self) -> None:
        self.current = None
        for owner, name, original in reversed(self._restorers):
            setattr(owner, name, original)
        self._restorers.clear()


def _percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((p * len(ordered) + 0.999999) - 1)))
    return ordered[index]


def _latency_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for row in rows for key in row if key != "elapsed_ms"})
    elapsed = [float(row["elapsed_ms"]) for row in rows]
    stages: dict[str, Any] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            stages[key] = {
                "median_ms": statistics.median(values),
                "p95_ms": _percentile(values, 0.95),
            }
    return {
        "query_observation_count": len(elapsed),
        "median_ms": statistics.median(elapsed) if elapsed else None,
        "p95_ms": _percentile(elapsed, 0.95),
        "stages": stages,
    }


def _working_set_bytes() -> int | None:
    """Read this process's Windows working set when the OS API is available."""
    if os.name != "nt":
        return None

    from ctypes import wintypes

    class _ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    try:
        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        get_memory_info.restype = wintypes.BOOL
        success = get_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        )
        return int(counters.WorkingSetSize) if success else None
    except (AttributeError, OSError, TypeError):
        return None


def _candidate_ids(result: Any) -> set[str]:
    return {
        candidate.document_id
        for candidate in result.candidates
        if candidate.document_id is not None
    }


def _candidate_by_document(result: Any) -> dict[str, Any]:
    return {
        candidate.document_id: candidate
        for candidate in result.candidates
        if candidate.document_id is not None
    }


def _run_queries(
    engine: Any,
    queries: Sequence[Mapping[str, Any]],
    profiler: _StageProfiler,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    for query in queries:
        profiler.start()
        started = time.perf_counter()
        retrieval = engine.retrieve(query["query"], token_budget=100_000)
        elapsed_ms = (time.perf_counter() - started) * 1000
        component = profiler.finish()
        result = {
            "query": query,
            "retrieval": retrieval,
            "component_timings_ms": component,
            "elapsed_ms": elapsed_ms,
        }
        results.append(result)
        stage = retrieval.diagnostics.stage_ms
        vector_inclusive = component.get("vector_search_inclusive", 0.0)
        embedding = component.get("query_embedding", 0.0)
        timings.append(
            {
                "elapsed_ms": elapsed_ms,
                "query_embedding_ms": embedding,
                "vector_search_inclusive_ms": vector_inclusive,
                "vector_backend_excluding_embedding_ms": max(
                    0.0, vector_inclusive - embedding
                ),
                "fts5_stage_ms": float(stage.get("fts5", 0.0)),
                "rrf_fusion_ms": component.get("rrf_fusion", 0.0),
                "deduplication_ms": component.get("deduplication", 0.0),
                "existing_reranker_ms": component.get("existing_reranker", 0.0),
                "ranking_other_ms": max(
                    0.0,
                    float(stage.get("ranking_deduplication", 0.0))
                    - component.get("rrf_fusion", 0.0)
                    - component.get("deduplication", 0.0)
                    - component.get("existing_reranker", 0.0),
                ),
                "context_ms": float(stage.get("context", 0.0)),
                "engine_total_ms": float(stage.get("total", 0.0)),
            }
        )
    return results, timings


def _query_pool_stats(
    query: Mapping[str, Any], result: Any, expanded_result: Any
) -> dict[str, Any]:
    by_id = _candidate_by_document(result)
    full_by_id = _candidate_by_document(expanded_result)
    fts = {
        document_id
        for document_id, candidate in by_id.items()
        if "fts5" in candidate.channel_ranks
    }
    vector = {
        document_id
        for document_id, candidate in by_id.items()
        if "vector" in candidate.channel_ranks
    }
    structured = {
        document_id
        for document_id, candidate in by_id.items()
        if "structured" in candidate.channel_ranks
    }
    channel_union = fts | vector | structured
    fused = _candidate_ids(result)
    relevant = set(query["relevant_document_ids"])
    expanded_ids = _candidate_ids(expanded_result)
    final_top5 = [candidate.document_id for candidate in result.candidates[:TOP_K]]
    full_candidates = {
        document_id: {
            "channel_ranks": dict(candidate.channel_ranks),
            "channel_metrics": dict(candidate.channel_metrics),
        }
        for document_id, candidate in full_by_id.items()
    }
    return {
        "query_id": query["query_id"],
        "category": query["category"],
        "answerable": bool(relevant),
        "channel_candidate_counts": {
            "fts5": len(fts),
            "vector": len(vector),
            "structured": len(structured),
        },
        "fts5_vector_overlap": len(fts & vector),
        "unique_pre_fusion_union_count": len(channel_union),
        "unique_post_fusion_count": len(fused),
        "union_equals_returned_fused_candidates": channel_union == fused,
        "relevant_available_pre_fusion": sorted(relevant & channel_union),
        "relevant_available_post_fusion": sorted(relevant & fused),
        "relevant_missing_under_current_channel_limits": sorted(relevant - fused),
        "relevant_missing_at_default_but_found_at_full_depth": sorted(
            relevant & (expanded_ids - fused)
        ),
        "relevant_missing_even_at_full_depth": sorted(relevant - expanded_ids),
        "final_top5_document_ids": final_top5,
        "final_top5_relevant_document_ids": sorted(relevant & set(final_top5)),
        "full_depth_candidate_provenance": full_candidates,
    }


def build_preflight(output_path: Path) -> dict[str, Any]:
    config_path = BENCHMARK_DIR / "configs" / "baseline.json"
    config_json = evaluator.load_retrieval_config(config_path)
    from mikoni_retrieval import RetrievalConfig, RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider
    import chromadb
    import huggingface_hub
    import numpy
    import sentence_transformers
    import torch
    import transformers

    base_kwargs = evaluator._retrieval_config_kwargs(config_json)
    base_config = RetrievalConfig(**base_kwargs)
    all_documents, all_queries = evaluator.load_benchmark()
    documents = sorted(
        (doc for doc in all_documents if doc["split"] == "development"),
        key=lambda doc: doc["document_id"],
    )
    queries = sorted(
        (query for query in all_queries if query["split"] == "development"),
        key=lambda query: query["query_id"],
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    started = time.perf_counter()
    model_snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    snapshot_lookup_ms = (time.perf_counter() - started) * 1000
    model_revision = Path(model_snapshot).name
    if model_revision != evaluator.EMBEDDING_MODEL_REVISION:
        raise RuntimeError("The cached embedding snapshot does not match the pinned revision")

    memory_before_model = _working_set_bytes()
    started = time.perf_counter()
    provider = SentenceTransformerProvider(model_snapshot)
    model_initialization_ms = (time.perf_counter() - started) * 1000
    memory_after_model = _working_set_bytes()
    model_snapshot_bytes = sum(
        path.stat().st_size
        for path in Path(model_snapshot).rglob("*")
        if path.is_file()
    )
    cache_root = Path(model_snapshot).parents[2]
    cached_model_directories = sorted(
        path.name for path in cache_root.glob("models--*") if path.is_dir()
    )
    cached_cross_encoder_directories = [
        name
        for name in cached_model_directories
        if "cross-encoder" in name.casefold() or "reranker" in name.casefold()
    ]

    with tempfile.TemporaryDirectory(prefix="mikoni-rag-v2-stage4-preflight-") as temp_name:
        total_setup_started = time.perf_counter()
        setup_started = time.perf_counter()
        repository, vector_store, client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        sqlite_setup_ms = (time.perf_counter() - setup_started) * 1000

        records = repository.get_indexable_chunks()
        embed_started = time.perf_counter()
        embeddings = provider.embed([record["chunk"].text for record in records])
        corpus_embedding_ms = (time.perf_counter() - embed_started) * 1000
        index_started = time.perf_counter()
        vector_store.upsert(records, embeddings)
        vector_index_ms = (time.perf_counter() - index_started) * 1000
        setup_total_ms = (time.perf_counter() - total_setup_started) * 1000

        profiler = _StageProfiler()
        profiler.install(provider, vector_store)
        try:
            baseline_engine = RetrievalEngine(
                repository,
                vector_store=vector_store,
                embedding_provider=provider,
                config=base_config,
            )
            # Warm every fixed development query before measuring the baseline.
            baseline_results, _ = _run_queries(baseline_engine, queries, profiler)
            baseline_rounds: list[list[dict[str, Any]]] = []
            baseline_timings: list[dict[str, Any]] = []
            for round_index in range(5):
                print(f"Warm baseline timing pass {round_index + 1}/5", flush=True)
                round_results, round_timings = _run_queries(
                    baseline_engine, queries, profiler
                )
                baseline_rounds.append(round_results)
                baseline_timings.extend(round_timings)
            baseline_results = baseline_rounds[-1]

            depth_specs: list[dict[str, Any]] = []
            depth_result_by_value: dict[int, list[dict[str, Any]]] = {}
            depth_latency_by_value: dict[int, dict[str, Any]] = {}
            base_limits = dict(base_config.channel_limits)
            for depth in (*ORACLE_DEPTHS, FULL_DEVELOPMENT_DEPTH):
                print(f"Candidate-pool diagnostic depth {depth}", flush=True)
                limits = dict(base_limits)
                limits["fts5"] = depth
                limits["vector"] = depth
                depth_config = RetrievalConfig(
                    **base_kwargs,
                    channel_limits=limits,
                )
                depth_engine = RetrievalEngine(
                    repository,
                    vector_store=vector_store,
                    embedding_provider=provider,
                    config=depth_config,
                )
                _run_queries(depth_engine, queries, profiler)  # warm-up only
                depth_results, depth_timings = _run_queries(
                    depth_engine, queries, profiler
                )
                depth_result_by_value[depth] = depth_results
                depth_latency_by_value[depth] = _latency_summary(depth_timings)
                depth_specs.append(
                    {
                        "per_channel_limit": depth,
                        "effective_channel_limits": limits,
                        "results": depth_results,
                    }
                )

            collection_names = {
                getattr(item, "name", item) for item in client.list_collections()
            }
            if collection_names != {vector_store.config.collection_name}:
                raise RuntimeError("Unexpected Chroma collection in the isolated client")
        finally:
            profiler.restore()

    saved_baseline = json.loads(BASELINE_RESULT.read_text(encoding="utf-8"))
    baseline_query_results = []
    for row in baseline_results:
        ranked_ids = [
            candidate.document_id
            for candidate in row["retrieval"].candidates[:TOP_K]
            if candidate.document_id is not None
        ]
        row["ranked_document_ids"] = ranked_ids
        baseline_query_results.append(
            {
                "query_id": row["query"]["query_id"],
                "ranked_document_ids": ranked_ids,
            }
        )
    expected_rankings = {
        row["query_id"]: row["ranked_document_ids"]
        for row in saved_baseline["query_results"]
    }
    observed_rankings = {
        row["query_id"]: row["ranked_document_ids"] for row in baseline_query_results
    }
    if observed_rankings != expected_rankings:
        raise RuntimeError("Warm baseline ranks differ from the saved Stage 4 preflight baseline")

    baseline_metrics = evaluator.calculate_metrics(
        [
            {
                "relevant_document_ids": list(row["query"]["relevant_document_ids"]),
                "ranked_document_ids": row["ranked_document_ids"],
            }
            for row in baseline_results
        ]
    )
    metric_keys = (
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "retrieved_relevant_count",
        "relevant_pair_count",
    )
    if any(baseline_metrics[key] != saved_baseline["metrics"][key] for key in metric_keys):
        raise RuntimeError("Warm baseline metrics differ from the saved Stage 4 preflight baseline")

    baseline_rows = [
        _query_pool_stats(row["query"], row["retrieval"], row["retrieval"])
        for row in baseline_results
    ]
    expanded_results = depth_result_by_value[FULL_DEVELOPMENT_DEPTH]
    expanded_by_query = {
        row["query"]["query_id"]: row["retrieval"] for row in expanded_results
    }
    for row in baseline_rows:
        matching_query = next(query for query in queries if query["query_id"] == row["query_id"])
        baseline_result = next(
            result["retrieval"]
            for result in baseline_results
            if result["query"]["query_id"] == row["query_id"]
        )
        row.update(
            _query_pool_stats(
                matching_query,
                baseline_result,
                expanded_by_query[row["query_id"]],
            )
        )

    baseline_miss_rate = 1.0 - baseline_metrics["recall_at_5"]
    reranker_depth_rows: list[dict[str, Any]] = []
    reranker_depth_results: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for depth in (*ORACLE_DEPTHS, FULL_DEVELOPMENT_DEPTH):
        pools: dict[str, set[str]] = {}
        pool_sizes: list[int] = []
        for row in baseline_results:
            query = row["query"]
            candidates = row["retrieval"].candidates[:depth]
            available = {
                candidate.document_id
                for candidate in candidates
                if candidate.document_id is not None
            }
            pools[query["query_id"]] = available
            pool_sizes.append(len(available))
        oracle = calculate_oracle_metrics(queries, pools)
        oracle["max_relative_miss_rate_reduction"] = relative_error_reduction(
            baseline_miss_rate, oracle["oracle_miss_rate_at_5"]
        )
        reranker_depth_rows.append(
            {
                "baseline_ranked_input_depth": depth,
                "mean_candidate_pool_size": statistics.mean(pool_sizes),
                "p95_candidate_pool_size": _percentile(pool_sizes, 0.95),
                **oracle,
                "warm_retrieval_latency_ms": {
                    "median": _latency_summary(baseline_timings)["median_ms"],
                    "p95": _latency_summary(baseline_timings)["p95_ms"],
                },
                "additional_reranking_latency_measured": False,
            }
        )
        reranker_depth_results[depth] = {
            query_id: sorted(pool) for query_id, pool in pools.items()
        }

    channel_depth_rows: list[dict[str, Any]] = []
    for spec in depth_specs:
        depth = spec["per_channel_limit"]
        rows = spec["results"]
        pools: dict[str, set[str]] = {}
        pool_sizes = []
        fts_counts: list[int] = []
        vector_counts: list[int] = []
        overlap_counts: list[int] = []
        for row in rows:
            result = row["retrieval"]
            fts_ids = {
                candidate.document_id
                for candidate in result.candidates
                if candidate.document_id is not None and "fts5" in candidate.channel_ranks
            }
            vector_ids = {
                candidate.document_id
                for candidate in result.candidates
                if candidate.document_id is not None and "vector" in candidate.channel_ranks
            }
            pool = _candidate_ids(result)
            query_id = row["query"]["query_id"]
            pools[query_id] = pool
            pool_sizes.append(len(pool))
            fts_counts.append(len(fts_ids))
            vector_counts.append(len(vector_ids))
            overlap_counts.append(len(fts_ids & vector_ids))
        oracle = calculate_oracle_metrics(queries, pools)
        oracle["max_relative_miss_rate_reduction"] = relative_error_reduction(
            baseline_miss_rate, oracle["oracle_miss_rate_at_5"]
        )
        channel_depth_rows.append(
            {
                "per_channel_limit": depth,
                "mean_unique_fused_pool_size": statistics.mean(pool_sizes),
                "p95_unique_fused_pool_size": _percentile(pool_sizes, 0.95),
                "mean_fts5_candidates": statistics.mean(fts_counts),
                "mean_vector_candidates": statistics.mean(vector_counts),
                "mean_fts5_vector_overlap": statistics.mean(overlap_counts),
                **oracle,
                "warm_retrieval_latency": depth_latency_by_value[depth],
                "quality_of_actual_variant_ranking": "not scored before metric approval",
            }
        )

    target_reduction = 0.30
    baseline_precision = baseline_metrics["precision_at_5"]
    baseline_mrr = baseline_metrics["mrr_at_5"]
    practical_depth = next(
        (
            row["baseline_ranked_input_depth"]
            for row in reranker_depth_rows
            if row["max_relative_miss_rate_reduction"] is not None
            and row["max_relative_miss_rate_reduction"] >= target_reduction
            and row["oracle_precision_at_5"] >= baseline_precision
        ),
        None,
    )
    current_limits = dict(base_config.channel_limits)
    current_pool_stats = {
        "mean_fts5_candidates": statistics.mean(
            row["channel_candidate_counts"]["fts5"] for row in baseline_rows
        ),
        "mean_vector_candidates": statistics.mean(
            row["channel_candidate_counts"]["vector"] for row in baseline_rows
        ),
        "mean_fts5_vector_overlap": statistics.mean(
            row["fts5_vector_overlap"] for row in baseline_rows
        ),
        "mean_unique_fused_candidates": statistics.mean(
            row["unique_post_fusion_count"] for row in baseline_rows
        ),
        "all_query_pool_and_fused_lists_equal": all(
            row["union_equals_returned_fused_candidates"] for row in baseline_rows
        ),
        "relevant_documents_available_before_fusion": sum(
            len(row["relevant_available_pre_fusion"]) for row in baseline_rows
        ),
        "relevant_documents_available_after_fusion": sum(
            len(row["relevant_available_post_fusion"]) for row in baseline_rows
        ),
        "relevant_missing_at_current_limits": sum(
            len(row["relevant_missing_under_current_channel_limits"])
            for row in baseline_rows
        ),
        "relevant_missing_current_but_found_at_full_depth": sum(
            len(row["relevant_missing_at_default_but_found_at_full_depth"])
            for row in baseline_rows
        ),
        "relevant_missing_even_at_full_depth": sum(
            len(row["relevant_missing_even_at_full_depth"]) for row in baseline_rows
        ),
        "relevant_in_baseline_final_top5": sum(
            len(row["final_top5_relevant_document_ids"]) for row in baseline_rows
        ),
        "relevant_pairs": baseline_metrics["relevant_pair_count"],
    }
    baseline_warm_summary = _latency_summary(baseline_timings)
    round_summaries = []
    for round_index in range(5):
        round_timings = baseline_timings[
            round_index * len(queries) : (round_index + 1) * len(queries)
        ]
        round_summaries.append(_latency_summary(round_timings))
    p95_noise_band = max(row["p95_ms"] for row in round_summaries) - min(
        row["p95_ms"] for row in round_summaries
    )

    return {
        "benchmark": "advanced_rag_v2",
        "schema_version": 1,
        "diagnostic_kind": "stage4_preapproval_development_candidate_oracle",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "approval_status": "pending; no optimization experiments run",
        "split": "development",
        "heldout_query_level_data_used": False,
        "baseline_result_path": BASELINE_RESULT.relative_to(REPOSITORY_ROOT).as_posix(),
        "dataset": {
            "corpus_sha256": evaluator._sha256(evaluator.CORPUS_PATH),
            "judgments_sha256": evaluator._sha256(evaluator.QUERIES_PATH),
            "development_document_count": len(documents),
            "development_query_count": len(queries),
        },
        "baseline": {
            "config": config_json,
            "effective_channel_limits": current_limits,
            "metrics": baseline_metrics,
            "miss_rate_at_5": baseline_miss_rate,
            "candidate_pool": current_pool_stats,
            "candidate_pool_by_query": baseline_rows,
        },
        "oracle_depth_definition": {
            "reranker_input_depth": "first D candidates returned by the unchanged baseline engine, in its real output order; relevance labels are used only after the pool is fixed to calculate an upper bound",
            "per_channel_limit": "top D candidates returned independently by FTS5 and vector search, unioned before fusion; Oracle metrics score availability, not the actual variant ranking",
            "full_depth": FULL_DEVELOPMENT_DEPTH,
            "unanswerable_precision": "zero relevant hits remain in fixed Precision@5 denominator",
        },
        "reranker_input_depth_oracle": reranker_depth_rows,
        "per_channel_candidate_depth_oracle": channel_depth_rows,
        "smallest_baseline_ranked_input_depth_meeting_proposed_30_percent_oracle_target": practical_depth,
        "performance": {
            "warm_baseline": baseline_warm_summary,
            "warm_baseline_rounds": round_summaries,
            "observed_p95_run_to_run_band_ms": p95_noise_band,
            "proposed_latency_guardrail": "candidate warm p95 must not exceed the maximum of the five measured baseline warm-pass p95 values; this is a same-machine, benchmark-only non-regression rule, not an application SLO",
            "cold_components_ms": {
                "local_cached_snapshot_lookup": snapshot_lookup_ms,
                "sentence_transformer_provider_initialization": model_initialization_ms,
                "temporary_sqlite_setup_and_corpus_insert": sqlite_setup_ms,
                "corpus_embedding": corpus_embedding_ms,
                "ephemeral_chroma_index_insert": vector_index_ms,
                "total_index_setup_after_snapshot_and_provider": setup_total_ms,
            },
            "stage_timing_notes": "Query embedding, vector search inclusive of embedding, FTS5 retrieval stage, RRF, deduplication, existing reranker, context build, and end-to-end engine time are measured separately. Vector backend time is reported as search-inclusive minus embedding time.",
            "new_reranker_latency_measured": False,
            "memory": {
                "working_set_before_model_init_bytes": memory_before_model,
                "working_set_after_model_init_bytes": memory_after_model,
                "working_set_delta_bytes": (
                    memory_after_model - memory_before_model
                    if memory_before_model is not None and memory_after_model is not None
                    else None
                ),
                "measurement_method": "Windows GetProcessMemoryInfo working set; process-wide and approximate, not model-only",
            },
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "torch_device": "cpu" if not torch.cuda.is_available() else "cuda available; run configured for CPU",
            "torch_threads": torch.get_num_threads(),
            "disk_free_bytes_at_preflight": shutil.disk_usage(REPOSITORY_ROOT).free,
            "model": evaluator.EMBEDDING_MODEL,
            "model_revision": model_revision,
            "model_snapshot_bytes": model_snapshot_bytes,
            "local_model_cache_root": str(cache_root),
            "cached_model_directories": cached_model_directories,
            "cross_encoder_cache_present": bool(cached_cross_encoder_directories),
            "cached_cross_encoder_directories": cached_cross_encoder_directories,
            "model_loaded_from_local_snapshot": True,
            "dependency_versions": {
                "chromadb": importlib.metadata.version("chromadb"),
                "huggingface_hub": huggingface_hub.__version__,
                "numpy": numpy.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
            "production_paths_used": False,
        },
        "query_diagnostics": {
            "development_only": True,
            "per_query_results": baseline_query_results,
            "relevance_labels_used_for_retrieval": False,
        },
        "storage_isolation": {
            "sqlite": "temporary directory per run",
            "chroma": "EphemeralClient per run",
            "corpus_or_judgments_modified": False,
        },
        "output_path": output_path.relative_to(REPOSITORY_ROOT).as_posix(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output_path = args.output.resolve()
    try:
        output_path.relative_to(BENCHMARK_DIR.resolve())
    except ValueError as error:
        raise ValueError("Preflight output must remain inside benchmarks/advanced_rag_v2") from error
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing preflight output: {output_path}")
    report = build_preflight(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report["baseline"]["metrics"], indent=2, sort_keys=True))
    print("Reranker input oracle:")
    print(json.dumps(report["reranker_input_depth_oracle"], indent=2, sort_keys=True))
    print(f"Diagnostics: {output_path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
