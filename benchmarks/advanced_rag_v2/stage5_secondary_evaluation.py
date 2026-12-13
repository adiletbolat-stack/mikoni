"""Frozen Stage 5 evaluation on the fixed secondary split only."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT = BENCHMARK_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import evaluate as evaluator  # noqa: E402
import mikoni_retrieval as retrieval  # noqa: E402
import stage4_experiments as stage4  # noqa: E402
import stage4_cross_encoder_experiments as stage41  # noqa: E402
from cross_encoder_reranker import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    CrossEncoderReranker,
    count_truncated_pairs,
    document_text,
)

SPLIT = "heldout_evaluation"
TOP_K = 5
CONFIGS_DIR = BENCHMARK_DIR / "configs"
RESULTS_DIR = BENCHMARK_DIR / "results"
CONFIG_C = CONFIGS_DIR / "stage5_frozen_cross_encoder_top10.json"
CONFIG_D = CONFIGS_DIR / "stage5_frozen_cross_encoder_top20.json"
HISTORICAL_BASELINES = [
    RESULTS_DIR / "baseline_heldout_run1.json",
    RESULTS_DIR / "baseline_heldout_run2.json",
    RESULTS_DIR / "baseline_heldout_run3.json",
    RESULTS_DIR / "baseline_heldout_stage3_1_verification.json",
]
_DECODER = json.JSONDecoder()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _skip_json_value(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        raise ValueError("Unexpected end of JSON while scanning value")
    if text[index] == '"':
        index += 1
        escaped = False
        while index < len(text):
            char = text[index]
            index += 1
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index
        raise ValueError("Unterminated JSON string")
    if text[index] not in "[{":
        while index < len(text) and text[index] not in ",}]" and not text[index].isspace():
            index += 1
        return index
    stack = ["]" if text[index] == "[" else "}"]
    index += 1
    in_string = escaped = False
    while index < len(text) and stack:
        char = text[index]
        index += 1
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "[":
            stack.append("]")
        elif char == "{":
            stack.append("}")
        elif char in "]}":
            if char != stack[-1]:
                raise ValueError("Malformed JSON nesting while skipping value")
            stack.pop()
    if stack:
        raise ValueError("Unterminated JSON value")
    return index


def _array_objects(text: str, field: str) -> Iterator[str]:
    index = 0
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "{":
        raise ValueError("Benchmark root must be an object")
    index += 1
    while index < len(text):
        while index < len(text) and (text[index].isspace() or text[index] == ","):
            index += 1
        if index >= len(text) or text[index] == "}":
            break
        key, index = _DECODER.raw_decode(text, index)
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != ":":
            raise ValueError("Malformed benchmark root object")
        index += 1
        while index < len(text) and text[index].isspace():
            index += 1
        if key != field:
            index = _skip_json_value(text, index)
            continue
        if text[index] != "[":
            raise ValueError(f"Benchmark {field} must be an array")
        index += 1
        while index < len(text):
            while index < len(text) and (text[index].isspace() or text[index] == ","):
                index += 1
            if index < len(text) and text[index] == "]":
                return
            start = index
            index = _skip_json_value(text, index)
            raw = text[start:index].strip()
            if not raw.startswith("{"):
                raise ValueError(f"Each {field} item must be an object")
            yield raw
        raise ValueError(f"Unterminated {field} array")
    raise ValueError(f"Missing benchmark array {field!r}")


def _root_string(raw: str, property_name: str) -> str | None:
    index = 1
    while index < len(raw):
        while index < len(raw) and (raw[index].isspace() or raw[index] == ","):
            index += 1
        if index >= len(raw) or raw[index] == "}":
            return None
        key, index = _DECODER.raw_decode(raw, index)
        while index < len(raw) and raw[index].isspace():
            index += 1
        if index >= len(raw) or raw[index] != ":":
            raise ValueError("Malformed record object")
        index += 1
        while index < len(raw) and raw[index].isspace():
            index += 1
        start = index
        index = _skip_json_value(raw, index)
        if key == property_name:
            value = json.loads(raw[start:index])
            return value if isinstance(value, str) else None
    return None


def _split_records(path: Path, field: str) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    records = []
    for raw in _array_objects(text, field):
        if _root_string(raw, "split") == SPLIT:
            record = json.loads(raw)
            if record.get("split") != SPLIT:
                raise RuntimeError("Secondary split changed during record decoding")
            records.append(record)
    return records


def load_secondary_only() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    documents = _split_records(evaluator.CORPUS_PATH, "documents")
    queries = _split_records(evaluator.QUERIES_PATH, "queries")
    documents.sort(key=lambda row: row["document_id"])
    queries.sort(key=lambda row: row["query_id"])
    if len(documents) != 57 or len(queries) != 24:
        raise RuntimeError("Fixed secondary split record counts changed")
    ids = {row["document_id"] for row in documents}
    if len(ids) != len(documents):
        raise RuntimeError("Duplicate document IDs in secondary corpus")
    for query in queries:
        if query.get("split") != SPLIT:
            raise RuntimeError("Non-secondary query reached Stage 5")
        referenced = set(query.get("relevant_document_ids", [])) | set(query.get("hard_negative_document_ids", []))
        if not referenced <= ids:
            raise RuntimeError(f"Out-of-split document judgment in {query['query_id']}")
    return documents, queries


def _implementation_identity() -> dict[str, str]:
    paths = [
        Path(__file__),
        BENCHMARK_DIR / "cross_encoder_reranker.py",
        BENCHMARK_DIR / "stage4_cross_encoder_experiments.py",
        BENCHMARK_DIR / "stage4_experiments.py",
        BENCHMARK_DIR / "evaluate.py",
        ROOT / "mikoni_retrieval.py",
    ]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths}


def _freeze_cross_encoder_configs() -> dict[str, dict[str, Any]]:
    base = json.loads((CONFIGS_DIR / "baseline.json").read_text(encoding="utf-8"))
    config_base = {
        "schema_version": 1,
        "stage": "5",
        "split": SPLIT,
        "candidate_generator": "original hybrid baseline",
        "retrieval_config": base,
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION, "device": "cpu"},
        "input": {
            "document_text": "stripped title + two newlines + stripped body; body only if title empty",
            "max_length": stage41.MAX_LENGTH,
            "truncation": "longest_first",
            "batch_size": stage41.BATCH_SIZE,
            "candidate_identity_deduplication": "first candidate_id occurrence before shortlist",
        },
        "ranking": {
            "score": "raw finite scalar model logit; descending",
            "tie_break": ["rrf_score_desc", "candidate_id_asc"],
            "returned_depth": TOP_K,
        },
        "model_loading": {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True},
        "implementation_sha256": _implementation_identity(),
    }
    configs: dict[str, dict[str, Any]] = {}
    for letter, depth, path in (("C", 10, CONFIG_C), ("D", 20, CONFIG_D)):
        config = {
            **config_base,
            "config_id": f"stage5-cross-encoder-top{depth}-v1",
            "candidate_depth": depth,
            "research_role": "secondary comparative analysis" if letter == "C" else "predefined primary research comparison",
        }
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != config:
                raise RuntimeError(f"Refusing to change existing frozen configuration: {path.name}")
        else:
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        configs[letter] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "config": config}
    return configs


def _verify_historical_baselines() -> dict[str, Any]:
    refs = [json.loads(path.read_text(encoding="utf-8")) for path in HISTORICAL_BASELINES]
    first = refs[0]
    signatures = [[(row["query_id"], row["ranked_document_ids"]) for row in ref["query_results"]] for ref in refs]
    if any(sig != signatures[0] for sig in signatures[1:]):
        raise RuntimeError("Historical secondary baseline rankings disagree")
    expected_hashes = {
        "corpus_sha256": sha256(evaluator.CORPUS_PATH).lower(),
        "judgments_sha256": sha256(evaluator.QUERIES_PATH).lower(),
    }
    if first["dataset"]["corpus_sha256"] != expected_hashes["corpus_sha256"] or first["dataset"]["judgments_sha256"] != expected_hashes["judgments_sha256"]:
        raise RuntimeError("Current benchmark hashes differ from historical secondary baseline")
    if first["dataset"]["split"] != SPLIT or first["metrics"]["query_count"] != 24:
        raise RuntimeError("Historical authoritative result is not the fixed secondary split")
    return {
        "artifact_paths": [path.relative_to(ROOT).as_posix() for path in HISTORICAL_BASELINES],
        "sha256": {path.name: sha256(path) for path in HISTORICAL_BASELINES},
        "all_rankings_identical": True,
        "metrics": evaluator.calculate_metrics(first["query_results"], k=TOP_K),
        "query_results": first["query_results"],
    }


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    metrics = evaluator.calculate_metrics(rows, k=TOP_K)
    unanswerable = [row for row in rows if not row["relevant_document_ids"]]
    answerable = [row for row in rows if row["relevant_document_ids"]]
    multi = [row for row in answerable if len(row["relevant_document_ids"]) > 1]
    complete = lambda row: set(row["relevant_document_ids"]) <= set(row["ranked_document_ids"])
    return {
        **metrics,
        "miss_rate_at_5": 1 - metrics["recall_at_5"],
        "complete_answerable_query_rate": sum(complete(row) for row in answerable) / len(answerable),
        "multi_document_completeness": sum(complete(row) for row in multi) / len(multi) if multi else None,
        "answerable_query_failure_rate": sum(not (set(row["relevant_document_ids"]) & set(row["ranked_document_ids"])) for row in answerable) / len(answerable),
        "unanswerable_query_count": len(unanswerable),
        "unanswerable_empty_result_count": sum(not row["ranked_document_ids"] for row in unanswerable),
        "unanswerable_hard_negative_hit_count": sum(bool(set(row["hard_negative_document_ids"]) & set(row["ranked_document_ids"])) for row in unanswerable),
    }


def _query_delta(base: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"improved": 0, "degraded": 0, "unchanged": 0, "top5_ranking_changed": 0}
    for left, right in zip(base, candidate):
        if left["ranked_document_ids"] != right["ranked_document_ids"]:
            counts["top5_ranking_changed"] += 1
        rel = set(left["relevant_document_ids"])
        if rel:
            a = len(rel & set(left["ranked_document_ids"])) / len(rel)
            b = len(rel & set(right["ranked_document_ids"])) / len(rel)
            counts["improved" if b > a else "degraded" if b < a else "unchanged"] += 1
    return counts


def _candidate_coverage(queries: Sequence[Mapping[str, Any]], pools: Sequence[Sequence[Any]]) -> dict[str, Any]:
    answerable = [q for q in queries if q["relevant_document_ids"]]
    hits = 0
    relevant_total = 0
    fully_covered = 0
    for query, pool in zip(queries, pools):
        pool_ids = {candidate.document_id for candidate in pool if candidate.document_id is not None}
        relevant = set(query["relevant_document_ids"])
        hits += len(pool_ids & relevant)
        relevant_total += len(relevant)
        if relevant and relevant <= pool_ids:
            fully_covered += 1
    return {
        "candidate_depth_observed_min": min((len(pool) for pool in pools), default=0),
        "candidate_depth_observed_max": max((len(pool) for pool in pools), default=0),
        "relevant_pairs_covered": hits,
        "relevant_pairs_total": relevant_total,
        "relevant_pair_coverage": hits / relevant_total if relevant_total else None,
        "answerable_queries_with_all_relevant_candidates": fully_covered,
        "answerable_query_count": len(answerable),
        "answerable_query_coverage_rate": fully_covered / len(answerable) if answerable else None,
        "scope": "original baseline candidate set, before reranking; shared by A-D",
    }


def run() -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    frozen_configs = _freeze_cross_encoder_configs()
    historical = _verify_historical_baselines()
    frozen_light = json.loads((CONFIGS_DIR / "stage4_frozen_development_candidate.json").read_text(encoding="utf-8"))
    if sha256(CONFIGS_DIR / "baseline.json").lower() != frozen_light["baseline_config_sha256"].lower():
        raise RuntimeError("Original baseline configuration hash differs from Stage 4 freeze")
    if sha256(BENCHMARK_DIR / "stage4_experiments.py").lower() != frozen_light["implementation"]["sha256"].lower():
        raise RuntimeError("Frozen lightweight implementation hash mismatch")
    if sha256(BENCHMARK_DIR / "corpus.json").lower() != frozen_light["dataset_sha256"]["corpus"] or sha256(BENCHMARK_DIR / "queries.json").lower() != frozen_light["dataset_sha256"]["queries_and_judgments"]:
        raise RuntimeError("Benchmark v2 hashes differ from frozen Stage 4 identity")
    documents, queries = load_secondary_only()
    import torch
    from huggingface_hub import snapshot_download
    from mikoni_retrieval import RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider

    torch.set_num_threads(4)
    cross_snapshot = Path(snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"],
        local_files_only=True,
    ))
    if cross_snapshot.name != MODEL_REVISION:
        raise RuntimeError("Local Cross-Encoder snapshot revision mismatch")
    ws_before = stage41._current_process_working_set()
    started = time.perf_counter()
    reranker = CrossEncoderReranker.from_snapshot(cross_snapshot, max_length=stage41.MAX_LENGTH)
    cold_model_ms = (time.perf_counter() - started) * 1000
    ws_after = stage41._current_process_working_set()

    base_cfg = evaluator.load_retrieval_config(CONFIGS_DIR / "baseline.json")
    grid = stage4._configuration_grid(evaluator.load_retrieval_config(CONFIGS_DIR / "stage4_candidate.json"))
    base_row = next(row for row in grid if row["name"] == stage4.BASELINE_NAME)
    base_row = dict(base_row)
    base_row.update({
        "rrf_weights": dict(base_cfg["rrf_weights"]), "rrf_k": base_cfg["rrf_k"],
        "max_cosine_distance": base_cfg["max_cosine_distance"],
        "allow_uncalibrated_vectors": base_cfg["allow_uncalibrated_vectors"],
        "query_expansion_enabled": base_cfg["query_expansion_enabled"],
        "rerank_coverage_weight": base_cfg["rerank_coverage_weight"],
    })
    engine_config = stage4._retrieval_config(base_row)
    from mikoni_vector_index import SentenceTransformerProvider
    embedding_snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    provider = SentenceTransformerProvider(embedding_snapshot)
    cold_index_start = time.perf_counter()
    impl_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mikoni-rag-stage5-secondary-") as temp_name:
        repository, vector_store, client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        records = repository.get_indexable_chunks()
        embedding_start = time.perf_counter()
        embeddings = provider.embed([record["chunk"].text for record in records])
        embedding_ms = (time.perf_counter() - embedding_start) * 1000
        vector_start = time.perf_counter()
        vector_store.upsert(records, embeddings)
        vector_index_ms = (time.perf_counter() - vector_start) * 1000
        index_setup_ms = (time.perf_counter() - cold_index_start) * 1000
        engine = RetrievalEngine(repository, vector_store=vector_store, embedding_provider=provider, config=engine_config)
        active: dict[str, Any] = {"rerank_ms": 0.0, "model_ms": 0.0, "lightweight_extra_ms": 0.0}
        names = [stage41.BASELINE, "B-lightweight-R10", "C-cross-encoder-R10", "D-cross-encoder-R20"]
        scenario_depths = {"B-lightweight-R10": None, "C-cross-encoder-R10": None, "D-cross-encoder-R20": None}
        warm_pools: list[list[Any]] = []
        warmed: dict[str, list[dict[str, Any]]] = {}
        for name in names:
            rows, _total, _rerank, _model, pools = stage41._run_query_batch(
                engine, queries, scenario=name, active=active, reranker=reranker,
                intent_classifier=retrieval.classify_intent,
                coverage_weight=float(base_cfg["rerank_coverage_weight"]),
            )
            warmed[name] = rows
            if name == stage41.BASELINE:
                warm_pools = pools
        if [(x["query_id"], x["ranked_document_ids"]) for x in warmed[stage41.BASELINE]] != [(x["query_id"], x["ranked_document_ids"]) for x in historical["query_results"]]:
            raise RuntimeError("Secondary baseline does not reproduce historical rankings; stopping before candidate interpretation")
        timings: dict[str, dict[str, list[list[float]]]] = {
            name: {kind: [] for kind in ("baseline", "candidate", "reranker", "model")} for name in names[1:]
        }
        output_rows: dict[str, list[dict[str, Any]]] = {name: warmed[name] for name in names}
        for round_index in range(5):
            for candidate_name in names[1:]:
                order = (stage41.BASELINE, candidate_name) if round_index % 2 == 0 else (candidate_name, stage41.BASELINE)
                round_results: dict[str, tuple[list[dict[str, Any]], list[float], list[float], list[float]]] = {}
                for name in order:
                    result, total, rerank_ms, model_ms, _ = stage41._run_query_batch(
                        engine, queries, scenario=name, active=active, reranker=reranker,
                        intent_classifier=retrieval.classify_intent,
                        coverage_weight=float(base_cfg["rerank_coverage_weight"]),
                    )
                    round_results[name] = (result, total, rerank_ms, model_ms)
                if [(x["query_id"], x["ranked_document_ids"]) for x in round_results[stage41.BASELINE][0]] != [(x["query_id"], x["ranked_document_ids"]) for x in historical["query_results"]]:
                    raise RuntimeError("Paired secondary baseline rankings differ from historical reference")
                candidate_rows = round_results[candidate_name][0]
                if [(x["query_id"], x["ranked_document_ids"]) for x in candidate_rows] != [(x["query_id"], x["ranked_document_ids"]) for x in output_rows[candidate_name]]:
                    raise RuntimeError(f"Non-deterministic frozen rankings for {candidate_name}")
                timings[candidate_name]["baseline"].append(round_results[stage41.BASELINE][1])
                timings[candidate_name]["candidate"].append(round_results[candidate_name][1])
                timings[candidate_name]["reranker"].append(round_results[candidate_name][2])
                timings[candidate_name]["model"].append(round_results[candidate_name][3])
        truncation = count_truncated_pairs(
            reranker.tokenizer,
            [(q["query"], document_text(c)) for q, pool in zip(queries, warm_pools) for c in pool[:20]],
            max_length=stage41.MAX_LENGTH,
        )
        collections = {getattr(c, "name", c) for c in client.list_collections()}
        if collections != {vector_store.config.collection_name}:
            raise RuntimeError("Unexpected Chroma collection in isolated Stage 5 client")
    resource = {
        "cross_encoder_cold_initialization_ms": cold_model_ms,
        "process_working_set_before_model_bytes": ws_before,
        "process_working_set_after_model_bytes": ws_after,
        "process_working_set_peak_bytes": stage41._current_process_working_set(),
        "process_working_set_note": "Process-wide Windows working set includes Python, embedding provider and libraries.",
        "secondary_corpus_document_indexing_embedding_vector_index_ms": index_setup_ms,
        "embedding_ms": embedding_ms,
        "vector_index_ms": vector_index_ms,
        "cpu_threads": int(torch.get_num_threads()),
        "model_parameters": sum(p.numel() for p in reranker.model.parameters()),
        "model_local_snapshot": str(cross_snapshot),
        "model_files": {
            name: {"bytes": (cross_snapshot / name).stat().st_size, "sha256": sha256(cross_snapshot / name)}
            for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model")
        },
        "truncation": truncation,
    }
    base_rows = historical["query_results"]
    baseline_metrics = _metrics(base_rows)
    reports = []
    for name in names:
        rows = base_rows if name == stage41.BASELINE else output_rows[name]
        metrics = _metrics(rows)
        miss_reduction = baseline_metrics["miss_rate_at_5"] - metrics["miss_rate_at_5"]
        relative = miss_reduction / baseline_metrics["miss_rate_at_5"] if baseline_metrics["miss_rate_at_5"] else None
        metrics["relative_miss_rate_reduction"] = relative
        metrics["target_30_percent_met"] = relative is not None and relative >= 0.30
        item: dict[str, Any] = {
            "config_id": {stage41.BASELINE:"A-original-baseline", "B-lightweight-R10":"stage4-r10-no-identifier-v1", "C-cross-encoder-R10":"stage5-cross-encoder-top10-v1", "D-cross-encoder-R20":"stage5-cross-encoder-top20-v1"}[name],
            "scenario": name,
            "metrics": metrics,
            "delta_vs_baseline": {
                "precision_at_5": metrics["precision_at_5"] - baseline_metrics["precision_at_5"],
                "recall_at_5": metrics["recall_at_5"] - baseline_metrics["recall_at_5"],
                "mrr_at_5": metrics["mrr_at_5"] - baseline_metrics["mrr_at_5"],
                "miss_rate_reduction": miss_reduction,
            },
            "query_changes_vs_baseline": _query_delta(base_rows, rows),
            "query_level_results": rows,
        }
        if name == stage41.BASELINE:
            item["bootstrap_vs_baseline"] = None
            item["latency"] = None
            item["latency_components"] = None
        else:
            item["bootstrap_vs_baseline"] = stage41._bootstrap_metric_effects(base_rows, rows)
            pair = timings[name]
            base_flat = [v for run in pair["baseline"] for v in run]
            cand_flat = [v for run in pair["candidate"] for v in run]
            lat = stage4._latency_summary(cand_flat)
            base_lat = stage4._latency_summary(base_flat)
            lat.update({
                "median_delta_ms": lat["median_ms"] - base_lat["median_ms"],
                "p95_delta_ms": lat["p95_ms"] - base_lat["p95_ms"],
                "median_relative_increase": lat["median_ms"] / base_lat["median_ms"] - 1,
                "p95_relative_increase": lat["p95_ms"] / base_lat["p95_ms"] - 1,
                "paired_bootstrap_95_ci": stage4._latency_bootstrap(pair["baseline"], pair["candidate"], seed=stage4.BOOTSTRAP_SEED),
            })
            median_state = stage4._classify_latency_gate(lat["median_relative_increase"], lat["paired_bootstrap_95_ci"]["median_relative_increase"], 0.10)
            p95_state = stage4._classify_latency_gate(lat["p95_relative_increase"], lat["paired_bootstrap_95_ci"]["p95_relative_increase"], 0.20)
            item["latency"] = {**lat, "median_guardrail": median_state, "p95_guardrail": p95_state}
            item["latency_components"] = {
                "additional_reranking": stage4._latency_summary([v for run in pair["reranker"] for v in run]),
                "cross_encoder_inference": stage4._latency_summary([v for run in pair["model"] for v in run]),
                "paired_rounds": 5,
                "warm_query_observations_per_scenario": 5 * len(queries),
            }
        reports.append(item)
    coverage = _candidate_coverage(queries, warm_pools)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifact = {
        "benchmark": "advanced_rag_v2",
        "stage": "5",
        "split": SPLIT,
        "created_utc": now,
        "protocol": {
            "predefined_primary_comparison": "D-cross-encoder-R20 vs original baseline",
            "quality_primary_metric": "answerable macro MissRate@5 = 1 - Recall@5",
            "target_relative_miss_rate_reduction": 0.30,
            "quality_guardrails": {"precision_at_5_min": baseline_metrics["precision_at_5"], "mrr_at_5_min": baseline_metrics["mrr_at_5"]},
            "latency_guardrails": {"median_relative_increase_max": 0.10, "p95_relative_increase_max": 0.20},
            "bootstrap_resamples": stage4.BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": stage4.BOOTSTRAP_SEED,
            "alternating_order": True,
            "round_count": 5,
            "secondary_split_records_only_decoded": True,
            "production_data_used": False,
        },
        "dataset": {
            "corpus_sha256": sha256(evaluator.CORPUS_PATH).lower(),
            "queries_and_judgments_sha256": sha256(evaluator.QUERIES_PATH).lower(),
            "secondary_document_count": len(documents),
            "secondary_query_count": len(queries),
            "secondary_relevant_pair_count": sum(len(q["relevant_document_ids"]) for q in queries),
        },
        "historical_baseline_verification": {k:v for k,v in historical.items() if k != "query_results"},
        "configurations": {**frozen_configs, "A":{"path":"benchmarks/advanced_rag_v2/configs/baseline.json","sha256":sha256(CONFIGS_DIR / "baseline.json")}, "B":{"path":"benchmarks/advanced_rag_v2/configs/stage4_frozen_development_candidate.json","sha256":sha256(CONFIGS_DIR / "stage4_frozen_development_candidate.json")}},
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION, "device":"cpu", "batch_size":stage41.BATCH_SIZE,"max_length":stage41.MAX_LENGTH,"local_files_only":True},
        "candidate_coverage": coverage,
        "resource_consumption": resource,
        "results": reports,
    }
    out = RESULTS_DIR / f"stage5_secondary_{now}_summary.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"summary_path":out.relative_to(ROOT).as_posix(),"summary_sha256":sha256(out),"artifact":artifact}


if __name__ == "__main__":
    result = run()
    print(json.dumps({"summary_path":result["summary_path"],"summary_sha256":result["summary_sha256"],"results":[{"scenario":x["scenario"],"metrics":x["metrics"],"latency":x["latency"]} for x in result["artifact"]["results"]]},indent=2))
