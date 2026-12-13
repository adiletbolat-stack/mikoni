"""Development-only Stage 4.1 multilingual Cross-Encoder reranking study."""

from __future__ import annotations

import hashlib
import argparse
import json
import os
import platform
import random
import statistics
import sys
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
from cross_encoder_reranker import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    CrossEncoderReranker,
    count_truncated_pairs,
    document_text,
)

TOP_K = 5
MAX_LENGTH = 512
BATCH_SIZE = 8
DEPTHS = {"B-lightweight-R10": 10, "C-cross-encoder-R10": 10, "D-cross-encoder-R20": 20, "E-depth-only-10": 10, "E-depth-only-20": 20}
BASELINE = "A-original-baseline"
FROZEN_PATH = BENCHMARK_DIR / "configs" / "stage4_frozen_development_candidate.json"
BASELINE_PATH = BENCHMARK_DIR / "configs" / "baseline.json"
FROZEN_RESULT_PATH = BENCHMARK_DIR / "results" / "stage4_20261213T114015485292Z_r10_no_identifier.json"
PHASE_A_BASELINE_PATH = BENCHMARK_DIR / "results" / "stage4_20261213T120606242410Z_c0_control.json"
PHASE_A_LIGHT_PATH = BENCHMARK_DIR / "results" / "stage4_20261213T120606242410Z_r10_no_identifier.json"

_BASE_RERANKER = retrieval.rerank_candidates
_JSON_DECODER = json.JSONDecoder()


def _skip_json_value(text: str, index: int) -> int:
    """Advance over one JSON value without decoding or materializing it."""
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
    in_string = False
    escaped = False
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
            if not stack or char != stack[-1]:
                raise ValueError("Malformed JSON nesting while skipping value")
            stack.pop()
    if stack:
        raise ValueError("Unterminated JSON object or array")
    return index


def _array_object_texts(text: str, wanted_key: str) -> Iterator[str]:
    """Extract root-array objects, skipping all unrelated JSON values."""
    index = 0
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "{":
        raise ValueError("Benchmark JSON root must be an object")
    index += 1
    while index < len(text):
        while index < len(text) and (text[index].isspace() or text[index] == ","):
            index += 1
        if index >= len(text) or text[index] == "}":
            break
        key, key_end = _JSON_DECODER.raw_decode(text, index)
        if not isinstance(key, str):
            raise ValueError("Benchmark root object key must be a string")
        index = key_end
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != ":":
            raise ValueError("Malformed benchmark root object")
        index += 1
        while index < len(text) and text[index].isspace():
            index += 1
        if key != wanted_key:
            index = _skip_json_value(text, index)
            continue
        if index >= len(text) or text[index] != "[":
            raise ValueError(f"Benchmark {wanted_key} field must be an array")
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
                raise ValueError(f"Each item in {wanted_key} must be an object")
            yield raw
        raise ValueError(f"Unterminated benchmark {wanted_key} array")
    raise ValueError(f"Benchmark JSON is missing root array {wanted_key!r}")


def _root_string_property(raw_object: str, wanted_key: str) -> str | None:
    index = 1
    while index < len(raw_object):
        while index < len(raw_object) and (raw_object[index].isspace() or raw_object[index] == ","):
            index += 1
        if index >= len(raw_object) or raw_object[index] == "}":
            return None
        key, key_end = _JSON_DECODER.raw_decode(raw_object, index)
        index = key_end
        while index < len(raw_object) and raw_object[index].isspace():
            index += 1
        if index >= len(raw_object) or raw_object[index] != ":":
            raise ValueError("Malformed JSON object while reading split")
        index += 1
        while index < len(raw_object) and raw_object[index].isspace():
            index += 1
        value_start = index
        index = _skip_json_value(raw_object, index)
        if key == wanted_key:
            value = json.loads(raw_object[value_start:index])
            return value if isinstance(value, str) else None
    return None


def _development_objects(text: str, array_key: str) -> Iterator[dict[str, Any]]:
    for raw in _array_object_texts(text, array_key):
        if _root_string_property(raw, "split") == "development":
            record = json.loads(raw)
            if record.get("split") != "development":
                raise ValueError("Development split changed while decoding a record")
            yield record


def load_development_benchmark() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize development records only; held-out record bodies are skipped."""
    corpus_text = evaluator.CORPUS_PATH.read_text(encoding="utf-8")
    query_text = evaluator.QUERIES_PATH.read_text(encoding="utf-8")

    def decode_dev(path_text: str, key: str) -> list[dict[str, Any]]:
        return list(_development_objects(path_text, key))

    documents = decode_dev(corpus_text, "documents")
    queries = decode_dev(query_text, "queries")
    if len(documents) != 55 or len(queries) != 24:
        raise RuntimeError("Development-only benchmark has unexpected record counts")
    document_ids = {doc.get("document_id") for doc in documents}
    if len(document_ids) != len(documents):
        raise RuntimeError("Development corpus contains duplicate document IDs")
    for query in queries:
        if query.get("split") != "development":
            raise RuntimeError("Non-development query reached scoring input")
        if not set(query.get("relevant_document_ids", [])) <= document_ids:
            raise RuntimeError("Development query references an out-of-split relevant document")
        if not set(query.get("hard_negative_document_ids", [])) <= document_ids:
            raise RuntimeError("Development query references an out-of-split hard negative")
    return documents, queries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def verify_development_only(queries: Sequence[Mapping[str, Any]]) -> None:
    if not queries or any(query.get("split") != "development" for query in queries):
        raise RuntimeError("Stage 4.1 accepts development queries only")


def exclusive_result_path(timestamp: str, suffix: str) -> Path:
    path = (BENCHMARK_DIR / "results" / f"stage4_1_{timestamp}_{suffix}.json").resolve()
    if path.parent != (BENCHMARK_DIR / "results").resolve():
        raise ValueError("Experiment output must remain under the benchmark results directory")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite result artifact: {path}")
    return path


def _query_rows_match(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]) -> bool:
    return (
        [row["query_id"] for row in first] == [row["query_id"] for row in second]
        and [row["ranked_document_ids"] for row in first]
        == [row["ranked_document_ids"] for row in second]
    )


def _bootstrap_metric_effects(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    resamples: int = stage4.BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    if len(baseline) != len(candidate) or [r["query_id"] for r in baseline] != [r["query_id"] for r in candidate]:
        raise ValueError("Paired query bootstrap requires identical query identity and order")
    rng = random.Random(stage4.BOOTSTRAP_SEED)
    effects = {name: [] for name in ("precision_at_5", "recall_at_5", "mrr_at_5", "miss_rate_at_5_reduction", "relative_miss_rate_reduction")}
    undefined_relative = 0
    for _ in range(resamples):
        selected = [rng.randrange(len(baseline)) for _ in baseline]
        base_sample = [baseline[index] for index in selected]
        candidate_sample = [candidate[index] for index in selected]
        base_metrics = evaluator.calculate_metrics(base_sample, k=TOP_K)
        candidate_metrics = evaluator.calculate_metrics(candidate_sample, k=TOP_K)
        for metric in ("precision_at_5", "recall_at_5", "mrr_at_5"):
            effects[metric].append(candidate_metrics[metric] - base_metrics[metric])
        base_miss = 1.0 - base_metrics["recall_at_5"]
        candidate_miss = 1.0 - candidate_metrics["recall_at_5"]
        effects["miss_rate_at_5_reduction"].append(base_miss - candidate_miss)
        if base_miss > 0:
            effects["relative_miss_rate_reduction"].append((base_miss - candidate_miss) / base_miss)
        else:
            undefined_relative += 1
    return {
        "resamples": resamples,
        "seed": stage4.BOOTSTRAP_SEED,
        "undefined_relative_reduction_resamples": undefined_relative,
        "effects": {name: stage4._interval(values) for name, values in effects.items()},
    }


def _ranking_counts(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    if [row["query_id"] for row in baseline] != [row["query_id"] for row in candidate]:
        raise ValueError("Ranking comparison requires identical query order")
    recall = {"improved": 0, "degraded": 0, "unchanged": 0}
    changed = 0
    for first, second in zip(baseline, candidate):
        if first["ranked_document_ids"][:TOP_K] != second["ranked_document_ids"][:TOP_K]:
            changed += 1
        relevant = set(first["relevant_document_ids"])
        if relevant:
            left = len(relevant & set(first["ranked_document_ids"][:TOP_K])) / len(relevant)
            right = len(relevant & set(second["ranked_document_ids"][:TOP_K])) / len(relevant)
            recall["improved" if right > left else "degraded" if right < left else "unchanged"] += 1
    return {"top5_ranking_changed": changed, **recall}


def _query_analysis(
    baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    improved: list[str] = []
    degraded: list[str] = []
    changed: list[dict[str, Any]] = []
    promoted_relevant: list[dict[str, Any]] = []
    suppressed_hard_negatives: list[str] = []
    technical_changes: list[dict[str, Any]] = []
    by_id = {row["query_id"]: row for row in candidate}
    for first in baseline:
        second = by_id[first["query_id"]]
        before = first["ranked_document_ids"][:TOP_K]
        after = second["ranked_document_ids"][:TOP_K]
        relevant = set(first["relevant_document_ids"])
        before_hits, after_hits = relevant & set(before), relevant & set(after)
        if len(after_hits) > len(before_hits):
            improved.append(first["query_id"])
        elif len(after_hits) < len(before_hits):
            degraded.append(first["query_id"])
        if before != after:
            changed.append({"query_id": first["query_id"], "before_top5": before, "after_top5": after})
        promoted = sorted(after_hits - before_hits)
        if promoted:
            promoted_relevant.append({"query_id": first["query_id"], "promoted_relevant_ids": promoted})
        hard_negatives = set(first["hard_negative_document_ids"])
        if hard_negatives & set(before) and not hard_negatives & set(after):
            suppressed_hard_negatives.append(first["query_id"])
        if first.get("category") in {"exact_match", "technical_terminology"}:
            if before_hits != after_hits:
                technical_changes.append({"query_id": first["query_id"], "category": first["category"], "before_relevant_top5": sorted(before_hits), "after_relevant_top5": sorted(after_hits)})
    return {
        "recall_improved_query_ids": improved,
        "recall_degraded_query_ids": degraded,
        "top5_changed_queries": changed,
        "newly_promoted_relevant_candidates": promoted_relevant,
        "hard_negative_suppressed_query_ids": suppressed_hard_negatives,
        "exact_or_technical_query_changes": technical_changes,
    }


def _current_process_working_set() -> int | None:
    try:
        from stage4_preflight import _working_set_bytes

        return _working_set_bytes()
    except (ImportError, OSError):
        return None


def _load_phase_a_references() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    frozen_result = json.loads(FROZEN_RESULT_PATH.read_text(encoding="utf-8"))
    phase_a_baseline = json.loads(PHASE_A_BASELINE_PATH.read_text(encoding="utf-8"))
    phase_a_light = json.loads(PHASE_A_LIGHT_PATH.read_text(encoding="utf-8"))
    if sha256(FROZEN_RESULT_PATH) != frozen["selected_result"]["sha256"]:
        raise RuntimeError("Historical frozen lightweight result hash mismatch")
    if sha256(ROOT / frozen["implementation"]["path"]) != frozen["implementation"]["sha256"]:
        raise RuntimeError("Frozen lightweight implementation hash mismatch")
    if sha256(BASELINE_PATH) != frozen["baseline_config_sha256"]:
        raise RuntimeError("Original baseline configuration hash mismatch")
    if sha256(BENCHMARK_DIR / "configs" / "stage4_candidate.json") != frozen["stage2_candidate_config_sha256"]:
        raise RuntimeError("Stage 4 candidate configuration hash mismatch")
    if frozen_result["dataset"] != {
        "corpus_sha256": frozen["dataset_sha256"]["corpus"],
        "judgments_sha256": frozen["dataset_sha256"]["queries_and_judgments"],
    }:
        raise RuntimeError("Frozen result dataset hash mismatch")
    if not phase_a_baseline.get("experiment_id", "").startswith("C0"):
        raise RuntimeError("Current Phase A baseline artifact is not the expected control")
    if phase_a_light.get("experiment_id") != "R10-no-identifier":
        raise RuntimeError("Current Phase A lightweight artifact does not match the frozen candidate")
    if phase_a_baseline["dataset"] != frozen_result["dataset"] or phase_a_light["dataset"] != frozen_result["dataset"]:
        raise RuntimeError("Phase A dataset hashes differ from the frozen reference")
    if not _query_rows_match(phase_a_baseline["query_results"], json.loads((BENCHMARK_DIR / "results" / "baseline_development_stage4_preflight.json").read_text(encoding="utf-8"))["query_results"]):
        raise RuntimeError("Phase A repeated baseline rankings differ from the original baseline")
    if not _query_rows_match(phase_a_light["query_results"], frozen_result["query_results"]):
        raise RuntimeError("Phase A repeated lightweight rankings differ from the frozen result")
    return frozen, frozen_result, phase_a_baseline


def _run_query_batch(
    engine: Any,
    queries: Sequence[Mapping[str, Any]],
    *,
    scenario: str,
    active: dict[str, Any],
    reranker: CrossEncoderReranker,
    intent_classifier: Any,
    coverage_weight: float,
    depth_only: int | None = None,
) -> tuple[list[dict[str, Any]], list[float], list[float], list[float], list[list[Any]]]:
    rows: list[dict[str, Any]] = []
    total_ms: list[float] = []
    rerank_ms: list[float] = []
    model_ms: list[float] = []
    pools: list[list[Any]] = []
    original = _BASE_RERANKER

    def timed_rerank(candidates: Sequence[Any], *, query: str, intent: Any, coverage_weight: float) -> list[Any]:
        started = time.perf_counter()
        if scenario == "B-lightweight-R10":
            ranked, extra_ms = stage4.deterministic_rerank(
                candidates,
                query=query,
                intent=intent,
                coverage_weight=coverage_weight,
                depth=10,
                use_title_heading=True,
                use_identifier=False,
            )
            active["lightweight_extra_ms"] += extra_ms
        elif scenario in {"C-cross-encoder-R10", "D-cross-encoder-R20"}:
            depth = DEPTHS[scenario]
            ranked, score_ms = reranker.rerank(query, candidates, depth=depth, batch_size=BATCH_SIZE)
            active["model_ms"] += score_ms
        elif depth_only is not None:
            ranked = original(
                candidates,
                query=query,
                intent=intent,
                coverage_weight=coverage_weight,
            )[:depth_only]
        else:
            ranked = original(candidates, query=query, intent=intent, coverage_weight=coverage_weight)
        active["rerank_ms"] += (time.perf_counter() - started) * 1000
        return ranked

    retrieval.rerank_candidates = timed_rerank
    try:
        for query_row in queries:
            active["rerank_ms"] = 0.0
            active["model_ms"] = 0.0
            active["lightweight_extra_ms"] = 0.0
            started = time.perf_counter()
            result = engine.retrieve(query_row["query"], token_budget=100_000)
            total_ms.append((time.perf_counter() - started) * 1000)
            rerank_ms.append(float(active["rerank_ms"]))
            model_ms.append(float(active["model_ms"]))
            candidates = list(result.candidates)
            pools.append(candidates)
            ids = [candidate.document_id for candidate in candidates if candidate.document_id is not None]
            if len(ids) != len(set(ids)):
                raise RuntimeError(f"Duplicate document in ranked results for {query_row['query_id']}")
            rows.append(
                {
                    "query_id": query_row["query_id"],
                    "split": query_row["split"],
                    "category": query_row["category"],
                    "relevant_document_ids": list(query_row["relevant_document_ids"]),
                    "hard_negative_document_ids": list(query_row["hard_negative_document_ids"]),
                    "ranked_document_ids": ids[:TOP_K],
                    "top5_document_ids": ids[:TOP_K],
                    "channel_counts": dict(result.diagnostics.channel_counts),
                    "stage_timings_ms": dict(result.diagnostics.stage_ms),
                }
            )
    finally:
        retrieval.rerank_candidates = original
    return rows, total_ms, rerank_ms, model_ms, pools


def run_development_experiments() -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    frozen, frozen_result, phase_a_baseline = _load_phase_a_references()
    documents, queries = load_development_benchmark()
    documents = sorted(documents, key=lambda doc: doc["document_id"])
    queries = sorted(queries, key=lambda query: query["query_id"])
    verify_development_only(queries)
    expected_data = frozen["dataset_sha256"]
    if sha256(evaluator.CORPUS_PATH).lower() != expected_data["corpus"] or sha256(evaluator.QUERIES_PATH).lower() != expected_data["queries_and_judgments"]:
        raise RuntimeError("Benchmark v2 dataset hash changed since Stage 4 freeze")

    from huggingface_hub import snapshot_download
    from mikoni_retrieval import RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider
    import torch

    torch.set_num_threads(4)
    snapshot = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"],
            local_files_only=True,
        )
    )
    if snapshot.name != MODEL_REVISION:
        raise RuntimeError("Local Cross-Encoder snapshot is not the approved pinned revision")

    before_model_ws = _current_process_working_set()
    cold_model_started = time.perf_counter()
    reranker = CrossEncoderReranker.from_snapshot(snapshot, max_length=MAX_LENGTH)
    cold_model_ms = (time.perf_counter() - cold_model_started) * 1000
    after_model_ws = _current_process_working_set()

    baseline_cfg = evaluator.load_retrieval_config(BASELINE_PATH)
    stage2_grid = stage4._configuration_grid(evaluator.load_retrieval_config(BENCHMARK_DIR / "configs" / "stage4_candidate.json"))
    c0_row = next(row for row in stage2_grid if row["name"] == stage4.BASELINE_NAME)
    frozen_rerank_row = frozen["experimental_reranker"]
    frozen_settings = {
        "depth": frozen_rerank_row["input_depth"],
        "use_title_heading": True,
        "use_identifier": False,
    }
    config_row = dict(c0_row)
    config_row["rrf_weights"] = dict(baseline_cfg["rrf_weights"])
    config_row["rrf_k"] = baseline_cfg["rrf_k"]
    config_row["max_cosine_distance"] = baseline_cfg["max_cosine_distance"]
    config_row["allow_uncalibrated_vectors"] = baseline_cfg["allow_uncalibrated_vectors"]
    config_row["query_expansion_enabled"] = baseline_cfg["query_expansion_enabled"]
    config_row["rerank_coverage_weight"] = baseline_cfg["rerank_coverage_weight"]
    engine_config = stage4._retrieval_config(config_row)

    import tempfile

    cold_index_started = time.perf_counter()
    embedding_snapshot_started = time.perf_counter()
    embedding_snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    embedding_snapshot_ms = (time.perf_counter() - embedding_snapshot_started) * 1000
    provider_started = time.perf_counter()
    provider = SentenceTransformerProvider(embedding_snapshot)
    embedding_provider_init_ms = (time.perf_counter() - provider_started) * 1000

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiments: list[dict[str, Any]] = []
    scenario_names = ["B-lightweight-R10", "C-cross-encoder-R10", "D-cross-encoder-R20", "E-depth-only-10", "E-depth-only-20"]
    timings: dict[str, dict[str, list[list[float]]]] = {
        name: {"candidate": [], "baseline": [], "reranker": [], "model": []} for name in scenario_names
    }
    qresults: dict[str, list[dict[str, Any]]] = {}
    peak_ws = after_model_ws

    with tempfile.TemporaryDirectory(prefix="mikoni-rag-stage4-1-") as temp_name:
        repository, vector_store, _client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        records = repository.get_indexable_chunks()
        embed_started = time.perf_counter()
        corpus_embeddings = provider.embed([record["chunk"].text for record in records])
        corpus_embedding_ms = (time.perf_counter() - embed_started) * 1000
        index_started = time.perf_counter()
        vector_store.upsert(records, corpus_embeddings)
        vector_index_ms = (time.perf_counter() - index_started) * 1000
        index_setup_ms = (time.perf_counter() - cold_index_started) * 1000
        engine = RetrievalEngine(repository, vector_store=vector_store, embedding_provider=provider, config=engine_config)
        active: dict[str, Any] = {"rerank_ms": 0.0, "model_ms": 0.0, "lightweight_extra_ms": 0.0}

        # Fixed warm-up in a declared order. Warm-up results are excluded from metrics.
        warmup_names = [BASELINE, *scenario_names]
        warmup_base: list[dict[str, Any]] | None = None
        candidate_pools: list[list[Any]] = []
        for name in warmup_names:
            depth_only = 10 if name == "E-depth-only-10" else 20 if name == "E-depth-only-20" else None
            rows, _lat, _rerank, _model, pools = _run_query_batch(
                engine, queries, scenario=name, active=active, reranker=reranker,
                intent_classifier=retrieval.classify_intent,
                coverage_weight=float(baseline_cfg["rerank_coverage_weight"]), depth_only=depth_only,
            )
            if name == BASELINE:
                warmup_base = rows
                candidate_pools = pools
        if warmup_base is None or not _query_rows_match(warmup_base, phase_a_baseline["query_results"]):
            expected_by_id = {row["query_id"]: row for row in phase_a_baseline["query_results"]}
            mismatch = [
                {
                    "query_id": row["query_id"],
                    "expected": expected_by_id[row["query_id"]]["ranked_document_ids"][:8],
                    "actual": row["ranked_document_ids"][:8],
                }
                for row in (warmup_base or [])
                if row["ranked_document_ids"] != expected_by_id[row["query_id"]]["ranked_document_ids"]
            ]
            raise RuntimeError(f"Stage 4.1 warm baseline failed to reproduce Phase A rankings: {mismatch[:4]}")

        pair_texts: list[tuple[str, str]] = []
        for query, pool in zip(queries, candidate_pools):
            for candidate in pool[:20]:
                pair_texts.append((query["query"], document_text(candidate)))
        truncation = count_truncated_pairs(reranker.tokenizer, pair_texts, max_length=MAX_LENGTH)
        candidate_scenarios = {
            "B-lightweight-R10": None,
            "C-cross-encoder-R10": None,
            "D-cross-encoder-R20": None,
            "E-depth-only-10": 10,
            "E-depth-only-20": 20,
        }
        # Five paired rounds; order alternates within each candidate comparison.
        baseline_rounds: dict[str, list[list[dict[str, Any]]]] = {name: [] for name in scenario_names}
        for round_index in range(5):
            for name, depth_only in candidate_scenarios.items():
                order = (BASELINE, name) if round_index % 2 == 0 else (name, BASELINE)
                round_rows: dict[str, list[dict[str, Any]]] = {}
                round_times: dict[str, tuple[list[float], list[float], list[float]]] = {}
                for current in order:
                    current_depth = candidate_scenarios.get(current) if current != BASELINE else None
                    rows, total, rerank_time, model_time, _pools = _run_query_batch(
                        engine, queries, scenario=current, active=active, reranker=reranker,
                        intent_classifier=retrieval.classify_intent,
                        coverage_weight=float(baseline_cfg["rerank_coverage_weight"]), depth_only=current_depth,
                    )
                    round_rows[current] = rows
                    round_times[current] = (total, rerank_time, model_time)
                baseline_rounds[name].append(round_rows[BASELINE])
                timings[name]["baseline"].append(round_times[BASELINE][0])
                timings[name]["candidate"].append(round_times[name][0])
                timings[name]["reranker"].append(round_times[name][1])
                timings[name]["model"].append(round_times[name][2])
                if name not in qresults:
                    qresults[name] = round_rows[name]
                elif not _query_rows_match(qresults[name], round_rows[name]):
                    raise RuntimeError(f"Non-deterministic development rankings detected for {name}")
                if not _query_rows_match(round_rows[BASELINE], phase_a_baseline["query_results"]):
                    raise RuntimeError("Paired control no longer matches the reproduced baseline")
                peak_ws = max(filter(None, (peak_ws, _current_process_working_set())), default=None)

    base_rows = phase_a_baseline["query_results"]
    lightweight_rows = frozen_result["query_results"]
    if not _query_rows_match(qresults["B-lightweight-R10"], lightweight_rows):
        raise RuntimeError("Repeated lightweight rankings differ from the frozen candidate")
    reports: list[dict[str, Any]] = []
    scenario_rows: dict[str, list[dict[str, Any]]] = {BASELINE: base_rows, "B-lightweight-R10": qresults["B-lightweight-R10"]}
    for name in scenario_names[1:]:
        scenario_rows[name] = qresults[name]

    memory = {
        "process_working_set_before_cross_encoder_load_bytes": before_model_ws,
        "process_working_set_after_cross_encoder_load_bytes": after_model_ws,
        "process_working_set_peak_during_grid_bytes": peak_ws,
        "cross_encoder_load_delta_bytes": None if before_model_ws is None or after_model_ws is None else after_model_ws - before_model_ws,
        "measurement_note": "Windows process working set; includes Python, embedding provider, and all loaded libraries, not model-only allocation.",
    }
    model_info = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "local_snapshot": str(snapshot),
        "model_type": reranker.model.config.model_type,
        "architecture": list(reranker.model.config.architectures or []),
        "num_hidden_layers": int(reranker.model.config.num_hidden_layers),
        "hidden_size": int(reranker.model.config.hidden_size),
        "num_parameters": sum(parameter.numel() for parameter in reranker.model.parameters()),
        "device": "cpu",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "trust_remote_code": False,
        "use_safetensors": True,
        "cold_initialization_ms": cold_model_ms,
        "files": {
            name: {"bytes": (snapshot / name).stat().st_size, "sha256": sha256(snapshot / name)}
            for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model")
        },
    }

    base_metrics = stage4._metric_summary(base_rows)
    light_metrics = stage4._metric_summary(lightweight_rows)
    for name in scenario_names:
        rows = qresults[name]
        metrics = stage4._metric_summary(rows)
        relative = (base_metrics["miss_rate_at_5"] - metrics["miss_rate_at_5"]) / base_metrics["miss_rate_at_5"] if base_metrics["miss_rate_at_5"] else None
        metrics["relative_miss_rate_reduction_vs_original"] = relative
        metrics["target_30_percent_met"] = relative is not None and relative >= stage4.TARGET_RELATIVE_MISS_REDUCTION
        ci_base = _bootstrap_metric_effects(base_rows, rows)
        ci_light = _bootstrap_metric_effects(lightweight_rows, rows)
        paired_counts_base = _ranking_counts(base_rows, rows)
        paired_counts_light = _ranking_counts(lightweight_rows, rows)
        baseline_flat = [value for run in timings[name]["baseline"] for value in run]
        candidate_flat = [value for run in timings[name]["candidate"] for value in run]
        reranker_flat = [value for run in timings[name]["reranker"] for value in run]
        model_flat = [value for run in timings[name]["model"] for value in run]
        latency = stage4._latency_summary(candidate_flat)
        baseline_latency = stage4._latency_summary(baseline_flat)
        latency["median_relative_increase"] = latency["median_ms"] / baseline_latency["median_ms"] - 1
        latency["p95_relative_increase"] = latency["p95_ms"] / baseline_latency["p95_ms"] - 1
        latency["paired_bootstrap_95_ci"] = stage4._latency_bootstrap(timings[name]["baseline"], timings[name]["candidate"], seed=stage4.BOOTSTRAP_SEED)
        latency_vs_light = stage4._latency_bootstrap(timings["B-lightweight-R10"]["candidate"], timings[name]["candidate"], seed=stage4.BOOTSTRAP_SEED)
        light_elapsed = [value for run in timings["B-lightweight-R10"]["candidate"] for value in run]
        latency["vs_frozen_lightweight"] = {
            "median_delta_ms": latency["median_ms"] - statistics.median(light_elapsed),
            "p95_delta_ms": latency["p95_ms"] - float(np.percentile(light_elapsed, 95)),
            "paired_bootstrap_95_ci": latency_vs_light,
            "interpretation": "paired by round and query identity; secondary latency comparison",
        }
        median_gate = stage4._classify_latency_gate(latency["median_relative_increase"], latency["paired_bootstrap_95_ci"]["median_relative_increase"], 0.10)
        p95_gate = stage4._classify_latency_gate(latency["p95_relative_increase"], latency["paired_bootstrap_95_ci"]["p95_relative_increase"], 0.20)
        precision_ok = metrics["precision_at_5"] >= base_metrics["precision_at_5"]
        mrr_ok = metrics["mrr_at_5"] >= base_metrics["mrr_at_5"]
        report = {
            "experiment_id": name,
            "candidate_depth": DEPTHS.get(name),
            "metrics": metrics,
            "delta_vs_original_baseline": {
                "precision_at_5": metrics["precision_at_5"] - base_metrics["precision_at_5"],
                "recall_at_5": metrics["recall_at_5"] - base_metrics["recall_at_5"],
                "mrr_at_5": metrics["mrr_at_5"] - base_metrics["mrr_at_5"],
                "miss_rate_at_5": metrics["miss_rate_at_5"] - base_metrics["miss_rate_at_5"],
            },
            "paired_bootstrap_vs_original": ci_base,
            "paired_bootstrap_vs_frozen_lightweight": ci_light,
            "query_changes_vs_original": paired_counts_base,
            "query_changes_vs_frozen_lightweight": paired_counts_light,
            "query_analysis_vs_original": _query_analysis(base_rows, rows),
            "latency": latency,
            "reranker_latency": stage4._latency_summary(reranker_flat),
            "cross_encoder_inference_latency": stage4._latency_summary(model_flat),
            "candidate_retrieval_latency": stage4._latency_summary([
                total - rerank
                for total_round, rerank_round in zip(timings[name]["candidate"], timings[name]["reranker"])
                for total, rerank in zip(total_round, rerank_round)
            ]),
            "guardrails": {
                "precision_at_5": precision_ok,
                "mrr_at_5": mrr_ok,
                "median_latency_within_10_percent": median_gate,
                "p95_latency_within_20_percent": p95_gate,
                "all_quality_and_latency_guardrails_pass": precision_ok and mrr_ok and median_gate == "pass" and p95_gate == "pass",
            },
            "query_results": rows,
        }
        reports.append(report)
        output_path = exclusive_result_path(timestamp, name.lower().replace("-", "_"))
        evaluator.write_result(report, output_path)

    summary = {
        "benchmark": "advanced_rag_v2",
        "stage": "4.1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "no_heldout_evaluation": True,
        "baseline_reference": {
            "path": PHASE_A_BASELINE_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256(PHASE_A_BASELINE_PATH),
            "metrics": base_metrics,
        },
        "frozen_lightweight_reference": {
            "path": FROZEN_RESULT_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256(FROZEN_RESULT_PATH),
            "metrics": light_metrics,
        },
        "data_hashes": {
            "corpus": sha256(evaluator.CORPUS_PATH).lower(),
            "queries_and_judgments": sha256(evaluator.QUERIES_PATH).lower(),
        },
        "configuration_hashes": {
            "original_baseline": sha256(BASELINE_PATH),
            "frozen_lightweight": sha256(FROZEN_PATH),
        },
        "implementation_hashes": {
            "reranker": sha256(BENCHMARK_DIR / "cross_encoder_reranker.py"),
            "runner": sha256(Path(__file__)),
        },
        "model": model_info,
        "input_construction": {
            "format": "document title + two newlines + document content; query passed as first sequence",
            "headings_or_path": "not present as a separate field in the benchmark chunk representation; omitted",
            "labels_or_answers_in_model_input": False,
            "truncation_policy": "tokenizer pair truncation='longest_first', maximum sequence length 512",
            "truncation_audit": truncation,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "torch": __import__("importlib.metadata", fromlist=["version"]).version("torch"),
            "transformers": __import__("importlib.metadata", fromlist=["version"]).version("transformers"),
            "sentence_transformers": __import__("importlib.metadata", fromlist=["version"]).version("sentence-transformers"),
            "huggingface_hub": __import__("huggingface_hub").__version__,
            "torch_threads": torch.get_num_threads(),
            "warmup_rounds_per_configuration": 1,
            "paired_latency_rounds": 5,
            "execution_order": "paired baseline/candidate, alternating baseline-first and candidate-first by round",
            "memory": memory,
            "cold_setup_ms": {
                "cross_encoder_initialization": cold_model_ms,
                "embedding_snapshot_lookup": embedding_snapshot_ms,
                "embedding_provider_initialization": embedding_provider_init_ms,
                "temporary_index_build_and_corpus_embedding": index_setup_ms,
                "corpus_embedding": corpus_embedding_ms,
                "ephemeral_index_insert": vector_index_ms,
            },
        },
        "quality_results": [
            {key: value for key, value in report.items() if key != "query_results"}
            for report in reports
        ],
        "selection": {
            "chosen_configuration": None,
            "reason": "selection is determined from the prespecified target, quality guardrails, latency guardrails, and repeatability after results; frozen lightweight reference is preserved",
        },
        "safety": {
            "development_queries_only": True,
            "heldout_queries_not_loaded_for_scoring": True,
            "production_retrieval_defaults_unchanged": True,
            "production_databases_or_vault_not_opened": True,
            "dependencies_changed": False,
            "model_remote_code_enabled": False,
            "model_loaded_from_local_cache": True,
        },
    }
    summary_path = exclusive_result_path(timestamp, "summary")
    summary["summary_result_path"] = summary_path.relative_to(ROOT).as_posix()
    evaluator.write_result(summary, summary_path)
    return summary


def run_corrected_depth_controls() -> dict[str, Any]:
    """Repeat depth-only controls while preserving the original baseline reranker."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    frozen, _frozen_result, phase_a_baseline = _load_phase_a_references()
    documents, queries = load_development_benchmark()
    documents = sorted(documents, key=lambda doc: doc["document_id"])
    queries = sorted(queries, key=lambda query: query["query_id"])
    verify_development_only(queries)
    if sha256(evaluator.CORPUS_PATH).lower() != frozen["dataset_sha256"]["corpus"] or sha256(evaluator.QUERIES_PATH).lower() != frozen["dataset_sha256"]["queries_and_judgments"]:
        raise RuntimeError("Benchmark v2 dataset hash changed")

    from huggingface_hub import snapshot_download
    from mikoni_retrieval import RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider
    import tempfile
    import torch

    torch.set_num_threads(4)
    embedding_snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    provider = SentenceTransformerProvider(embedding_snapshot)
    baseline_cfg = evaluator.load_retrieval_config(BASELINE_PATH)
    config_grid = stage4._configuration_grid(evaluator.load_retrieval_config(BENCHMARK_DIR / "configs" / "stage4_candidate.json"))
    c0 = next(row for row in config_grid if row["name"] == stage4.BASELINE_NAME)
    c0["rrf_weights"] = dict(baseline_cfg["rrf_weights"])
    c0["rrf_k"] = baseline_cfg["rrf_k"]
    c0["max_cosine_distance"] = baseline_cfg["max_cosine_distance"]
    c0["allow_uncalibrated_vectors"] = baseline_cfg["allow_uncalibrated_vectors"]
    c0["query_expansion_enabled"] = baseline_cfg["query_expansion_enabled"]
    c0["rerank_coverage_weight"] = baseline_cfg["rerank_coverage_weight"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    names = {"E-depth-only-10": 10, "E-depth-only-20": 20}
    rows_by_name: dict[str, list[dict[str, Any]]] = {}
    times = {name: {"base": [], "candidate": []} for name in names}
    active: dict[str, Any] = {"rerank_ms": 0.0, "model_ms": 0.0, "lightweight_extra_ms": 0.0}

    with tempfile.TemporaryDirectory(prefix="mikoni-rag-stage4-1-controls-") as temp_name:
        repository, vector_store, _client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        records = repository.get_indexable_chunks()
        embeddings = provider.embed([record["chunk"].text for record in records])
        vector_store.upsert(records, embeddings)
        engine = RetrievalEngine(repository, vector_store=vector_store, embedding_provider=provider, config=stage4._retrieval_config(c0))

        warm, *_ = _run_query_batch(
            engine, queries, scenario=BASELINE, active=active, reranker=None,
            intent_classifier=retrieval.classify_intent,
            coverage_weight=float(baseline_cfg["rerank_coverage_weight"]),
        )
        if not _query_rows_match(warm, phase_a_baseline["query_results"]):
            raise RuntimeError("Corrected depth-control warm baseline failed Phase A reproduction")
        for name, depth in names.items():
            control_warm, *_ = _run_query_batch(
                engine, queries, scenario=name, active=active, reranker=None,
                intent_classifier=retrieval.classify_intent,
                coverage_weight=float(baseline_cfg["rerank_coverage_weight"]), depth_only=depth,
            )
            if not _query_rows_match(control_warm, warm):
                raise RuntimeError(f"Depth-only control {name} changed Top-5 compared with baseline")

        for round_index in range(5):
            for name, depth in names.items():
                order = (BASELINE, name) if round_index % 2 == 0 else (name, BASELINE)
                round_rows: dict[str, list[dict[str, Any]]] = {}
                round_times: dict[str, list[float]] = {}
                for scenario in order:
                    depth_only = names.get(scenario)
                    ranked, elapsed, *_ = _run_query_batch(
                        engine, queries, scenario=scenario, active=active, reranker=None,
                        intent_classifier=retrieval.classify_intent,
                        coverage_weight=float(baseline_cfg["rerank_coverage_weight"]), depth_only=depth_only,
                    )
                    round_rows[scenario] = ranked
                    round_times[scenario] = elapsed
                if not _query_rows_match(round_rows[BASELINE], phase_a_baseline["query_results"]):
                    raise RuntimeError("Corrected depth control paired baseline no longer matches Phase A")
                if not _query_rows_match(round_rows[name], round_rows[BASELINE]):
                    raise RuntimeError(f"Depth-only control {name} changed baseline Top-5")
                rows_by_name[name] = round_rows[name]
                times[name]["base"].append(round_times[BASELINE])
                times[name]["candidate"].append(round_times[name])

    reports = []
    base_rows = phase_a_baseline["query_results"]
    base_metrics = stage4._metric_summary(base_rows)
    for name, depth in names.items():
        rows = rows_by_name[name]
        metrics = stage4._metric_summary(rows)
        metrics["relative_miss_rate_reduction_vs_original"] = 0.0
        metric_ci = _bootstrap_metric_effects(base_rows, rows)
        flat_base = [value for run in times[name]["base"] for value in run]
        flat_candidate = [value for run in times[name]["candidate"] for value in run]
        base_latency = stage4._latency_summary(flat_base)
        candidate_latency = stage4._latency_summary(flat_candidate)
        candidate_latency["median_relative_increase"] = candidate_latency["median_ms"] / base_latency["median_ms"] - 1
        candidate_latency["p95_relative_increase"] = candidate_latency["p95_ms"] / base_latency["p95_ms"] - 1
        candidate_latency["paired_bootstrap_95_ci"] = stage4._latency_bootstrap(times[name]["base"], times[name]["candidate"], seed=stage4.BOOTSTRAP_SEED)
        med_gate = stage4._classify_latency_gate(candidate_latency["median_relative_increase"], candidate_latency["paired_bootstrap_95_ci"]["median_relative_increase"], 0.10)
        p95_gate = stage4._classify_latency_gate(candidate_latency["p95_relative_increase"], candidate_latency["paired_bootstrap_95_ci"]["p95_relative_increase"], 0.20)
        config = {"candidate_generator": "original baseline", "baseline_reranker": True, "candidate_depth": depth, "cross_encoder": False}
        report = {
            "experiment_id": name + "-corrected",
            "configuration": config,
            "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest().upper(),
            "metrics": metrics,
            "paired_bootstrap_vs_original": metric_ci,
            "query_changes_vs_original": _ranking_counts(base_rows, rows),
            "latency": candidate_latency,
            "guardrails": {
                "precision_at_5": metrics["precision_at_5"] >= base_metrics["precision_at_5"],
                "mrr_at_5": metrics["mrr_at_5"] >= base_metrics["mrr_at_5"],
                "median_latency_within_10_percent": med_gate,
                "p95_latency_within_20_percent": p95_gate,
            },
            "query_results": rows,
            "no_heldout_evaluation": True,
        }
        path = exclusive_result_path(timestamp, name.lower().replace("-", "_") + "_corrected")
        evaluator.write_result(report, path)
        reports.append({key: value for key, value in report.items() if key != "query_results"} | {"result_path": path.relative_to(ROOT).as_posix()})
    summary = {
        "benchmark": "advanced_rag_v2",
        "stage": "4.1-depth-control-correction",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "dataset_hashes": {
            "corpus": sha256(evaluator.CORPUS_PATH).lower(),
            "queries_and_judgments": sha256(evaluator.QUERIES_PATH).lower(),
        },
        "baseline_config_sha256": sha256(BASELINE_PATH),
        "corrected_control_implementation_sha256": sha256(Path(__file__)),
        "controls": reports,
        "historical_artifacts_preserved": True,
        "no_heldout_evaluation": True,
    }
    summary_path = exclusive_result_path(timestamp, "corrected_depth_controls_summary")
    summary["summary_result_path"] = summary_path.relative_to(ROOT).as_posix()
    evaluator.write_result(summary, summary_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corrected-depth-controls", action="store_true", help="Run fixed development-only candidate-depth controls without loading the Cross-Encoder.")
    args = parser.parse_args(argv)
    result = run_corrected_depth_controls() if args.corrected_depth_controls else run_development_experiments()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
