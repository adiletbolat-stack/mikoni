"""Read-only retrieval error analysis for the Advanced RAG v2 development split."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


BENCHMARK_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = BENCHMARK_DIR.parents[1]
DEFAULT_OUTPUT = BENCHMARK_DIR / "diagnostics" / "development_retrieval_errors_stage3_2.json"
PRE_REFACTOR_BASELINE = BENCHMARK_DIR / "results" / "baseline_development_stage3_2_pre.json"

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import evaluate as evaluator  # noqa: E402


def _candidate_summary(candidate: Any, rank: int, relevant: set[str], negatives: set[str]) -> dict[str, Any]:
    document_id = candidate.document_id
    if document_id in relevant:
        judgment = "relevant"
    elif document_id in negatives:
        judgment = "hard_negative"
    else:
        judgment = "unjudged_for_query"
    return {
        "rank": rank,
        "document_id": document_id,
        "judgment": judgment,
        "title": candidate.title,
        "channels": list(candidate.channels),
        "channel_ranks": dict(candidate.channel_ranks),
        "channel_metrics": dict(candidate.channel_metrics),
        "rrf_score": candidate.rrf_score,
        "final_score": candidate.score,
    }


def _analyze_query(engine: Any, query: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    result = engine.retrieve(query["query"], token_budget=100_000)
    candidates = [candidate for candidate in result.candidates if candidate.document_id is not None]
    relevant = set(query["relevant_document_ids"])
    negatives = set(query["hard_negative_document_ids"])
    ranked_ids = [candidate.document_id for candidate in candidates[:evaluator.TOP_K]]
    hits = relevant.intersection(ranked_ids)
    if not relevant:
        outcome = "unanswerable"
    elif not hits:
        outcome = "failed"
    elif hits == relevant:
        outcome = "complete"
    else:
        outcome = "partial"

    final_rank_by_id = {candidate.document_id: rank for rank, candidate in enumerate(candidates, 1)}
    candidates_by_id = {candidate.document_id: candidate for candidate in candidates}
    relevant_document_diagnostics = []
    for document_id in query["relevant_document_ids"]:
        candidate = candidates_by_id.get(document_id)
        relevant_document_diagnostics.append(
            {
                "document_id": document_id,
                "top5_rank": final_rank_by_id.get(document_id)
                if final_rank_by_id.get(document_id, evaluator.TOP_K + 1) <= evaluator.TOP_K
                else None,
                "final_rank": final_rank_by_id.get(document_id),
                "miss_type": (
                    "retrieved_top5"
                    if final_rank_by_id.get(document_id, evaluator.TOP_K + 1) <= evaluator.TOP_K
                    else "ranked_below_top5"
                    if candidate is not None
                    else "absent_from_final_candidates"
                ),
                "channels": list(candidate.channels) if candidate else [],
                "channel_ranks": dict(candidate.channel_ranks) if candidate else {},
                "channel_metrics": dict(candidate.channel_metrics) if candidate else {},
            }
        )

    retrieved_hard_negatives = sorted(negatives.intersection(ranked_ids))
    return {
        "query_id": query["query_id"],
        "category": query["category"],
        "topic_id": query["topic_id"],
        "query": query["query"],
        "outcome": outcome,
        "relevant_document_count": len(relevant),
        "top5_relevant_count": len(hits),
        "recall_at_5": len(hits) / len(relevant) if relevant else None,
        "relevant_documents": relevant_document_diagnostics,
        "top5": [
            _candidate_summary(candidate, rank, relevant, negatives)
            for rank, candidate in enumerate(candidates[:evaluator.TOP_K], 1)
        ],
        "unanswerable_diagnostic": (
            {
                "top5_nonempty": bool(ranked_ids),
                "retrieved_labeled_hard_negative_document_ids": retrieved_hard_negatives,
                "retrieved_unjudged_document_ids": sorted(
                    set(ranked_ids) - relevant - negatives
                ),
                "interpretation": (
                    "Candidate presence is reported; no acceptance threshold exists, "
                    "so this is not an abstention false-positive rate."
                ),
            }
            if not relevant
            else None
        ),
        "retrieval_diagnostics": {
            "intent": result.intent.intent,
            "channels": list(result.intent.channels),
            "channel_counts": dict(result.diagnostics.channel_counts),
            "channel_errors": dict(result.diagnostics.channel_errors),
            "excluded": dict(result.diagnostics.excluded),
            "stage_ms": dict(result.diagnostics.stage_ms),
            "empty_reason": result.diagnostics.empty_reason,
            "distance_threshold": result.diagnostics.distance_threshold,
            "distance_uncalibrated": result.diagnostics.distance_uncalibrated,
        },
        "analysis_elapsed_ms": (time.perf_counter() - started) * 1000,
    }


def build_diagnostic(output_path: Path) -> dict[str, Any]:
    config_path = BENCHMARK_DIR / "configs" / "baseline.json"
    config = evaluator.load_retrieval_config(config_path)
    from mikoni_retrieval import RetrievalConfig, RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider

    RetrievalConfig(**evaluator._retrieval_config_kwargs(config))
    all_documents, all_queries = evaluator.load_benchmark()
    documents = sorted(
        (document for document in all_documents if document["split"] == "development"),
        key=lambda document: document["document_id"],
    )
    queries = sorted(
        (query for query in all_queries if query["split"] == "development"),
        key=lambda query: query["query_id"],
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    model_snapshot = snapshot_download(
        f"sentence-transformers/{evaluator.EMBEDDING_MODEL}",
        revision=evaluator.EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    model_revision = Path(model_snapshot).name
    provider = SentenceTransformerProvider(model_snapshot)
    with tempfile.TemporaryDirectory(prefix="mikoni-rag-v2-error-analysis-") as temp_name:
        repository, vector_store, client = evaluator.create_isolated_resources(Path(temp_name))
        evaluator._insert_corpus(repository, documents)
        records = repository.get_indexable_chunks()
        vector_store.upsert(records, provider.embed([record["chunk"].text for record in records]))
        engine = RetrievalEngine(
            repository,
            vector_store=vector_store,
            embedding_provider=provider,
            config=RetrievalConfig(**evaluator._retrieval_config_kwargs(config)),
        )
        query_rows = [_analyze_query(engine, query) for query in queries]
        collection_names = {
            getattr(collection, "name", collection) for collection in client.list_collections()
        }
        if collection_names != {vector_store.config.collection_name}:
            raise RuntimeError("Unexpected collection state in the isolated Chroma client")

    outcome_counts = Counter(row["outcome"] for row in query_rows)
    miss_counts = Counter(
        document["miss_type"]
        for row in query_rows
        for document in row["relevant_documents"]
    )
    channel_miss_counts: Counter[str] = Counter()
    for row in query_rows:
        for document in row["relevant_documents"]:
            if document["miss_type"] != "retrieved_top5":
                for channel in document["channels"]:
                    channel_miss_counts[channel] += 1

    query_metric_rows = [
        {
            "relevant_document_ids": list(query["relevant_document_ids"]),
            "ranked_document_ids": [candidate["document_id"] for candidate in row["top5"]],
        }
        for query, row in zip(queries, query_rows, strict=True)
    ]
    aggregate_metrics = evaluator.calculate_metrics(query_metric_rows)
    saved_baseline = json.loads(PRE_REFACTOR_BASELINE.read_text(encoding="utf-8"))
    metric_keys = (
        "query_count",
        "answerable_query_count",
        "relevant_pair_count",
        "retrieved_relevant_count",
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
    )
    if any(aggregate_metrics[key] != saved_baseline["metrics"][key] for key in metric_keys):
        raise RuntimeError("Diagnostic run metrics differ from the saved pre-refactor baseline")
    expected_rankings = {
        row["query_id"]: row["ranked_document_ids"]
        for row in saved_baseline["query_results"]
    }
    observed_rankings = {
        row["query_id"]: [candidate["document_id"] for candidate in row["top5"]]
        for row in query_rows
    }
    if observed_rankings != expected_rankings:
        raise RuntimeError("Diagnostic run rankings differ from the saved pre-refactor baseline")

    per_category: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query, row in zip(queries, query_metric_rows, strict=True):
        grouped[query["category"]].append(row)
    for category, rows in sorted(grouped.items()):
        per_category[category] = evaluator.calculate_metrics(rows)

    return {
        "benchmark": "advanced_rag_v2",
        "schema_version": 1,
        "diagnostic_kind": "development_retrieval_error_analysis",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "query_scope": "only development queries are analyzed; held-out judgments are parsed for fixed-dataset validation but not used for query-level analysis",
        "baseline": {
            "result_path": PRE_REFACTOR_BASELINE.relative_to(REPOSITORY_ROOT).as_posix(),
            "config": config,
            "model": evaluator.EMBEDDING_MODEL,
            "model_revision": model_revision,
            "metrics": aggregate_metrics,
        },
        "dataset": {
            "corpus_sha256": evaluator._sha256(evaluator.CORPUS_PATH),
            "judgments_sha256": evaluator._sha256(evaluator.QUERIES_PATH),
            "development_document_count": len(documents),
            "development_query_count": len(queries),
        },
        "definitions": {
            "complete": "all judged relevant documents appear in final top 5",
            "partial": "at least one but not all judged relevant documents appear in final top 5",
            "failed": "no judged relevant document appears in final top 5",
            "miss_type": "absent from final returned candidates vs present below rank 5",
            "unanswerable": "candidate and labeled hard-negative presence only; not a false-positive judgment because no abstention acceptance rule is defined",
        },
        "summary": {
            "outcome_counts": dict(sorted(outcome_counts.items())),
            "relevant_document_miss_counts": dict(sorted(miss_counts.items())),
            "missed_relevant_candidates_with_channel_provenance": dict(sorted(channel_miss_counts.items())),
            "unanswerable_nonempty_top5_count": sum(
                row["unanswerable_diagnostic"]["top5_nonempty"]
                for row in query_rows
                if row["unanswerable_diagnostic"]
            ),
            "unanswerable_labeled_hard_negative_hits": sum(
                len(row["unanswerable_diagnostic"]["retrieved_labeled_hard_negative_document_ids"])
                for row in query_rows
                if row["unanswerable_diagnostic"]
            ),
        },
        "category_metrics": per_category,
        "queries": query_rows,
        "storage_isolation": {
            "sqlite": "temporary directory per analysis run",
            "chroma": "chromadb.EphemeralClient per analysis run",
            "production_paths_used": False,
            "corpus_or_judgment_files_modified": False,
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
        raise ValueError("Diagnostic output must remain inside benchmarks/advanced_rag_v2") from error
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing diagnostic: {output_path}")
    report = build_diagnostic(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"Diagnostics: {output_path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
