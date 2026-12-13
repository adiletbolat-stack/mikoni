from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


BENCHMARK_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = BENCHMARK_DIR.parents[1]
CORPUS_PATH = BENCHMARK_DIR / "corpus.json"
QUERIES_PATH = BENCHMARK_DIR / "queries.json"
EXPERIMENTS_DIR = BENCHMARK_DIR / "experiments"
ALLOWED_QUERY_KINDS = {
    "exact_match",
    "semantic_match",
    "multi_document",
    "no_relevant_documents",
}
EMBEDDING_MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
TOP_K = 5

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def load_benchmark() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    judgment_set = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    if corpus.get("schema_version") != 1 or judgment_set.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark data schema version")
    documents = corpus.get("documents")
    queries = judgment_set.get("queries")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Benchmark corpus must contain documents")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Benchmark judgment set must contain queries")

    document_ids = [item.get("document_id") for item in documents]
    if any(not isinstance(value, str) or not value for value in document_ids):
        raise ValueError("Every corpus document must have a non-empty document_id")
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Corpus document_id values must be unique")
    query_ids = [item.get("query_id") for item in queries]
    if any(not isinstance(value, str) or not value for value in query_ids):
        raise ValueError("Every query must have a non-empty query_id")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Query IDs must be unique")

    known_document_ids = set(document_ids)
    for query in queries:
        relevant = query.get("relevant_document_ids")
        if query.get("kind") not in ALLOWED_QUERY_KINDS:
            raise ValueError(f"Unknown query kind in {query['query_id']}")
        if not isinstance(query.get("query"), str) or not query["query"].strip():
            raise ValueError(f"Query text is empty in {query['query_id']}")
        if not isinstance(relevant, list) or len(set(relevant)) != len(relevant):
            raise ValueError(f"Invalid relevance judgments in {query['query_id']}")
        if not set(relevant) <= known_document_ids:
            raise ValueError(f"Unknown relevant document in {query['query_id']}")
        if (query["kind"] == "no_relevant_documents") != (not relevant):
            raise ValueError(
                f"Query kind and judgments disagree in {query['query_id']}"
            )
    observed_kinds = {query["kind"] for query in queries}
    if observed_kinds != ALLOWED_QUERY_KINDS:
        raise ValueError("Benchmark must cover all four defined query kinds")
    return documents, queries


def calculate_metrics(
    query_results: Sequence[dict[str, Any]], *, k: int = TOP_K
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive")
    answerable = [
        result
        for result in query_results
        if result["relevant_document_ids"]
    ]
    precision_values = [
        len(result["relevant_ranks"]) / k for result in query_results
    ]
    recall_values = [
        len(result["relevant_ranks"]) / len(result["relevant_document_ids"])
        for result in answerable
    ]
    reciprocal_ranks = [
        1 / min(result["relevant_ranks"])
        if result["relevant_ranks"]
        else 0.0
        for result in answerable
    ]
    return {
        "k": k,
        "query_count": len(query_results),
        "answerable_query_count": len(answerable),
        "no_relevant_query_count": len(query_results) - len(answerable),
        "precision_at_5": (
            sum(precision_values) / len(precision_values)
            if precision_values
            else 0.0
        ),
        "recall_at_5": (
            sum(recall_values) / len(recall_values) if recall_values else None
        ),
        "mrr_at_5": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks
            else None
        ),
    }


def resolve_rrf_weights(
    overrides: Mapping[str, float] | None = None,
) -> dict[str, float]:
    from mikoni_retrieval import DEFAULT_RRF_WEIGHTS, RetrievalConfig

    weights = dict(DEFAULT_RRF_WEIGHTS)
    if overrides:
        unknown = set(overrides) - set(weights)
        if unknown:
            raise ValueError(f"Unknown RRF weight channel(s): {sorted(unknown)}")
        weights.update(overrides)
    RetrievalConfig(
        allow_uncalibrated_vectors=True,
        rrf_weights=weights,
    )
    return weights


def resolve_rerank_coverage_weight(override: float | None = None) -> float:
    from mikoni_retrieval import (
        DEFAULT_RERANK_COVERAGE_WEIGHT,
        RetrievalConfig,
    )

    weight = (
        DEFAULT_RERANK_COVERAGE_WEIGHT
        if override is None
        else override
    )
    RetrievalConfig(
        allow_uncalibrated_vectors=True,
        rerank_coverage_weight=weight,
    )
    return weight


def validate_output_path(path: Path) -> Path:
    output_path = path.resolve()
    try:
        output_path.relative_to(EXPERIMENTS_DIR.resolve())
    except ValueError as error:
        raise ValueError(
            "Results must be written inside the experiments directory"
        ) from error
    return output_path


def _insert_corpus(repository: Any, documents: Sequence[dict[str, Any]]) -> None:
    from mikoni_sqlite import Chunk

    for document in documents:
        text = document["content"]
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        document_id = document["document_id"]
        repository.upsert_document(
            document_id=document_id,
            source_type="obsidian",
            relative_path=f"benchmark/{document['path']}",
            title=document["title"],
            content_hash=content_hash,
            status="indexed",
            metadata={"benchmark": "advanced_rag_baseline"},
        )
        repository.add_chunks(
            document_id,
            [
                Chunk(
                    chunk_id=f"chunk-{document_id}",
                    document_id=document_id,
                    position=0,
                    section_path=None,
                    text=text,
                    content_hash=content_hash,
                    token_count=None,
                    metadata={"benchmark": "advanced_rag_baseline"},
                )
            ],
        )


def _run_retrieval(
    documents: Sequence[dict[str, Any]],
    queries: Sequence[dict[str, Any]],
    rrf_weights: Mapping[str, float],
    max_cosine_distance: float | None,
    rerank_coverage_weight: float,
    query_expansion_enabled: bool,
) -> tuple[list[dict[str, Any]], str]:
    os.environ["HF_HUB_OFFLINE"] = "1"

    import chromadb
    from huggingface_hub import snapshot_download

    from mikoni_retrieval import RetrievalConfig, RetrievalEngine
    from mikoni_sqlite import MemoryRepository
    from mikoni_vector_index import (
        ChromaVectorStore,
        EMBEDDING_MODEL,
        SentenceTransformerProvider,
        load_vector_config,
    )

    model_snapshot = snapshot_download(
        f"sentence-transformers/{EMBEDDING_MODEL}",
        revision=EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    model_revision = Path(model_snapshot).name
    provider = SentenceTransformerProvider(model_snapshot)
    with tempfile.TemporaryDirectory(prefix="mikoni-rag-baseline-") as temp_dir:
        data_dir = Path(temp_dir) / "data"
        repository = MemoryRepository(data_dir)
        repository.initialize()
        _insert_corpus(repository, documents)

        config = load_vector_config(
            data_dir,
            repository_root=REPOSITORY_ROOT,
        )
        client = chromadb.EphemeralClient(
            settings=chromadb.Settings(
                allow_reset=True,
                anonymized_telemetry=False,
            )
        )
        vector_store = ChromaVectorStore(config, client=client)
        records = repository.get_indexable_chunks()
        embeddings = provider.embed([record["chunk"].text for record in records])
        vector_store.upsert(records, embeddings)

        # The default experiment opts into uncalibrated vectors; threshold
        # experiments pass their explicit cutoff through the same config.
        engine = RetrievalEngine(
            repository,
            vector_store=vector_store,
            embedding_provider=provider,
            config=RetrievalConfig(
                max_cosine_distance=max_cosine_distance,
                allow_uncalibrated_vectors=max_cosine_distance is None,
                rrf_weights=rrf_weights,
                rerank_coverage_weight=rerank_coverage_weight,
                query_expansion_enabled=query_expansion_enabled,
            ),
        )
        results: list[dict[str, Any]] = []
        for query in queries:
            retrieval = engine.retrieve(query["query"], token_budget=100_000)
            top_candidates = retrieval.candidates[:TOP_K]
            ranked_document_ids = [
                candidate.document_id
                for candidate in top_candidates
                if candidate.document_id is not None
            ]
            relevant = set(query["relevant_document_ids"])
            relevant_ranks = [
                rank
                for rank, document_id in enumerate(ranked_document_ids, start=1)
                if document_id in relevant
            ]
            results.append(
                {
                    "query_id": query["query_id"],
                    "kind": query["kind"],
                    "query": query["query"],
                    "relevant_document_ids": query["relevant_document_ids"],
                    "ranked_document_ids": ranked_document_ids,
                    "relevant_ranks": relevant_ranks,
                    "retrieved_relevant_document_ids": [
                        document_id
                        for document_id in ranked_document_ids
                        if document_id in relevant
                    ],
                    "reciprocal_rank_at_5": (
                        1 / min(relevant_ranks) if relevant_ranks else 0.0
                    )
                    if relevant
                    else None,
                    "recall_at_5": (
                        len(relevant_ranks) / len(relevant) if relevant else None
                    ),
                    "precision_at_5": len(relevant_ranks) / TOP_K,
                    "channel_counts": dict(retrieval.diagnostics.channel_counts),
                    "candidate_diagnostics": [
                        {
                            "document_id": candidate.document_id,
                            "channels": list(candidate.channels),
                            "channel_ranks": dict(candidate.channel_ranks),
                            "channel_metrics": dict(candidate.channel_metrics),
                            "rrf_score": candidate.rrf_score,
                            "score": candidate.score,
                        }
                        for candidate in retrieval.candidates
                    ],
                }
            )
        return results, model_revision


def _package_version(package: str) -> str:
    return importlib.metadata.version(package)


def build_report(
    rrf_weight_overrides: Mapping[str, float] | None = None,
    *,
    max_cosine_distance: float | None = None,
    rerank_coverage_weight: float | None = None,
    query_expansion_enabled: bool = False,
) -> dict[str, Any]:
    import torch

    documents, queries = load_benchmark()
    rrf_weights = resolve_rrf_weights(rrf_weight_overrides)
    coverage_weight = resolve_rerank_coverage_weight(rerank_coverage_weight)
    from mikoni_retrieval import RetrievalConfig

    RetrievalConfig(
        max_cosine_distance=max_cosine_distance,
        allow_uncalibrated_vectors=max_cosine_distance is None,
        rrf_weights=rrf_weights,
        rerank_coverage_weight=coverage_weight,
        query_expansion_enabled=query_expansion_enabled,
    )
    query_results, model_revision = _run_retrieval(
        documents,
        queries,
        rrf_weights,
        max_cosine_distance,
        coverage_weight,
        query_expansion_enabled,
    )
    return {
        "benchmark": "advanced_rag_baseline",
        "schema_version": 1,
        "method": {
            "retrieval_engine": "mikoni_retrieval.RetrievalEngine",
            "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
            "embedding_model_revision": model_revision,
            "rrf_weights": rrf_weights,
            "rerank_coverage_weight": coverage_weight,
            "query_expansion_enabled": query_expansion_enabled,
            "vector_distance_threshold": max_cosine_distance,
            "allow_uncalibrated_vectors": max_cosine_distance is None,
            "top_k": TOP_K,
            "precision_denominator": TOP_K,
            "recall_and_mrr_denominator": "answerable queries only",
            "no_relevant_query_precision": "included; relevant count is zero",
            "no_relevant_query_recall_and_mrr": None,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "chromadb": _package_version("chromadb"),
            "huggingface_hub": _package_version("huggingface-hub"),
            "numpy": _package_version("numpy"),
            "sentence_transformers": _package_version("sentence-transformers"),
            "torch": torch.__version__,
            "transformers": _package_version("transformers"),
            "sqlite": sqlite3.sqlite_version,
        },
        "dataset": {
            "corpus_path": "benchmarks/advanced_rag_baseline/corpus.json",
            "judgments_path": "benchmarks/advanced_rag_baseline/queries.json",
            "document_count": len(documents),
            "query_count": len(queries),
            "corpus_kind": "synthetic",
        },
        "metrics": calculate_metrics(query_results),
        "query_results": query_results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Mikoni retrieval on the fixed isolated benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Required output path (must remain inside the experiments directory).",
    )
    parser.add_argument("--rrf-weight-structured", type=float)
    parser.add_argument("--rrf-weight-fts5", type=float)
    parser.add_argument("--rrf-weight-vector", type=float)
    parser.add_argument("--max-cosine-distance", type=float)
    parser.add_argument("--rerank-coverage-weight", type=float)
    parser.add_argument("--enable-query-expansion", action="store_true")
    args = parser.parse_args(argv)
    output_path = validate_output_path(args.output)

    weight_overrides = {
        channel: weight
        for channel, weight in (
            ("structured", args.rrf_weight_structured),
            ("fts5", args.rrf_weight_fts5),
            ("vector", args.rrf_weight_vector),
        )
        if weight is not None
    }
    report = build_report(
        weight_overrides or None,
        max_cosine_distance=args.max_cosine_distance,
        rerank_coverage_weight=args.rerank_coverage_weight,
        query_expansion_enabled=args.enable_query_expansion,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["metrics"], indent=2, sort_keys=True))
    print(f"Results: {output_path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
