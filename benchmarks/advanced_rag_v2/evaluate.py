from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


BENCHMARK_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = BENCHMARK_DIR.parents[1]
CORPUS_PATH = BENCHMARK_DIR / "corpus.json"
QUERIES_PATH = BENCHMARK_DIR / "queries.json"
CONFIG_DIR = BENCHMARK_DIR / "configs"
SPLITS = ("development", "heldout_evaluation")
CATEGORIES = (
    "exact_match",
    "semantic_match",
    "paraphrase",
    "technical_terminology",
    "multi_document",
    "specific_detail",
    "ambiguous",
    "unanswerable",
)
TOP_K = 5
EXPECTED_DOCUMENT_COUNTS = {
    "development": 55,
    "heldout_evaluation": 57,
}
EXPECTED_QUERY_COUNT_PER_SPLIT = 24
EXPECTED_CATEGORY_COUNT_PER_SPLIT = 3
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def validate_benchmark(
    corpus: Any, judgments: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(corpus, dict) or not isinstance(judgments, dict):
        raise ValueError("Corpus and judgments must be JSON objects")
    if corpus.get("schema_version") != 1 or judgments.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark data schema version")
    if corpus.get("benchmark") != "advanced_rag_v2":
        raise ValueError("Corpus benchmark identifier is invalid")
    if judgments.get("benchmark") != "advanced_rag_v2":
        raise ValueError("Judgments benchmark identifier is invalid")
    categories = judgments.get("categories")
    if not isinstance(categories, list) or tuple(categories) != CATEGORIES:
        raise ValueError("Judgment category manifest is incomplete or out of order")

    documents = corpus.get("documents")
    queries = judgments.get("queries")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus must contain documents")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Judgments must contain queries")

    document_by_id: dict[str, dict[str, Any]] = {}
    topic_splits: dict[str, str] = {}
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"Corpus document at index {index} must be an object")
        document_id = _require_string(
            document.get("document_id"), f"Document {index} document_id"
        )
        if document_id in document_by_id:
            raise ValueError(f"Duplicate document_id: {document_id}")
        split = document.get("split")
        if split not in SPLITS:
            raise ValueError(f"Invalid document split in {document_id}")
        topic_id = _require_string(
            document.get("topic_id"), f"Document {document_id} topic_id"
        )
        role = document.get("role")
        if not isinstance(role, str) or role not in {"evidence", "hard_negative"}:
            raise ValueError(f"Invalid document role in {document_id}")
        for field in ("title", "path", "content"):
            _require_string(document.get(field), f"Document {document_id} {field}")
        relative_path = PurePosixPath(document["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe relative document path in {document_id}")
        previous_split = topic_splits.setdefault(topic_id, split)
        if previous_split != split:
            raise ValueError(f"Topic {topic_id} crosses benchmark splits")
        document_by_id[document_id] = document

    query_ids: set[str] = set()
    query_topics: set[str] = set()
    split_queries: Counter[str] = Counter()
    category_counts: Counter[tuple[str, str]] = Counter()
    relevant_ids_all: set[str] = set()
    hard_negative_ids_all: set[str] = set()
    relevant_pairs_by_split: Counter[str] = Counter()
    for index, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError(f"Query at index {index} must be an object")
        query_id = _require_string(query.get("query_id"), f"Query {index} query_id")
        if query_id in query_ids:
            raise ValueError(f"Duplicate query_id: {query_id}")
        query_ids.add(query_id)
        split = query.get("split")
        if split not in SPLITS:
            raise ValueError(f"Invalid query split in {query_id}")
        category = query.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category in {query_id}")
        topic_id = _require_string(query.get("topic_id"), f"Query {query_id} topic_id")
        if topic_id in query_topics:
            raise ValueError(f"Query topic is reused: {topic_id}")
        if topic_id in topic_splits and topic_splits[topic_id] != split:
            raise ValueError(f"Query topic crosses benchmark splits: {topic_id}")
        query_topics.add(topic_id)
        _require_string(query.get("query"), f"Query {query_id} text")
        _require_string(
            query.get("judgment_rationale"), f"Query {query_id} judgment_rationale"
        )
        split_queries[split] += 1
        category_counts[(split, category)] += 1

        relevant = query.get("relevant_document_ids")
        negatives = query.get("hard_negative_document_ids")
        if not isinstance(relevant, list) or not isinstance(negatives, list):
            raise ValueError(f"Judgments must be lists in {query_id}")
        if any(not isinstance(item, str) or not item for item in relevant + negatives):
            raise ValueError(f"Judgment IDs must be non-empty strings in {query_id}")
        if len(set(relevant)) != len(relevant) or len(set(negatives)) != len(negatives):
            raise ValueError(f"Duplicate judgment ID in {query_id}")
        if set(relevant) & set(negatives):
            raise ValueError(f"A document is both relevant and a hard negative in {query_id}")
        if not negatives:
            raise ValueError(f"At least one plausible hard negative is required in {query_id}")
        if category == "unanswerable":
            if relevant:
                raise ValueError(f"Unanswerable query has relevant documents: {query_id}")
        elif not relevant:
            raise ValueError(f"Answerable query has no relevant documents: {query_id}")

        for document_id in relevant:
            document = document_by_id.get(document_id)
            if document is None:
                raise ValueError(f"Unknown relevant document {document_id} in {query_id}")
            if document["split"] != split:
                raise ValueError(f"Relevant document crosses split in {query_id}")
            if document["role"] != "evidence" or document["topic_id"] != topic_id:
                raise ValueError(f"Relevant document has invalid topic or role in {query_id}")
            relevant_ids_all.add(document_id)
            relevant_pairs_by_split[split] += 1

        for document_id in negatives:
            document = document_by_id.get(document_id)
            if document is None:
                raise ValueError(f"Unknown hard negative {document_id} in {query_id}")
            if document["split"] != split or document["role"] != "hard_negative":
                raise ValueError(f"Hard negative crosses split or has invalid role in {query_id}")
            hard_negative_ids_all.add(document_id)

    for split in SPLITS:
        if split_queries[split] != EXPECTED_QUERY_COUNT_PER_SPLIT:
            raise ValueError(f"Incomplete query split: {split}")
        if sum(document["split"] == split for document in documents) != (
            EXPECTED_DOCUMENT_COUNTS[split]
        ):
            raise ValueError(f"Incomplete document split: {split}")
        for category in CATEGORIES:
            if category_counts[(split, category)] != EXPECTED_CATEGORY_COUNT_PER_SPLIT:
                raise ValueError(f"Unbalanced {category} queries in {split}")
    if len(documents) != sum(EXPECTED_DOCUMENT_COUNTS.values()):
        raise ValueError("Corpus document count is incomplete")
    if len(queries) != EXPECTED_QUERY_COUNT_PER_SPLIT * len(SPLITS):
        raise ValueError("Query set is incomplete")
    if any(document["role"] == "evidence" and document["document_id"] not in relevant_ids_all
           for document in documents):
        raise ValueError("An evidence document has no manually assigned relevance judgment")
    if any(
        document["role"] == "hard_negative"
        and document["document_id"] not in hard_negative_ids_all
        for document in documents
    ):
        raise ValueError("A hard-negative document is not referenced by any query")
    if any(document_id not in document_by_id for document_id in relevant_ids_all):
        raise ValueError("A relevance judgment references an unknown document")
    if any(value > TOP_K for value in (len(q["relevant_document_ids"]) for q in queries)):
        raise ValueError("The fixed-denominator ceiling formula requires at most k labels per query")
    if relevant_pairs_by_split != Counter(
        {"development": 49, "heldout_evaluation": 51}
    ):
        raise ValueError("Relevant-pair counts do not match the fixed benchmark design")

    from mikoni_retrieval import classify_intent

    for query in queries:
        if "fts5" not in classify_intent(query["query"]).channels:
            raise ValueError(
                f"Query does not route to the knowledge retrieval channels: "
                f"{query['query_id']}"
            )
    return documents, queries


def load_benchmark() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    judgments = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return validate_benchmark(corpus, judgments)


def load_retrieval_config(path: Path) -> dict[str, Any]:
    config_path = path.resolve()
    try:
        config_path.relative_to(BENCHMARK_DIR.resolve())
    except ValueError as error:
        raise ValueError("Retrieval configurations must be inside the v2 benchmark directory") from error
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Retrieval configuration must be a JSON object")
    required = {
        "name",
        "description",
        "rrf_weights",
        "rrf_k",
        "max_cosine_distance",
        "allow_uncalibrated_vectors",
        "rerank_coverage_weight",
        "query_expansion_enabled",
    }
    if set(raw) != required:
        raise ValueError("Retrieval configuration fields are incomplete or unexpected")
    _require_string(raw["name"], "Configuration name")
    _require_string(raw["description"], "Configuration description")
    weights = raw["rrf_weights"]
    if not isinstance(weights, dict) or set(weights) != {"structured", "fts5", "vector"}:
        raise ValueError("RRF weights must specify structured, fts5, and vector channels")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in weights.values()
    ):
        raise ValueError("RRF weights must be finite non-negative numbers")
    if isinstance(raw["rrf_k"], bool) or not isinstance(raw["rrf_k"], int) or raw["rrf_k"] < 1:
        raise ValueError("rrf_k must be a positive integer")
    threshold = raw["max_cosine_distance"]
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 2
    ):
        raise ValueError("max_cosine_distance must be null or between 0 and 2")
    if not isinstance(raw["allow_uncalibrated_vectors"], bool):
        raise ValueError("allow_uncalibrated_vectors must be boolean")
    weight = raw["rerank_coverage_weight"]
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0
    ):
        raise ValueError("rerank_coverage_weight must be a finite non-negative number")
    if not isinstance(raw["query_expansion_enabled"], bool):
        raise ValueError("query_expansion_enabled must be boolean")
    return raw


def _retrieval_config_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "rrf_weights": dict(config["rrf_weights"]),
        "rrf_k": config["rrf_k"],
        "max_cosine_distance": config["max_cosine_distance"],
        "allow_uncalibrated_vectors": config["allow_uncalibrated_vectors"],
        "rerank_coverage_weight": config["rerank_coverage_weight"],
        "query_expansion_enabled": config["query_expansion_enabled"],
    }


def calculate_metrics(
    query_results: Sequence[Mapping[str, Any]], *, k: int = TOP_K
) -> dict[str, Any]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if not query_results:
        raise ValueError("At least one query result is required")
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    answerable_count = 0
    relevant_pair_count = 0
    hit_count = 0

    for result in query_results:
        relevant_ids = result.get("relevant_document_ids")
        ranked_ids = result.get("ranked_document_ids")
        if not isinstance(relevant_ids, list) or not isinstance(ranked_ids, list):
            raise ValueError("Each query result needs relevance and ranking lists")
        if len(set(relevant_ids)) != len(relevant_ids):
            raise ValueError("Duplicate relevant document IDs in query result")
        if len(set(ranked_ids)) != len(ranked_ids):
            raise ValueError("Duplicate ranked document IDs in query result")
        if any(not isinstance(item, str) or not item for item in ranked_ids + relevant_ids):
            raise ValueError("Ranked and relevant document IDs must be non-empty strings")
        top_ids = ranked_ids[:k]
        ranks = [rank for rank, item in enumerate(top_ids, 1) if item in set(relevant_ids)]
        hits = len(ranks)
        relevant_pair_count += len(relevant_ids)
        hit_count += hits
        precisions.append(hits / k)
        if relevant_ids:
            answerable_count += 1
            recalls.append(hits / len(relevant_ids))
            reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)

    query_count = len(query_results)
    return {
        "k": k,
        "query_count": query_count,
        "answerable_query_count": answerable_count,
        "no_relevant_query_count": query_count - answerable_count,
        "relevant_pair_count": relevant_pair_count,
        "retrieved_relevant_count": hit_count,
        "precision_denominator": query_count * k,
        "precision_at_5": sum(precisions) / query_count,
        "recall_at_5": sum(recalls) / len(recalls) if recalls else None,
        "mrr_at_5": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks
            else None
        ),
    }


def calculate_theoretical_precision_ceiling(
    queries: Sequence[Mapping[str, Any]], *, k: int = TOP_K
) -> dict[str, Any]:
    if not queries:
        raise ValueError("At least one query is required to calculate the ceiling")
    pair_count = sum(len(query["relevant_document_ids"]) for query in queries)
    if any(len(query["relevant_document_ids"]) > k for query in queries):
        raise ValueError("The fixed-denominator ceiling formula requires at most k labels per query")
    denominator = len(queries) * k
    return {
        "relevant_pair_count": pair_count,
        "scored_query_count": len(queries),
        "precision_denominator": denominator,
        "precision_at_5_ceiling": pair_count / denominator,
    }


def calculate_category_metrics(
    query_results: Sequence[Mapping[str, Any]], *, k: int = TOP_K
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for result in query_results:
        category = result.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError("Each query result must have a category")
        grouped.setdefault(category, []).append(result)
    return {
        category: calculate_metrics(grouped[category], k=k)
        for category in sorted(grouped)
    }


def validate_output_path(path: Path) -> Path:
    output_path = path.resolve()
    try:
        output_path.relative_to(BENCHMARK_DIR.resolve())
    except ValueError as error:
        raise ValueError("Results must be written inside the v2 benchmark directory") from error
    if output_path == BENCHMARK_DIR.resolve() or output_path.suffix.casefold() != ".json":
        raise ValueError("Result output must be a JSON file inside the v2 benchmark directory")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing result: {output_path}")
    return output_path


def write_result(report: Mapping[str, Any], path: Path) -> Path:
    output_path = validate_output_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as result_file:
        json.dump(report, result_file, ensure_ascii=False, indent=2, sort_keys=True)
        result_file.write("\n")
    return output_path


def create_isolated_resources(temp_dir: Path) -> tuple[Any, Any, Any]:
    import chromadb

    from mikoni_sqlite import MemoryRepository
    from mikoni_vector_index import ChromaVectorStore, load_vector_config

    temp_root = Path(tempfile.gettempdir()).resolve()
    isolated_root = temp_dir.resolve()
    try:
        isolated_root.relative_to(REPOSITORY_ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("Benchmark storage cannot reside in the repository")
    try:
        isolated_root.relative_to(temp_root)
    except ValueError as error:
        raise ValueError("Benchmark storage must reside under the system temporary directory") from error
    data_dir = (isolated_root / "data").resolve()
    repository = MemoryRepository(data_dir)
    repository.initialize()
    vector_config = load_vector_config(
        data_dir,
        repository_root=REPOSITORY_ROOT,
    )
    client = chromadb.EphemeralClient(
        settings=chromadb.Settings(
            allow_reset=True,
            anonymized_telemetry=False,
        )
    )
    vector_store = ChromaVectorStore(vector_config, client=client)
    return repository, vector_store, client


def _insert_corpus(repository: Any, documents: Sequence[Mapping[str, Any]]) -> None:
    from mikoni_sqlite import Chunk

    for document in documents:
        text = document["content"]
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        document_id = document["document_id"]
        repository.upsert_document(
            document_id=document_id,
            source_type="obsidian",
            relative_path=f"benchmark/advanced_rag_v2/{document['path']}",
            title=document["title"],
            content_hash=content_hash,
            status="indexed",
            metadata={
                "benchmark": "advanced_rag_v2",
                "split": document["split"],
                "topic_id": document["topic_id"],
                "role": document["role"],
            },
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
                    metadata={"benchmark": "advanced_rag_v2"},
                )
            ],
        )


def _evaluate_queries(
    engine: Any, queries: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    query_results: list[dict[str, Any]] = []
    retrieval_started = time.perf_counter()
    for query in queries:
        query_started = time.perf_counter()
        retrieval = engine.retrieve(query["query"], token_budget=100_000)
        ranked_candidates = [
            candidate
            for candidate in retrieval.candidates
            if candidate.document_id is not None
        ][:TOP_K]
        ranked_ids = [candidate.document_id for candidate in ranked_candidates]
        if len(set(ranked_ids)) != len(ranked_ids):
            raise RuntimeError(f"Retrieval returned duplicate document IDs for {query['query_id']}")
        relevant = set(query["relevant_document_ids"])
        relevant_ranks = [
            rank
            for rank, document_id in enumerate(ranked_ids, start=1)
            if document_id in relevant
        ]
        query_results.append(
            {
                "query_id": query["query_id"],
                "split": query["split"],
                "category": query["category"],
                "topic_id": query["topic_id"],
                "query": query["query"],
                "relevant_document_ids": list(query["relevant_document_ids"]),
                "hard_negative_document_ids": list(
                    query["hard_negative_document_ids"]
                ),
                "ranked_document_ids": ranked_ids,
                "relevant_ranks": relevant_ranks,
                "retrieved_relevant_document_ids": [
                    document_id for document_id in ranked_ids if document_id in relevant
                ],
                "precision_at_5": len(relevant_ranks) / TOP_K,
                "recall_at_5": (
                    len(relevant_ranks) / len(relevant) if relevant else None
                ),
                "reciprocal_rank_at_5": (
                    1 / relevant_ranks[0] if relevant_ranks else 0.0
                )
                if relevant
                else None,
                "retrieval_time_ms": (time.perf_counter() - query_started) * 1000,
                "channel_counts": dict(retrieval.diagnostics.channel_counts),
            }
        )
    return query_results, (time.perf_counter() - retrieval_started) * 1000


def _run_retrieval(
    documents: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], str, dict[str, float]]:
    os.environ["HF_HUB_OFFLINE"] = "1"

    from huggingface_hub import snapshot_download

    from mikoni_retrieval import RetrievalConfig, RetrievalEngine
    from mikoni_vector_index import SentenceTransformerProvider

    overall_started = time.perf_counter()
    model_snapshot = snapshot_download(
        f"sentence-transformers/{EMBEDDING_MODEL}",
        revision=EMBEDDING_MODEL_REVISION,
        local_files_only=True,
    )
    model_revision = Path(model_snapshot).name
    provider = SentenceTransformerProvider(model_snapshot)
    with tempfile.TemporaryDirectory(prefix="mikoni-rag-v2-") as temp_name:
        temp_dir = Path(temp_name)
        database_started = time.perf_counter()
        repository, vector_store, client = create_isolated_resources(temp_dir)
        _insert_corpus(repository, documents)
        database_indexing_ms = (time.perf_counter() - database_started) * 1000

        records = repository.get_indexable_chunks()
        embedding_started = time.perf_counter()
        embeddings = provider.embed([record["chunk"].text for record in records])
        embedding_ms = (time.perf_counter() - embedding_started) * 1000
        vector_started = time.perf_counter()
        vector_store.upsert(records, embeddings)
        vector_indexing_ms = (time.perf_counter() - vector_started) * 1000

        engine = RetrievalEngine(
            repository,
            vector_store=vector_store,
            embedding_provider=provider,
            config=RetrievalConfig(**_retrieval_config_kwargs(config)),
        )
        query_results, retrieval_total_ms = _evaluate_queries(
            engine, sorted(queries, key=lambda query: query["query_id"])
        )
        collection_names = {
            getattr(collection, "name", collection)
            for collection in client.list_collections()
        }
        if collection_names != {vector_store.config.collection_name}:
            raise RuntimeError("Unexpected collection state in the isolated Chroma client")

    return (
        query_results,
        model_revision,
        {
            "sqlite_setup_and_document_indexing_ms": database_indexing_ms,
            "embedding_ms": embedding_ms,
            "chroma_indexing_ms": vector_indexing_ms,
            "retrieval_total_ms": retrieval_total_ms,
            "retrieval_average_per_query_ms": retrieval_total_ms / len(query_results),
            "wall_clock_ms": (time.perf_counter() - overall_started) * 1000,
        },
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(
    split: str,
    config_path: Path,
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"Unknown benchmark split: {split}")
    config = load_retrieval_config(config_path)
    from mikoni_retrieval import RetrievalConfig

    RetrievalConfig(**_retrieval_config_kwargs(config))
    all_documents, all_queries = load_benchmark()
    documents = sorted(
        (document for document in all_documents if document["split"] == split),
        key=lambda document: document["document_id"],
    )
    queries = sorted(
        (query for query in all_queries if query["split"] == split),
        key=lambda query: query["query_id"],
    )
    ceiling = calculate_theoretical_precision_ceiling(queries)
    query_results, model_revision, runtime = _run_retrieval(
        documents,
        queries,
        config,
    )
    metrics = calculate_metrics(query_results)
    metrics["theoretical_precision_at_5_ceiling"] = ceiling[
        "precision_at_5_ceiling"
    ]
    return {
        "benchmark": "advanced_rag_v2",
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "corpus_kind": "synthetic",
            "corpus_path": "benchmarks/advanced_rag_v2/corpus.json",
            "corpus_sha256": _sha256(CORPUS_PATH),
            "judgments_path": "benchmarks/advanced_rag_v2/queries.json",
            "judgments_sha256": _sha256(QUERIES_PATH),
            "split": split,
            "document_count": len(documents),
            "total_document_count": len(all_documents),
            "query_count": len(queries),
            "total_query_count": len(all_queries),
            "relevant_pair_count": ceiling["relevant_pair_count"],
            "theoretical_precision_at_5_ceiling": ceiling[
                "precision_at_5_ceiling"
            ],
        },
        "method": {
            "retrieval_engine": "mikoni_retrieval.RetrievalEngine",
            "embedding_model": EMBEDDING_MODEL,
            "embedding_model_revision": model_revision,
            "retrieval_config": config,
            "top_k": TOP_K,
            "precision_denominator": "5 slots per query, including unanswerable queries",
            "recall_and_mrr_denominator": "answerable queries only",
            "unanswerable_query_precision": "included with zero relevant hits",
            "unanswerable_query_recall_and_mrr": None,
            "ranking_algorithm_modified": False,
            "evaluation_only_uncalibrated_vectors": config[
                "allow_uncalibrated_vectors"
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "chromadb": importlib.metadata.version("chromadb"),
            "huggingface_hub": importlib.metadata.version("huggingface-hub"),
            "numpy": importlib.metadata.version("numpy"),
            "sentence_transformers": importlib.metadata.version(
                "sentence-transformers"
            ),
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "sqlite": sqlite3.sqlite_version,
        },
        "storage_isolation": {
            "sqlite": "TemporaryDirectory per run",
            "chroma": "chromadb.EphemeralClient per run",
            "production_paths_used": False,
            "voice_loop_or_vault_used": False,
        },
        "metrics": metrics,
        "category_metrics": calculate_category_metrics(query_results),
        "runtime_ms": runtime,
        "query_results": query_results,
    }


def verify_repeat_consistency(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(reports) < 2:
        raise ValueError("At least two run reports are needed for consistency checking")
    first = reports[0]
    fixed_fields = ("benchmark", "dataset", "method", "metrics", "category_metrics")
    first_rankings = [
        (row["query_id"], row["ranked_document_ids"])
        for row in first["query_results"]
    ]
    for report in reports[1:]:
        if any(report[field] != first[field] for field in fixed_fields):
            raise ValueError("Repeated baseline reports differ in fixed results or configuration")
        rankings = [
            (row["query_id"], row["ranked_document_ids"])
            for row in report["query_results"]
        ]
        if rankings != first_rankings:
            raise ValueError("Repeated baseline rankings are not deterministic")
    return {
        "run_count": len(reports),
        "metrics_identical": True,
        "rankings_identical": True,
        "split": first["dataset"]["split"],
        "deterministic": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the isolated Advanced RAG v2 synthetic benchmark."
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "baseline.json",
        help="Retrieval configuration JSON inside the v2 benchmark directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New result JSON path inside benchmarks/advanced_rag_v2/.",
    )
    args = parser.parse_args(argv)
    validate_output_path(args.output)
    report = build_report(args.split, args.config)
    output_path = write_result(report, args.output)
    print(json.dumps(report["metrics"], indent=2, sort_keys=True))
    print(f"Results: {output_path.relative_to(REPOSITORY_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
