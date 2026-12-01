"""Explicit maintenance tools for the derived ChromaDB knowledge index."""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from mikoni_paths import get_data_dir
from mikoni_sqlite import (
    Chunk,
    DataPathError,
    IndexJob,
    MemoryRepository,
    RepositoryError,
    SCHEMA_VERSION,
    fts5_runtime_available,
)

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "mikoni_knowledge_chunks_v1"
VECTOR_DIRECTORY_NAME = "chroma_knowledge"
VECTOR_METADATA_VERSION = 1
DEFAULT_BATCH_SIZE = 32
MAX_BATCH_SIZE = 128
MAX_JOB_BATCH = 200
JOB_LEASE_SECONDS = 600
OLD_VECTOR_DIRECTORY_NAME = ".chroma_db"


class VectorIndexError(RuntimeError):
    """Raised when the derived vector index is incompatible or unavailable."""


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Embed a batch of texts using one long-lived model instance."""


@dataclass(frozen=True, slots=True)
class VectorIndexConfig:
    data_dir: Path
    vector_dir: Path
    collection_name: str = COLLECTION_NAME
    model_name: str = EMBEDDING_MODEL
    metadata_version: int = VECTOR_METADATA_VERSION


@dataclass(frozen=True, slots=True)
class WorkerResult:
    claimed: int
    indexed: int
    deleted: int
    retried: int
    failed: int


@dataclass(frozen=True, slots=True)
class VectorResult:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any]
    distance: float


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    sqlite_chunks: int
    chroma_chunks: int
    missing_from_chroma: int
    stale_in_chroma: int
    metadata_mismatches: int


def load_vector_config(
    data_dir: str | Path | None = None,
    *,
    repository_root: str | Path | None = None,
) -> VectorIndexConfig:
    """Resolve a new, isolated Chroma directory without creating it."""
    selected_data_dir = (
        Path(data_dir).expanduser().resolve()
        if data_dir is not None
        else get_data_dir().expanduser().resolve()
    )
    project_root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parent
    )
    vector_dir = (selected_data_dir / VECTOR_DIRECTORY_NAME).resolve()
    legacy_dir = (project_root / OLD_VECTOR_DIRECTORY_NAME).resolve()
    frozen_root = Path(getattr(sys, "_MEIPASS", project_root)).resolve()
    if any(_is_relative_to(vector_dir, root) for root in {project_root, frozen_root}):
        raise DataPathError(
            "The knowledge vector index must be outside the source repository "
            "and temporary application directory"
        )
    if vector_dir == legacy_dir or _is_relative_to(vector_dir, legacy_dir):
        raise DataPathError(
            "The knowledge vector index cannot use the legacy .chroma_db directory"
        )
    if any(
        (parent / ".obsidian").is_dir()
        for parent in (selected_data_dir, *selected_data_dir.parents)
    ):
        raise DataPathError(
            "Mikoni's vector index must be outside an Obsidian Vault"
        )
    return VectorIndexConfig(selected_data_dir, vector_dir)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


class SentenceTransformerProvider:
    """Lazy production provider; model initialization happens only on explicit use."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise VectorIndexError(
                "Install sentence-transformers to process Chroma index jobs"
            ) from error
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=min(DEFAULT_BATCH_SIZE, len(texts)),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.tolist()


class ChromaVectorStore:
    """Owns only Mikoni Knowledge's separate persistent collection."""

    def __init__(
        self,
        config: VectorIndexConfig,
        *,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self._client = client
        self._collection: Any | None = None
        self._dimension: int | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import chromadb
            except ImportError as error:
                raise VectorIndexError(
                    "Install chromadb to use the knowledge vector index"
                ) from error
            try:
                self.config.vector_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.config.vector_dir),
                    settings=chromadb.Settings(anonymized_telemetry=False),
                )
            except Exception as error:
                raise VectorIndexError(
                    f"Could not open Mikoni Knowledge ChromaDB "
                    f"({type(error).__name__})"
                ) from error
        return self._client

    def _existing_collection(self, *, create_client: bool = False) -> Any | None:
        if self._client is None and not create_client:
            chroma_database = self.config.vector_dir / "chroma.sqlite3"
            if not chroma_database.is_file():
                return None
        client = self._get_client()
        try:
            names = {
                getattr(item, "name", item)
                for item in client.list_collections()
            }
        except Exception as error:
            raise VectorIndexError(
                f"Could not list ChromaDB collections ({type(error).__name__})"
            ) from error
        if self.config.collection_name not in names:
            return None
        try:
            return client.get_collection(name=self.config.collection_name)
        except Exception as error:
            raise VectorIndexError(
                f"Could not open the Mikoni Knowledge collection "
                f"({type(error).__name__})"
            ) from error

    def ensure_collection(self, dimension: int) -> Any:
        if dimension < 1:
            raise VectorIndexError("Embedding dimension must be positive")
        if self._collection is not None:
            if self._dimension != dimension:
                raise VectorIndexError("Embedding dimension changed in this worker")
            return self._collection

        collection = self._existing_collection(create_client=True)
        expected = {
            "mikoni_embedding_model": self.config.model_name,
            "mikoni_metadata_version": self.config.metadata_version,
            "mikoni_embedding_dimension": dimension,
            "hnsw:space": "cosine",
        }
        if collection is None:
            try:
                collection = self._get_client().create_collection(
                    name=self.config.collection_name,
                    metadata=expected,
                )
            except Exception as error:
                raise VectorIndexError(
                    f"Could not create the Mikoni Knowledge collection "
                    f"({type(error).__name__})"
                ) from error
        else:
            self._validate_collection_metadata(collection, dimension=dimension)
        self._collection = collection
        self._dimension = dimension
        return collection

    def existing_collection(self) -> Any | None:
        """Inspect an existing collection without creating one."""
        collection = self._existing_collection()
        if collection is not None:
            self._validate_collection_metadata(collection)
        return collection

    def _validate_collection_metadata(
        self,
        collection: Any,
        *,
        dimension: int | None = None,
    ) -> None:
        metadata = collection.metadata or {}
        expected = {
            "mikoni_embedding_model": self.config.model_name,
            "mikoni_metadata_version": self.config.metadata_version,
            "hnsw:space": "cosine",
        }
        actual_dimension = metadata.get("mikoni_embedding_dimension")
        if dimension is not None:
            expected["mikoni_embedding_dimension"] = dimension
        incompatible = any(
            metadata.get(key) != value for key, value in expected.items()
        ) or (
            dimension is None
            and (type(actual_dimension) is not int or actual_dimension < 1)
        )
        if incompatible:
            raise VectorIndexError(
                "Existing knowledge collection has incompatible model/index "
                "metadata; preserve it and configure a separately versioned "
                "collection before rebuilding"
            )

    def upsert(
        self,
        records: Sequence[dict[str, Any]],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(records) != len(embeddings):
            raise VectorIndexError("Embedding count does not match chunk count")
        if not records:
            return
        dimension = _validate_embeddings(embeddings)
        collection = self.ensure_collection(dimension)
        try:
            collection.upsert(
                ids=[record["chunk"].chunk_id for record in records],
                documents=[record["chunk"].text for record in records],
                embeddings=[list(vector) for vector in embeddings],
                metadatas=[
                    _chroma_metadata(record, self.config.metadata_version)
                    for record in records
                ],
            )
        except VectorIndexError:
            raise
        except Exception as error:
            raise VectorIndexError(
                f"ChromaDB upsert failed ({type(error).__name__})"
            ) from error

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        collection = self.existing_collection()
        if collection is None:
            return
        try:
            collection.delete(ids=list(dict.fromkeys(chunk_ids)))
        except Exception as error:
            raise VectorIndexError(
                f"ChromaDB delete failed ({type(error).__name__})"
            ) from error

    def search(
        self,
        query_text: str,
        *,
        provider: EmbeddingProvider | None = None,
        limit: int = 20,
    ) -> list[VectorResult]:
        """Return low-level semantic candidates without reranking or context assembly."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if not query_text.strip():
            return []
        collection = self.existing_collection()
        if collection is None:
            return []
        try:
            if collection.count() == 0:
                return []
        except Exception as error:
            raise VectorIndexError(
                f"Could not inspect ChromaDB collection ({type(error).__name__})"
            ) from error
        embedding_provider = _make_provider(provider)
        vector = _embed(embedding_provider, [query_text])[0]
        self._validate_collection_metadata(collection, dimension=len(vector))
        try:
            response = collection.query(
                query_embeddings=[list(vector)],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as error:
            raise VectorIndexError(
                f"ChromaDB semantic search failed ({type(error).__name__})"
            ) from error
        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        results: list[VectorResult] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            safe_metadata = metadata or {}
            results.append(
                VectorResult(
                    chunk_id=str(chunk_id),
                    document_id=str(safe_metadata.get("document_id", "")),
                    text=str(text or ""),
                    metadata=dict(safe_metadata),
                    distance=float(distance),
                )
            )
        return results

    def get_ids(self, *, batch_size: int = 1000) -> list[str]:
        collection = self._existing_collection()
        if collection is None:
            return []
        try:
            total = int(collection.count())
            found: list[str] = []
            for offset in range(0, total, batch_size):
                result = collection.get(
                    limit=batch_size,
                    offset=offset,
                    include=["metadatas"],
                )
                found.extend(str(item) for item in result.get("ids", []))
            return found
        except Exception as error:
            raise VectorIndexError(
                f"Could not read ChromaDB collection ({type(error).__name__})"
            ) from error

    def clear_own_collection(self) -> None:
        """Clear only the explicitly named and metadata-validated collection."""
        collection = self._existing_collection()
        if collection is None:
            return
        self._validate_collection_metadata(collection)
        ids = self.get_ids()
        for offset in range(0, len(ids), DEFAULT_BATCH_SIZE):
            collection.delete(ids=ids[offset : offset + DEFAULT_BATCH_SIZE])
        self._collection = None
        self._dimension = None


def _validate_embeddings(
    embeddings: Sequence[Sequence[float]],
) -> int:
    try:
        empty = not embeddings
    except (TypeError, ValueError) as error:
        raise VectorIndexError("Embedding provider returned invalid vectors") from error
    if empty:
        raise VectorIndexError("Embedding provider returned no vectors")
    try:
        dimension = len(embeddings[0])
    except (TypeError, IndexError) as error:
        raise VectorIndexError("Embedding provider returned an invalid vector") from error
    if dimension < 1:
        raise VectorIndexError("Embedding provider returned an empty vector")
    try:
        for vector in embeddings:
            if len(vector) != dimension:
                raise VectorIndexError("Embedding vectors have inconsistent dimensions")
            if any(not math.isfinite(float(value)) for value in vector):
                raise VectorIndexError("Embedding vector contains a non-finite value")
    except (TypeError, ValueError) as error:
        if isinstance(error, VectorIndexError):
            raise
        raise VectorIndexError("Embedding provider returned invalid numeric values") from error
    return dimension


def _chroma_metadata(
    record: dict[str, Any],
    metadata_version: int = VECTOR_METADATA_VERSION,
) -> dict[str, str | int | float | bool]:
    chunk: Chunk = record["chunk"]
    document_metadata = record["document_metadata"]
    result: dict[str, str | int | float | bool] = {
        "document_id": chunk.document_id,
        "source_type": record["source_type"],
        "relative_path": record["relative_path"],
        "title": record["title"],
        "section_path": chunk.section_path or "",
        "content_hash": chunk.content_hash,
        "metadata_version": metadata_version,
    }
    project_id = document_metadata.get("project_id") or document_metadata.get(
        "scope_id"
    )
    if isinstance(project_id, (str, int, float, bool)):
        result["project_id"] = project_id
    return result


def _make_provider(provider: EmbeddingProvider | None) -> EmbeddingProvider:
    return provider if provider is not None else SentenceTransformerProvider()


def _embed(
    provider: EmbeddingProvider,
    texts: Sequence[str],
) -> Sequence[Sequence[float]]:
    try:
        vectors = provider.embed(texts)
    except VectorIndexError:
        raise
    except Exception as error:
        raise VectorIndexError(
            f"Embedding failed ({type(error).__name__})"
        ) from error
    try:
        result_count = len(vectors)
    except (TypeError, ValueError) as error:
        raise VectorIndexError("Embedding provider returned invalid vectors") from error
    if result_count != len(texts):
        raise VectorIndexError("Embedding provider returned an unexpected vector count")
    _validate_embeddings(vectors)
    return vectors


def _finish_job(
    repository: MemoryRepository,
    job: IndexJob,
    *,
    succeeded: bool,
    retry_base_seconds: float,
) -> str:
    if succeeded:
        repository.complete_index_job(job.job_id)
        return "completed"
    delay = min(retry_base_seconds * (2 ** max(job.attempts - 1, 0)), 300.0)
    updated = repository.schedule_index_job_retry(
        job.job_id,
        error_summary="Vector index operation failed; see worker diagnostics",
        delay_seconds=delay,
    )
    return updated.status


def process_pending_jobs(
    repository: MemoryRepository,
    store: ChromaVectorStore,
    *,
    provider: EmbeddingProvider | None = None,
    limit: int = 50,
    batch_size: int = DEFAULT_BATCH_SIZE,
    retry_base_seconds: float = 5.0,
) -> WorkerResult:
    """Process leased chunk jobs against current SQLite state, idempotently."""
    if limit < 1 or limit > MAX_JOB_BATCH:
        raise ValueError("limit is outside supported bounds")
    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise ValueError("batch_size is outside supported bounds")
    if retry_base_seconds < 0:
        raise ValueError("retry_base_seconds must be non-negative")
    jobs = repository.claim_index_jobs(
        limit=limit,
        lease_seconds=JOB_LEASE_SECONDS,
        object_type="chunk",
    )
    if not jobs:
        return WorkerResult(0, 0, 0, 0, 0)

    ids = list(dict.fromkeys(job.object_id for job in jobs))
    records = repository.get_indexable_chunks(ids)
    records_by_id = {record["chunk"].chunk_id: record for record in records}
    jobs_by_id: dict[str, list[IndexJob]] = {}
    for job in jobs:
        jobs_by_id.setdefault(job.object_id, []).append(job)

    indexed_count = deleted_count = retried_count = failed_count = 0
    active_records = list(records_by_id.values())
    provider_instance: EmbeddingProvider | None = None
    vector_failure_ids: set[str] = set()
    if active_records:
        try:
            store.existing_collection()
            provider_instance = _make_provider(provider)
            for start in range(0, len(active_records), batch_size):
                batch = active_records[start : start + batch_size]
                vectors = _embed(
                    provider_instance,
                    [record["chunk"].text for record in batch],
                )
                store.upsert(batch, vectors)
        except VectorIndexError as error:
            print(f"Vector batch failed: {error}", file=sys.stderr)
            vector_failure_ids.update(records_by_id)

    delete_ids = [chunk_id for chunk_id in ids if chunk_id not in records_by_id]
    delete_succeeded = not delete_ids
    if delete_ids:
        try:
            store.delete(delete_ids)
            delete_succeeded = True
        except VectorIndexError as error:
            print(f"Vector delete failed: {error}", file=sys.stderr)

    for chunk_id, chunk_jobs in jobs_by_id.items():
        succeeded = (
            chunk_id not in vector_failure_ids
            if chunk_id in records_by_id
            else delete_succeeded
        )
        for job in chunk_jobs:
            try:
                outcome = _finish_job(
                    repository,
                    job,
                    succeeded=succeeded,
                    retry_base_seconds=retry_base_seconds,
                )
            except RepositoryError as error:
                print(
                    f"Could not update vector job state ({type(error).__name__})",
                    file=sys.stderr,
                )
                failed_count += 1
                continue
            if outcome == "completed":
                if chunk_id in records_by_id:
                    indexed_count += 1
                else:
                    deleted_count += 1
            elif outcome == "failed":
                failed_count += 1
            else:
                retried_count += 1

    return WorkerResult(
        claimed=len(jobs),
        indexed=indexed_count,
        deleted=deleted_count,
        retried=retried_count,
        failed=failed_count,
    )


def rebuild_vector_index(
    repository: MemoryRepository,
    store: ChromaVectorStore,
    *,
    provider: EmbeddingProvider | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Explicitly rebuild this collection from the SQLite source of truth."""
    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise ValueError("batch_size is outside supported bounds")
    records = repository.get_indexable_chunks()
    if not records:
        collection = store.existing_collection()
        if collection is not None:
            metadata = collection.metadata or {}
            if (
                metadata.get("mikoni_embedding_model") != store.config.model_name
                or metadata.get("mikoni_metadata_version")
                != store.config.metadata_version
            ):
                raise VectorIndexError(
                    "Existing collection metadata is incompatible; refusing rebuild"
                )
            store.clear_own_collection()
        return 0

    store.existing_collection()
    embedding_provider = _make_provider(provider)
    first_batch = records[:batch_size]
    first_vectors = _embed(
        embedding_provider,
        [record["chunk"].text for record in first_batch],
    )
    dimension = _validate_embeddings(first_vectors)
    store.ensure_collection(dimension)
    store.clear_own_collection()
    store.ensure_collection(dimension)
    indexed = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        vectors = (
            first_vectors
            if start == 0
            else _embed(
                embedding_provider,
                [record["chunk"].text for record in batch],
            )
        )
        if _validate_embeddings(vectors) != dimension:
            raise VectorIndexError(
                "Embedding dimension changed during full collection rebuild"
            )
        store.upsert(batch, vectors)
        indexed += len(batch)
    return indexed


def reconcile_vector_index(
    repository: MemoryRepository,
    store: ChromaVectorStore,
) -> ReconciliationResult:
    """Compare IDs and indexed metadata without modifying either store."""
    sqlite_records = repository.get_indexable_chunks()
    sqlite_by_id = {
        record["chunk"].chunk_id: record for record in sqlite_records
    }
    collection = store.existing_collection()
    if collection is None:
        return ReconciliationResult(
            len(sqlite_by_id), 0, len(sqlite_by_id), 0, 0
        )
    vector_ids = set(store.get_ids())
    sqlite_ids = set(sqlite_by_id)
    missing = sqlite_ids - vector_ids
    stale = vector_ids - sqlite_ids
    mismatches = 0
    common = sorted(sqlite_ids & vector_ids)
    for start in range(0, len(common), DEFAULT_BATCH_SIZE):
        batch_ids = common[start : start + DEFAULT_BATCH_SIZE]
        try:
            result = collection.get(ids=batch_ids, include=["metadatas"])
        except Exception as error:
            raise VectorIndexError(
                f"Could not compare ChromaDB metadata ({type(error).__name__})"
            ) from error
        metadata_by_id = dict(
            zip(result.get("ids", []), result.get("metadatas", []))
        )
        for chunk_id in batch_ids:
            actual = metadata_by_id.get(chunk_id) or {}
            expected = _chroma_metadata(
                sqlite_by_id[chunk_id], store.config.metadata_version
            )
            if any(actual.get(key) != value for key, value in expected.items()):
                mismatches += 1
    return ReconciliationResult(
        len(sqlite_ids), len(vector_ids), len(missing), len(stale), mismatches
    )


def _require_initialized_repository(repository: MemoryRepository) -> None:
    if not repository.database_path.is_file():
        raise RepositoryError(
            "Mikoni knowledge SQLite database is not initialized; run an explicit "
            "Obsidian --scan before maintaining search indexes"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--migrate", action="store_true")
    modes.add_argument("--fts-search", metavar="QUERY")
    modes.add_argument("--process-queue", action="store_true")
    modes.add_argument("--rebuild-vectors", action="store_true")
    modes.add_argument("--check-vectors", action="store_true")
    modes.add_argument("--status", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args(argv)

    try:
        config = load_vector_config()
        repository = MemoryRepository(config.data_dir)
        if args.check:
            if not fts5_runtime_available():
                raise RepositoryError(
                    "SQLite FTS5 support is unavailable; use a Python/SQLite "
                    "build compiled with ENABLE_FTS5"
                )
            missing_modules = [
                module
                for module in ("chromadb", "sentence_transformers")
                if importlib.util.find_spec(module) is None
            ]
            if missing_modules:
                raise VectorIndexError(
                    "Missing required search-index packages: "
                    + ", ".join(missing_modules)
                )
            existing_store = ChromaVectorStore(config)
            existing_collection = existing_store.existing_collection()
            collection_state = (
                "existing-compatible"
                if existing_collection is not None
                else "not-created"
            )
            if repository.database_path.is_file():
                repository.fts5_available()
                counts = repository.index_counts()
                print(
                    "FTS5 available; "
                    f"documents={counts['documents']}, chunks={counts['chunks']}; "
                    f"vector_directory={config.vector_dir}; "
                    f"collection={config.collection_name} ({collection_state}); "
                    f"model={config.model_name}"
                )
            else:
                print(
                    "FTS5 available in this SQLite build; knowledge "
                    f"database is not initialized; vector_directory={config.vector_dir}; "
                    f"collection={config.collection_name} ({collection_state}); "
                    f"model={config.model_name}"
                )
            return 0

        _require_initialized_repository(repository)
        if args.migrate:
            path = repository.initialize()
            print(
                f"database_migrated=true schema_version={repository.schema_version()} "
                f"path={path}"
            )
            return 0
        version = repository.schema_version()
        if version != SCHEMA_VERSION:
            raise RepositoryError(
                f"Search indexes require SQLite schema version {SCHEMA_VERSION}; "
                "run mikoni_vector_index.py --migrate first"
            )
        if args.fts_search is not None:
            repository.fts5_available()
            results = repository.search_fts5(args.fts_search, limit=args.limit)
            for item in results:
                print(
                    f"chunk_id={item.chunk_id} document_id={item.document_id} "
                    f"source={item.source_type}:{item.relative_path} "
                    f"section={item.section_path or ''} rank={item.rank:.6f}"
                )
            print(f"results={len(results)}")
            return 0
        if args.status:
            counts = repository.index_counts()
            queued = len(repository.get_pending_index_jobs(limit=100000))
            print(
                f"schema_version={repository.schema_version()} "
                f"documents={counts['documents']} chunks={counts['chunks']} "
                f"queued_jobs={queued} vector_directory={config.vector_dir}"
            )
            return 0

        store = ChromaVectorStore(config)
        if args.process_queue:
            result = process_pending_jobs(
                repository,
                store,
                limit=args.limit,
                batch_size=args.batch_size,
            )
            print(
                f"claimed={result.claimed} indexed={result.indexed} "
                f"deleted={result.deleted} retried={result.retried} "
                f"failed={result.failed}"
            )
            return 1 if result.failed else 0
        if args.rebuild_vectors:
            count = rebuild_vector_index(
                repository, store, batch_size=args.batch_size
            )
            print(f"rebuilt_chunks={count}")
            return 0
        if args.check_vectors:
            result = reconcile_vector_index(repository, store)
            print(
                f"sqlite_chunks={result.sqlite_chunks} "
                f"chroma_chunks={result.chroma_chunks} "
                f"missing_from_chroma={result.missing_from_chroma} "
                f"stale_in_chroma={result.stale_in_chroma} "
                f"metadata_mismatches={result.metadata_mismatches}"
            )
            return 1 if (
                result.missing_from_chroma
                or result.stale_in_chroma
                or result.metadata_mismatches
            ) else 0
    except (RepositoryError, DataPathError, VectorIndexError, OSError, ValueError) as error:
        print(f"Search index maintenance failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
