from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import chromadb

from mikoni_sqlite import (
    APPLICATION_ID,
    SCHEMA_VERSION,
    Chunk,
    MemoryRepository,
    _SCHEMA_V1,
    _SCHEMA_V2,
    fts5_runtime_available,
)
from mikoni_vector_index import (
    ChromaVectorStore,
    VectorIndexConfig,
    VectorIndexError,
    load_vector_config,
    process_pending_jobs,
    rebuild_vector_index,
    reconcile_vector_index,
    main as vector_index_main,
)


class FakeEmbeddingProvider:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("synthetic embedding failure")
        output = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            output.append([float(digest[index]) / 255.0 for index in range(4)])
        return output


class SearchIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.data_dir = root / "data"
        self.repository = MemoryRepository(self.data_dir)
        self.repository.initialize()
        self.config = load_vector_config(
            self.data_dir,
            repository_root=root / "source",
        )
        self.client = chromadb.EphemeralClient(
            settings=chromadb.Settings(
                allow_reset=True,
                anonymized_telemetry=False,
            )
        )
        self.client.reset()
        self.store = ChromaVectorStore(self.config, client=self.client)
        self.provider = FakeEmbeddingProvider()

    def add_chunk(
        self,
        chunk_id: str = "chunk-1",
        *,
        text: str = "Обсидиан хранит заметки",
        title: str = "Knowledge",
        section_path: str | None = "Раздел",
        document_id: str = "doc-1",
        relative_path: str = "Notes/knowledge.md",
        metadata: dict | None = None,
    ) -> Chunk:
        self.repository.upsert_document(
            document_id=document_id,
            source_type="obsidian",
            relative_path=relative_path,
            title=title,
            status="indexed",
            metadata=metadata or {},
        )
        chunk = Chunk(
            chunk_id,
            document_id,
            0,
            section_path,
            text,
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            None,
            {},
        )
        self.repository.add_chunks(document_id, [chunk])
        return chunk

    def test_schema_v3_fts_is_available_and_existing_chunks_are_indexed(self) -> None:
        self.add_chunk()
        self.assertEqual(self.repository.schema_version(), SCHEMA_VERSION)
        self.assertTrue(fts5_runtime_available())
        self.assertTrue(self.repository.fts5_available())
        results = self.repository.search_fts5("Обсидиан заметки")
        self.assertEqual([item.chunk_id for item in results], ["chunk-1"])
        self.assertEqual(results[0].relative_path, "Notes/knowledge.md")

    def test_fts_search_supports_russian_english_and_technical_terms(self) -> None:
        self.add_chunk(text="Настройка ChromaDB для RGB-LED и CUDA")
        results = self.repository.search_fts5("chromadb RGB-LED CUDA")
        self.assertEqual([item.chunk_id for item in results], ["chunk-1"])
        self.assertTrue(self.repository.search_fts5("Настройка"))

    def test_fts_never_treats_user_input_as_operators(self) -> None:
        self.add_chunk(text='literal "OR" parentheses (FTS5)')
        self.assertEqual(
            [item.chunk_id for item in self.repository.search_fts5('" OR ) (')],
            ["chunk-1"],
        )
        self.assertEqual(
            [item.chunk_id for item in self.repository.search_fts5("literal")],
            ["chunk-1"],
        )

    def test_empty_punctuation_and_short_queries_are_safe(self) -> None:
        self.add_chunk(text="A")
        self.assertEqual(self.repository.search_fts5(""), [])
        self.assertEqual(self.repository.search_fts5(" -- !! "), [])
        self.assertEqual(len(self.repository.search_fts5("A")), 1)

    def test_fts_updates_and_deletes_with_chunk_mutations(self) -> None:
        self.add_chunk(text="old volcano engine")
        self.assertTrue(self.repository.search_fts5("volcano"))
        replacement = Chunk(
            "chunk-2", "doc-1", 0, "Changed", "new basalt engine", "hash2", None, {}
        )
        self.repository.replace_chunks("doc-1", [replacement])
        self.assertEqual(self.repository.search_fts5("volcano"), [])
        self.assertEqual(
            [item.chunk_id for item in self.repository.search_fts5("basalt")],
            ["chunk-2"],
        )
        self.repository.replace_chunks("doc-1", [])
        self.assertEqual(self.repository.search_fts5("basalt"), [])

    def test_add_chunks_updates_indexable_metadata_without_duplicate_chunk(self) -> None:
        original = self.add_chunk()
        updated = Chunk(
            original.chunk_id,
            original.document_id,
            original.position,
            "New Section",
            original.text,
            original.content_hash,
            original.token_count,
            {"revision": 2},
        )
        self.repository.add_chunks("doc-1", [updated])
        result = self.repository.search_fts5("New")
        self.assertEqual([item.chunk_id for item in result], ["chunk-1"])
        saved = self.repository.get_chunks("doc-1")[0]
        self.assertEqual(saved.section_path, "New Section")
        self.assertEqual(saved.metadata, {"revision": 2})
        self.assertEqual(
            {
                job.operation
                for job in self.repository.get_pending_index_jobs(
                    object_type="chunk"
                )
            },
            {"add", "update"},
        )

    def test_document_title_and_status_updates_refresh_fts(self) -> None:
        self.add_chunk(text="distinctive content", title="Original")
        self.assertTrue(self.repository.search_fts5("Original"))
        self.repository.upsert_document(
            document_id="doc-1",
            source_type="obsidian",
            relative_path="Notes/knowledge.md",
            title="Renamed",
            status="indexed",
        )
        self.assertTrue(any(
            job.object_id == "chunk-1" and job.operation == "update"
            for job in self.repository.get_pending_index_jobs(object_type="chunk")
        ))
        self.assertEqual(self.repository.search_fts5("Original"), [])
        self.assertTrue(self.repository.search_fts5("Renamed"))
        self.repository.upsert_document(
            document_id="doc-1",
            source_type="obsidian",
            relative_path="Notes/knowledge.md",
            title="Renamed",
            status="pending",
        )
        self.assertEqual(self.repository.search_fts5("distinctive"), [])

    def test_fts_rebuild_recreates_current_index(self) -> None:
        self.add_chunk(text="rebuild marker")
        with self.repository._transaction() as connection:
            connection.execute("DELETE FROM chunk_fts")
        self.assertEqual(self.repository.search_fts5("marker"), [])
        self.assertEqual(self.repository.rebuild_fts5(), 1)
        self.assertTrue(self.repository.search_fts5("marker"))

    def test_failed_chunk_replacement_rolls_back_fts_and_queue_changes(self) -> None:
        self.add_chunk(text="preserved indexed term")
        before = len(self.repository.get_pending_index_jobs(object_type="chunk"))
        invalid = [
            Chunk("new-1", "doc-1", 0, None, "replacement one", "h1", None, {}),
            Chunk("new-2", "doc-1", 0, None, "replacement two", "h2", None, {}),
        ]
        with self.assertRaises(sqlite3.IntegrityError):
            self.repository.replace_chunks("doc-1", invalid)
        self.assertTrue(self.repository.search_fts5("preserved"))
        self.assertEqual(
            len(self.repository.get_pending_index_jobs(object_type="chunk")),
            before,
        )

    def test_existing_v2_database_migrates_additively_and_indexes_old_chunks(self) -> None:
        path = self.data_dir / "legacy_v2.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        try:
            connection.executescript(
                "BEGIN IMMEDIATE;\n"
                + _SCHEMA_V1
                + f"\nPRAGMA application_id = {APPLICATION_ID};"
                + "\nPRAGMA user_version = 1;\nCOMMIT;"
            )
            connection.executescript(
                "BEGIN IMMEDIATE;\n"
                + _SCHEMA_V2
                + "\nPRAGMA user_version = 2;\nCOMMIT;"
            )
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, source_type, relative_path, title, status,
                    metadata_json, created_at, updated_at
                ) VALUES ('old-doc', 'obsidian', 'Notes/old.md', 'Legacy Title',
                          'indexed', '{}', 'now', 'now')
                """
            )
            connection.execute(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, position, text, content_hash,
                    metadata_json, updated_at
                ) VALUES ('old-chunk', 'old-doc', 0, 'migration phrase',
                          'old-hash', '{}', 'now')
                """
            )
            connection.commit()
        finally:
            connection.close()
        old_repository = MemoryRepository(self.data_dir, database_name=path.name)
        old_repository.initialize()
        self.assertEqual(old_repository.schema_version(), SCHEMA_VERSION)
        self.assertEqual(
            [item.chunk_id for item in old_repository.search_fts5("migration")],
            ["old-chunk"],
        )
        self.assertTrue(
            old_repository.get_pending_index_jobs(object_type="chunk")
        )
        with old_repository._connection() as migrated:
            tables = {
                row["name"]
                for row in migrated.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertIn("legacy_import_records", tables)

    def test_chunk_changes_atomically_enqueue_vector_jobs(self) -> None:
        self.add_chunk()
        self.repository.add_index_job(
            job_id="legacy-fact-job",
            object_type="fact",
            object_id="unreviewed-fact",
            operation="add",
        )
        jobs = self.repository.get_pending_index_jobs(object_type="chunk")
        self.assertEqual([(job.object_id, job.operation) for job in jobs], [
            ("chunk-1", "add")
        ])
        self.repository.replace_chunks(
            "doc-1",
            [Chunk("chunk-2", "doc-1", 0, None, "updated", "h2", None, {})],
        )
        jobs = self.repository.get_pending_index_jobs(object_type="chunk", limit=10)
        self.assertEqual(
            {(job.object_id, job.operation) for job in jobs},
            {("chunk-1", "add"), ("chunk-1", "delete"), ("chunk-2", "add")},
        )
        fact_job = self.repository.get_index_job("legacy-fact-job")
        self.assertEqual(fact_job.status, "queued")
        self.assertEqual(
            process_pending_jobs(
                self.repository, self.store, provider=self.provider
            ).claimed,
            3,
        )

    def test_worker_upserts_stable_ids_and_is_idempotent(self) -> None:
        self.add_chunk(metadata={"project_id": "mikoni"})
        result = process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        self.assertEqual((result.indexed, result.failed), (1, 0))
        collection = self.store.existing_collection()
        self.assertEqual(collection.get(include=["metadatas"])["ids"], ["chunk-1"])
        metadata = collection.get(ids=["chunk-1"], include=["metadatas"])["metadatas"][0]
        self.assertEqual(metadata["project_id"], "mikoni")
        self.assertEqual(metadata["source_type"], "obsidian")
        self.assertEqual(metadata["relative_path"], "Notes/knowledge.md")
        self.assertEqual(process_pending_jobs(
            self.repository, self.store, provider=self.provider
        ).claimed, 0)

    def test_semantic_search_returns_stable_ids_metadata_and_distance(self) -> None:
        self.add_chunk()
        process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        results = self.store.search(
            "query with alternate wording",
            provider=self.provider,
            limit=1,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "chunk-1")
        self.assertEqual(results[0].document_id, "doc-1")
        self.assertEqual(results[0].text, "Обсидиан хранит заметки")
        self.assertEqual(results[0].metadata["relative_path"], "Notes/knowledge.md")
        self.assertGreaterEqual(results[0].distance, 0)

    def test_semantic_search_on_missing_collection_does_not_create_it(self) -> None:
        self.assertEqual(self.store.search("anything", provider=self.provider), [])
        self.assertIsNone(self.store.existing_collection())

    def test_production_persistent_client_works_in_isolated_subprocess(self) -> None:
        data_dir = Path(self.temporary.name) / "persistent-data"
        code = """
import sys
from pathlib import Path
from types import SimpleNamespace
from mikoni_vector_index import ChromaVectorStore, load_vector_config

class Provider:
    def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

data_dir = Path(sys.argv[1])
config = load_vector_config(data_dir, repository_root=data_dir.parent / "src")
store = ChromaVectorStore(config)
chunk = SimpleNamespace(
    chunk_id="persistent-chunk",
    document_id="persistent-document",
    text="isolated persistent vector",
    section_path="Test",
    content_hash="test-hash",
)
record = {
    "chunk": chunk,
    "document_metadata": {},
    "source_type": "obsidian",
    "relative_path": "Notes/test.md",
    "title": "Test",
}
store.upsert([record], [[1.0, 0.0, 0.0, 0.0]])
results = store.search("query", provider=Provider(), limit=1)
assert results[0].chunk_id == "persistent-chunk"
print("persistent_index_ok")
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(data_dir)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("persistent_index_ok", result.stdout)

    def test_worker_updates_current_vector_and_deletes_removed_chunk(self) -> None:
        self.add_chunk(text="original indexed contents")
        process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        replacement = Chunk(
            "chunk-1",
            "doc-1",
            0,
            "Updated section",
            "replacement indexed contents",
            "updated-hash",
            None,
            {"revision": 2},
        )
        self.repository.replace_chunks("doc-1", [replacement])
        process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        collection = self.store.existing_collection()
        current = collection.get(ids=["chunk-1"], include=["documents", "metadatas"])
        self.assertEqual(current["documents"], ["replacement indexed contents"])
        self.assertEqual(current["metadatas"][0]["section_path"], "Updated section")
        self.repository.replace_chunks("doc-1", [])
        process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        self.assertEqual(self.store.get_ids(), [])

    def test_document_metadata_changes_refresh_vector_metadata(self) -> None:
        self.add_chunk(metadata={"project_id": "old-project"})
        process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        self.repository.upsert_document(
            document_id="doc-1",
            source_type="obsidian",
            relative_path="Notes/knowledge.md",
            title="Knowledge",
            status="indexed",
            metadata={"project_id": "new-project"},
        )
        jobs = self.repository.get_pending_index_jobs(object_type="chunk")
        self.assertEqual(len(jobs), 1)
        result = process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        self.assertEqual(result.indexed, 1)
        metadata = self.store.existing_collection().get(
            ids=["chunk-1"], include=["metadatas"]
        )["metadatas"][0]
        self.assertEqual(metadata["project_id"], "new-project")

    def test_worker_failure_retries_without_logging_chunk_text(self) -> None:
        secret_text = "private unique text"
        self.add_chunk(text=secret_text)
        failed_provider = FakeEmbeddingProvider(fail=True)
        output = io.StringIO()
        with redirect_stderr(output):
            first = process_pending_jobs(
                self.repository,
                self.store,
                provider=failed_provider,
                retry_base_seconds=0,
            )
        self.assertNotIn(secret_text, output.getvalue())
        self.assertEqual(first.retried, 1)
        self.assertEqual(
            self.repository.get_pending_index_jobs(object_type="chunk")[0].attempts,
            1,
        )
        second = process_pending_jobs(
            self.repository,
            self.store,
            provider=self.provider,
            retry_base_seconds=0,
        )
        self.assertEqual(second.indexed, 1)

    def test_stale_add_job_does_not_resurrect_deleted_chunk(self) -> None:
        self.add_chunk()
        self.repository.replace_chunks("doc-1", [])
        result = process_pending_jobs(
            self.repository, self.store, provider=self.provider
        )
        self.assertEqual(result.deleted, 2)
        self.assertEqual(self.store.get_ids(), [])

    def test_dimension_validation_rejects_inconsistent_vectors(self) -> None:
        self.add_chunk()
        self.add_chunk(
            "chunk-2",
            text="second embedding",
            document_id="doc-2",
            relative_path="Notes/second.md",
        )

        class BadProvider:
            def embed(self, texts):
                return [[0.1] * (index + 2) for index in range(len(texts))]

        result = process_pending_jobs(
            self.repository, self.store, provider=BadProvider()
        )
        self.assertEqual(result.retried, 2)

    def test_collection_metadata_rejects_model_mismatch(self) -> None:
        self.add_chunk()
        process_pending_jobs(self.repository, self.store, provider=self.provider)
        wrong_config = VectorIndexConfig(
            self.config.data_dir,
            self.config.vector_dir,
            model_name="different-embedding-space",
        )
        wrong_store = ChromaVectorStore(wrong_config, client=self.client)
        with self.assertRaisesRegex(VectorIndexError, "incompatible"):
            wrong_store.ensure_collection(4)

    def test_existing_collection_dimension_mismatch_is_not_mixed(self) -> None:
        self.add_chunk()
        self.store.ensure_collection(3)
        result = process_pending_jobs(
            self.repository,
            self.store,
            provider=self.provider,
            retry_base_seconds=0,
        )
        self.assertEqual(result.retried, 1)
        self.assertEqual(self.store.existing_collection().count(), 0)

    def test_explicit_rebuild_matches_sqlite_and_removes_stale_vectors(self) -> None:
        self.add_chunk(text="first item")
        self.add_chunk(
            "chunk-2",
            text="second item",
            document_id="doc-2",
            relative_path="Notes/second.md",
        )
        self.store.ensure_collection(4).upsert(
            ids=["stale"], documents=["obsolete"], embeddings=[[0.1] * 4],
            metadatas=[{"mikoni_embedding_model": self.config.model_name,
                       "mikoni_metadata_version": 1}],
        )
        count = rebuild_vector_index(
            self.repository, self.store, provider=self.provider, batch_size=1
        )
        self.assertEqual(count, 2)
        self.assertEqual(set(self.store.get_ids()), {"chunk-1", "chunk-2"})
        reconciliation = reconcile_vector_index(self.repository, self.store)
        self.assertEqual(
            (
                reconciliation.sqlite_chunks,
                reconciliation.chroma_chunks,
                reconciliation.missing_from_chroma,
                reconciliation.stale_in_chroma,
                reconciliation.metadata_mismatches,
            ),
            (2, 2, 0, 0, 0),
        )
        self.assertEqual(len(self.provider.calls), 2)

    def test_reconciliation_reports_differences_without_modifying_chroma(self) -> None:
        self.add_chunk(text="current source record")
        collection = self.store.ensure_collection(4)
        collection.upsert(
            ids=["stale-vector"],
            documents=["stale text"],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            metadatas=[{
                "document_id": "stale-doc",
                "source_type": "obsidian",
                "relative_path": "Notes/stale.md",
                "title": "Stale",
                "section_path": "",
                "content_hash": "stale",
                "metadata_version": 1,
            }],
        )
        ids_before = sorted(self.store.get_ids())
        result = reconcile_vector_index(self.repository, self.store)
        self.assertEqual(
            (
                result.sqlite_chunks,
                result.chroma_chunks,
                result.missing_from_chroma,
                result.stale_in_chroma,
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(sorted(self.store.get_ids()), ids_before)

    def test_config_uses_location_separate_from_legacy_vector_store(self) -> None:
        config = load_vector_config(
            self.data_dir,
            repository_root=Path(self.temporary.name) / "source",
        )
        self.assertEqual(config.vector_dir.name, "chroma_knowledge")
        self.assertNotEqual(config.vector_dir.name, ".chroma_db")
        default_config = load_vector_config(self.data_dir)
        legacy_path = Path(__file__).resolve().parents[1] / ".chroma_db"
        self.assertNotEqual(default_config.vector_dir, legacy_path.resolve())

    def test_check_cli_does_not_create_database_or_chroma_directory(self) -> None:
        root = Path(self.temporary.name) / "check-only-data"
        stdout = io.StringIO()
        with patch.dict(os.environ, {"MIKONI_DATA_DIR": str(root)}):
            with redirect_stdout(stdout):
                exit_code = vector_index_main(["--check"])
        self.assertEqual(exit_code, 0)
        self.assertIn("FTS5 available", stdout.getvalue())
        self.assertFalse((root / "mikoni_knowledge.sqlite3").exists())
        self.assertFalse((root / "chroma_knowledge").exists())

    def test_rebuild_does_not_clear_collection_with_wrong_model(self) -> None:
        self.add_chunk()
        process_pending_jobs(self.repository, self.store, provider=self.provider)
        wrong_config = VectorIndexConfig(
            self.config.data_dir,
            self.config.vector_dir,
            model_name="new-model",
        )
        with self.assertRaises(VectorIndexError):
            rebuild_vector_index(
                self.repository,
                ChromaVectorStore(wrong_config, client=self.client),
                provider=self.provider,
            )
        self.assertEqual(self.store.get_ids(), ["chunk-1"])


if __name__ == "__main__":
    unittest.main()
