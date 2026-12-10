from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from mikoni_paths import DataDirectoryError, get_data_dir
from mikoni_sqlite import (
    APPLICATION_ID,
    Chunk,
    DataPathError,
    MemoryRepository,
    MissingRecordError,
    RecordConflictError,
    RepositoryError,
    SCHEMA_VERSION,
    SchemaError,
)


@contextmanager
def opened_sqlite(path: Path):
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


class MemoryRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.repo = MemoryRepository(self.root / "data")
        self.database_path = self.repo.initialize()

    def create_document(self, document_id: str = "doc-1"):
        return self.repo.upsert_document(
            document_id=document_id,
            source_type="obsidian",
            relative_path="Notes/topic.md",
            title="Topic",
            content_hash="hash-1",
            metadata={"tags": ["test"]},
        )

    def create_fact(self, memory_id: str = "fact-1"):
        return self.repo.add_memory_fact(
            memory_id=memory_id,
            text="Mikoni is a local assistant",
            fact_type="project_knowledge",
            subject="Mikoni",
            relation="is",
            value="local assistant",
            source_type="conversation",
            source_event_id="event-1",
            confidence=0.9,
            metadata={"extractor": "test"},
        )

    def test_initializes_empty_database_and_sets_version(self) -> None:
        self.assertTrue(self.database_path.exists())
        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)
        with opened_sqlite(self.database_path) as connection:
            self.assertEqual(connection.execute("PRAGMA application_id").fetchone()[0], APPLICATION_ID)
            names = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        self.assertTrue(
            {"documents", "chunks", "entities", "memory_facts", "memory_links", "index_jobs"}
            .issubset(names)
        )

    def test_reinitialization_preserves_records(self) -> None:
        self.create_document()
        self.assertEqual(self.repo.initialize(), self.database_path)
        self.assertEqual(self.repo.get_document("doc-1").title, "Topic")

    def test_reinitialization_does_not_duplicate_migration_objects(self) -> None:
        self.create_document()
        self.create_fact()
        self.assertEqual(self.repo.initialize(), self.database_path)
        self.assertEqual(self.repo.initialize(), self.database_path)
        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)
        self.assertEqual(self.repo.get_document("doc-1").title, "Topic")
        self.assertEqual(self.repo.get_memory_fact("fact-1").value, "local assistant")

    def test_v3_to_v4_migration_rolls_back_on_failure(self) -> None:
        with opened_sqlite(self.database_path) as connection:
            connection.execute("DROP TABLE memory_write_ops")
            connection.execute("PRAGMA user_version = 3")
        invalid_v4 = (
            "CREATE TABLE rollback_marker (id INTEGER PRIMARY KEY);\n"
            "INSERT INTO missing_table VALUES (1);"
        )
        with patch("mikoni_sqlite._SCHEMA_V4", invalid_v4):
            with self.assertRaises(RepositoryError):
                self.repo.initialize()
        with opened_sqlite(self.database_path) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 3)
            marker = connection.execute(
                "SELECT name FROM sqlite_master WHERE name='rollback_marker'"
            ).fetchone()
        self.assertIsNone(marker)

    def test_unknown_unversioned_database_is_not_overwritten(self) -> None:
        path = self.root / "unknown" / "mikoni_knowledge.sqlite3"
        path.parent.mkdir()
        with opened_sqlite(path) as connection:
            connection.execute("CREATE TABLE keep_me (value TEXT)")
            connection.execute("INSERT INTO keep_me VALUES ('preserve')")
        with self.assertRaises(SchemaError):
            MemoryRepository(path.parent).initialize()
        with opened_sqlite(path) as connection:
            self.assertEqual(
                connection.execute("SELECT value FROM keep_me").fetchone()[0],
                "preserve",
            )

    def test_newer_schema_is_refused_without_changes(self) -> None:
        path = self.database_path
        with opened_sqlite(path) as connection:
            connection.execute("PRAGMA user_version = 99")
            connection.execute("CREATE TABLE future_data (value TEXT)")
        with self.assertRaises(SchemaError):
            self.repo.initialize()
        with opened_sqlite(path) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 99)
            self.assertIsNotNone(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='future_data'"
                ).fetchone()
            )

    def test_current_version_with_wrong_application_id_is_refused(self) -> None:
        with opened_sqlite(self.database_path) as connection:
            connection.execute("PRAGMA application_id = 123")
        with self.assertRaises(SchemaError):
            self.repo.initialize()

    def test_document_crud_and_identity_constraints(self) -> None:
        document = self.create_document()
        self.assertEqual(document.metadata, {"tags": ["test"]})
        self.assertEqual(
            self.repo.get_document_by_path("obsidian", "Notes\\topic.md").document_id,
            "doc-1",
        )
        updated = self.repo.upsert_document(
            document_id="doc-1",
            source_type="obsidian",
            relative_path="Notes/topic.md",
            title="Updated",
            status="indexed",
            indexed_at="2026-10-11T00:00:00+00:00",
        )
        self.assertEqual(updated.title, "Updated")
        with self.assertRaises(RecordConflictError):
            self.repo.upsert_document(
                document_id="other-id",
                source_type="obsidian",
                relative_path="Notes/topic.md",
                title="Duplicate",
            )
        with self.assertRaises(ValueError):
            self.repo.upsert_document(
                document_id="bad-path",
                source_type="obsidian",
                relative_path="../outside.md",
                title="Unsafe",
            )

    def test_chunk_replacement_is_atomic(self) -> None:
        self.create_document()
        original = Chunk("chunk-old", "doc-1", 0, "Intro", "old", "old-hash", 1, {})
        self.repo.replace_chunks("doc-1", [original])
        invalid = [
            Chunk("chunk-new-1", "doc-1", 0, None, "new 1", "hash-a", 2, {}),
            Chunk("chunk-new-2", "doc-1", 0, None, "new 2", "hash-b", 2, {}),
        ]
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.replace_chunks("doc-1", invalid)
        self.assertEqual(self.repo.get_chunks("doc-1")[0].text, original.text)
        replaced = Chunk("chunk-new", "doc-1", 0, "Updated", "new", "new-hash", None, {})
        self.assertEqual(self.repo.replace_chunks("doc-1", [replaced])[0].text, "new")

    def test_add_chunks_is_idempotent_and_rejects_id_reuse(self) -> None:
        self.create_document()
        chunk = Chunk("chunk-1", "doc-1", 0, None, "text", "hash", None, {})
        self.repo.add_chunks("doc-1", [chunk])
        self.assertEqual(self.repo.add_chunks("doc-1", [chunk])[0].text, chunk.text)
        different = Chunk("chunk-1", "doc-1", 0, None, "different", "hash-2", None, {})
        with self.assertRaises(RecordConflictError):
            self.repo.add_chunks("doc-1", [different])

    def test_entity_identity_is_scoped_by_type(self) -> None:
        person = self.repo.upsert_entity(
            entity_id="person-1", entity_type="person", canonical_name="  Alice   Smith ",
            aliases=["Ali"], metadata={"source": "test"},
        )
        same_person = self.repo.upsert_entity(
            entity_id="unused-id", entity_type="person", canonical_name="alice smith",
        )
        self.repo.upsert_entity(
            entity_id="project-1", entity_type="project", canonical_name="Alice Smith",
        )
        self.assertEqual(person.entity_id, same_person.entity_id)
        self.assertEqual(self.repo.find_entity("ALICE SMITH", "person").entity_id, "person-1")
        self.assertEqual(self.repo.find_entity("Alice Smith", "project").entity_id, "project-1")
        with self.assertRaises(RecordConflictError):
            self.repo.find_entity("Alice Smith")

    def test_fact_crud_status_and_version_history(self) -> None:
        original = self.create_fact()
        self.assertEqual(self.repo.add_memory_fact(
            memory_id="fact-1",
            text="Mikoni is a local assistant",
            fact_type="project_knowledge",
            subject="Mikoni",
            relation="is",
            value="local assistant",
            source_type="conversation",
            source_event_id="event-1",
            confidence=0.9,
            metadata={"extractor": "test"},
        ), original)
        self.assertEqual(
            self.repo.update_memory_fact_status("fact-1", "active").status,
            "active",
        )
        self.assertEqual(
            self.repo.add_memory_fact(
                memory_id="fact-1",
                text="Mikoni is a local assistant",
                fact_type="project_knowledge",
                subject="Mikoni",
                relation="is",
                value="local assistant",
                source_type="conversation",
                source_event_id="event-1",
                confidence=0.9,
                metadata={"extractor": "test"},
            ).status,
            "active",
        )
        updated = self.repo.create_memory_fact_version(
            memory_id="fact-2",
            supersedes_memory_id="fact-1",
            text="Mikoni is a local voice assistant",
            fact_type="project_knowledge",
            subject="Mikoni",
            relation="is",
            value="local voice assistant",
            confidence=0.95,
        )
        self.assertEqual(updated.supersedes_memory_id, "fact-1")
        self.assertEqual(self.repo.get_memory_fact("fact-1").status, "superseded")
        self.assertEqual(
            self.repo.create_memory_fact_version(
                memory_id="fact-2",
                supersedes_memory_id="fact-1",
                text="Mikoni is a local voice assistant",
                fact_type="project_knowledge",
                subject="Mikoni",
                relation="is",
                value="local voice assistant",
                confidence=0.95,
            ),
            updated,
        )
        self.assertEqual(
            self.repo.list_memory_facts(status="active")[0].memory_id,
            "fact-2",
        )
        self.assertEqual(len(self.repo.list_memory_links("fact", "fact-2")), 1)

    def test_fact_version_failure_rolls_back_prior_status(self) -> None:
        self.create_fact()
        with self.assertRaises(ValueError):
            self.repo.create_memory_fact_version(
                memory_id="invalid-version",
                supersedes_memory_id="fact-1",
                text="bad type",
                fact_type="unsupported",
            )
        self.assertEqual(self.repo.get_memory_fact("fact-1").status, "proposed")
        self.assertIsNone(self.repo.get_memory_fact("invalid-version"))

    def test_links_validate_typed_endpoints_and_are_idempotent(self) -> None:
        self.create_document()
        self.create_fact()
        link = self.repo.add_memory_link(
            link_id="link-1",
            source_type="fact",
            source_id="fact-1",
            target_type="document",
            target_id="doc-1",
            relation_type="supported_by",
        )
        self.assertEqual(
            self.repo.add_memory_link(
                link_id="link-1",
                source_type="fact",
                source_id="fact-1",
                target_type="document",
                target_id="doc-1",
                relation_type="supported_by",
            ),
            link,
        )
        with self.assertRaises(MissingRecordError):
            self.repo.add_memory_link(
                link_id="missing-endpoint",
                source_type="fact",
                source_id="missing",
                target_type="episode",
                target_id="event-x",
                relation_type="derived_from",
            )
        episode_link = self.repo.add_memory_link(
            link_id="episode-link",
            source_type="fact",
            source_id="fact-1",
            target_type="episode",
            target_id="event-x",
            relation_type="derived_from",
        )
        self.assertEqual(episode_link.target_type, "episode")

    def test_transaction_rolls_back_multiple_changes_after_error(self) -> None:
        self.create_document()
        valid = Chunk("valid", "doc-1", 0, None, "valid", "v", None, {})
        invalid = Chunk("invalid", "missing-document", 1, None, "bad", "b", None, {})
        with self.assertRaises(ValueError):
            self.repo.replace_chunks("doc-1", [valid, invalid])
        self.assertEqual(self.repo.get_chunks("doc-1"), [])

    def test_index_queue_claim_retry_and_completion(self) -> None:
        job = self.repo.add_index_job(
            job_id="job-1",
            object_type="document",
            object_id="doc-1",
            operation="add",
            payload={"target": "fts"},
        )
        self.assertEqual(self.repo.add_index_job(
            job_id="job-1",
            object_type="document",
            object_id="doc-1",
            operation="add",
            payload={"target": "fts"},
        ), job)
        claimed = self.repo.claim_index_jobs()
        self.assertEqual((claimed[0].status, claimed[0].attempts), ("running", 1))
        retry = self.repo.schedule_index_job_retry(
            "job-1",
            error_summary="api_key=private sk-abcdefghijklmnop timeout",
            delay_seconds=1,
        )
        self.assertEqual(retry.status, "queued")
        self.assertNotIn("private", retry.last_error)
        self.assertNotIn("abcdefghijklmnop", retry.last_error)
        self.assertEqual(self.repo.get_pending_index_jobs(), [])
        ready = self.repo.get_pending_index_jobs(
            now=datetime.now(timezone.utc) + timedelta(seconds=2)
        )
        self.assertEqual([item.job_id for item in ready], ["job-1"])
        claimed_again = self.repo.claim_index_jobs(
            now=datetime.now(timezone.utc) + timedelta(seconds=2)
        )
        self.assertEqual(claimed_again[0].attempts, 2)
        completed = self.repo.complete_index_job("job-1")
        self.assertEqual(completed.status, "completed")
        self.assertEqual(self.repo.get_pending_index_jobs(), [])

    def test_job_retry_stops_after_maximum_attempts(self) -> None:
        self.repo.add_index_job(
            job_id="job-last",
            object_type="fact",
            object_id="fact-1",
            operation="update",
            max_attempts=1,
        )
        self.repo.claim_index_jobs()
        failed = self.repo.schedule_index_job_retry(
            "job-last", error_summary="temporary", delay_seconds=0
        )
        self.assertEqual(failed.status, "failed")
        self.assertIsNone(failed.next_retry_at)

    def test_expired_running_job_can_be_reclaimed_after_worker_exit(self) -> None:
        self.repo.add_index_job(
            job_id="job-crashed",
            object_type="document",
            object_id="doc-1",
            operation="update",
        )
        first_claim_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        first = self.repo.claim_index_jobs(
            now=first_claim_time, lease_seconds=10
        )[0]
        self.assertEqual((first.status, first.attempts), ("running", 1))
        reclaimed = self.repo.claim_index_jobs(
            now=first_claim_time + timedelta(seconds=11), lease_seconds=10
        )
        self.assertEqual((reclaimed[0].status, reclaimed[0].attempts), ("running", 2))

    def test_foreign_keys_are_enabled_on_every_connection(self) -> None:
        with self.repo._connection() as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, position, text, content_hash,
                        metadata_json, updated_at
                    ) VALUES ('bad', 'missing', 0, 'text', 'hash', '{}', 'now')
                    """
                )
        with opened_sqlite(self.database_path) as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_independent_connections_support_concurrent_writes(self) -> None:
        def write_document(index: int) -> str:
            document_id = f"doc-{index}"
            result = self.repo.upsert_document(
                document_id=document_id,
                source_type="obsidian",
                relative_path=f"Notes/{index}.md",
                title=f"Note {index}",
            )
            return result.document_id

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(write_document, range(30)))
        self.assertEqual(len(set(results)), 30)
        self.assertTrue(all(self.repo.get_document(item) for item in results))

    def test_unwritable_parent_and_vault_locations_are_refused(self) -> None:
        file_parent = self.root / "not-a-directory"
        file_parent.write_text("block", encoding="utf-8")
        with self.assertRaises(DataPathError):
            MemoryRepository(file_parent / "data").initialize()

        vault = self.root / "vault"
        (vault / ".obsidian").mkdir(parents=True)
        with self.assertRaises(DataPathError):
            MemoryRepository(vault / "Mikoni" / "Memory").initialize()
        self.assertFalse((vault / "Mikoni").exists())

    def test_database_creation_permission_error_is_reported(self) -> None:
        repository = MemoryRepository(self.root / "denied")
        with patch("mikoni_sqlite.sqlite3.connect", side_effect=PermissionError):
            with self.assertRaises(RepositoryError) as raised:
                repository.initialize()
        self.assertIn("PermissionError", str(raised.exception))


class DataPathTests(unittest.TestCase):
    def test_data_directory_override_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            override = Path(directory) / "chosen"
            with patch.dict(os.environ, {"MIKONI_DATA_DIR": str(override)}, clear=True):
                self.assertEqual(get_data_dir(), override)
            with patch.dict(
                os.environ,
                {"LOCALAPPDATA": str(Path(directory) / "Local")},
                clear=True,
            ):
                self.assertEqual(
                    get_data_dir(), Path(directory) / "Local" / "Mikoni" / "data"
                )
            fallback_home = Path(directory) / "home"
            with patch.dict(os.environ, {}, clear=True), patch(
                "mikoni_paths.Path.home", return_value=fallback_home
            ):
                self.assertEqual(
                    get_data_dir(),
                    fallback_home / "AppData" / "Local" / "Mikoni" / "data",
                )
        with patch.dict(os.environ, {"MIKONI_DATA_DIR": "relative/path"}, clear=True):
            with self.assertRaises(DataDirectoryError):
                get_data_dir()

    def test_importing_modules_does_not_create_data_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "not-created"
            env = dict(os.environ)
            env["MIKONI_DATA_DIR"] = str(data_path)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import mikoni_paths, mikoni_sqlite; "
                    "assert not mikoni_paths.get_data_dir().exists()",
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertFalse(data_path.exists())


if __name__ == "__main__":
    unittest.main()
