from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from mikoni_legacy_import import (
    LegacyImportError,
    inspect_legacy_database,
    run_import,
)
from mikoni_sqlite import APPLICATION_ID, MemoryRepository, SCHEMA_VERSION, SchemaError


@contextmanager
def opened_sqlite(path: Path):
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def create_legacy_database(path: Path) -> None:
    with opened_sqlite(path) as connection:
        connection.executescript(
            """
            CREATE TABLE fact_versions (
                id INTEGER PRIMARY KEY,
                entity TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT,
                status TEXT,
                confirmations INTEGER,
                updated_at REAL,
                legacy_extra TEXT
            );
            CREATE TABLE user_profiles (
                user_id TEXT PRIMARY KEY,
                profile_value TEXT,
                unused_blob BLOB
            );
            CREATE TABLE canonical_states (
                state_id TEXT PRIMARY KEY,
                state_value TEXT
            );
            INSERT INTO fact_versions VALUES (
                1, 'Person A', 'works_on', 'Project B', 'llm_summary',
                'active', 3, 1791635281.5, 'preserve-me'
            );
            INSERT INTO user_profiles VALUES (
                'profile-1', 'profile-data', X'0102'
            );
            """
        )


class LegacyImporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "legacy.sqlite3"
        self.data_dir = self.root / "data"
        create_legacy_database(self.source)
        self.get_data_dir_patch = patch(
            "mikoni_legacy_import.get_data_dir", return_value=self.data_dir
        )
        self.get_data_dir_patch.start()
        self.addCleanup(self.get_data_dir_patch.stop)

    def test_read_only_inventory_reports_schema_quality_and_aggregates(self) -> None:
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        inventory = inspect_legacy_database(self.source)
        after = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual(inventory["tables"]["fact_versions"]["row_count"], 1)
        self.assertEqual(inventory["tables"]["fact_versions"]["primary_key"], ["id"])
        self.assertIn("legacy_extra", {
            column["name"] for column in inventory["tables"]["fact_versions"]["columns"]
        })
        self.assertEqual(inventory["processable_rows"], 2)
        self.assertEqual(inventory["incomplete_rows"], 0)
        self.assertEqual(inventory["malformed_rows"], 0)
        self.assertEqual(
            inventory["distributions"]["fact_versions"]["status"], {"active": 1}
        )

    def test_empty_and_unknown_schemas_are_inventoryable(self) -> None:
        empty = self.root / "empty.sqlite3"
        sqlite3.connect(empty).close()
        self.assertEqual(inspect_legacy_database(empty)["total_rows"], 0)

        unknown = self.root / "unknown.sqlite3"
        with opened_sqlite(unknown) as connection:
            connection.execute("CREATE TABLE arbitrary (id INTEGER PRIMARY KEY)")
            connection.execute("INSERT INTO arbitrary VALUES (1)")
        result = inspect_legacy_database(unknown)
        self.assertEqual(result["tables"]["arbitrary"]["row_count"], 1)
        self.assertEqual(result["processable_rows"], 1)

    def test_default_dry_run_writes_only_aggregate_report(self) -> None:
        result = run_import(self.source)
        self.assertIsNone(result["staging_result"])
        self.assertFalse((self.data_dir / "mikoni_knowledge.sqlite3").exists())
        report = Path(result["report_path"]).read_text(encoding="utf-8")
        self.assertIn("Rows eligible for snapshot staging: 2", report)
        self.assertNotIn("Project B", report)
        self.assertNotIn("preserve-me", report)
        self.assertTrue(Path(result["report_path"]).is_relative_to(self.data_dir))

    def test_stage_preserves_all_fields_as_unreviewed_and_is_idempotent(self) -> None:
        target = self.data_dir / "mikoni_knowledge.sqlite3"
        first = run_import(self.source, stage=True, target_path=target)
        second = run_import(self.source, stage=True, target_path=target)
        self.assertEqual(first["staging_result"]["inserted"], 2)
        self.assertEqual(second["staging_result"]["inserted"], 0)
        self.assertEqual(second["staging_result"]["unchanged"], 2)

        repo = MemoryRepository(target.parent, database_name=target.name)
        facts = repo.get_legacy_import_records(first["batch_id"])
        by_table = {record["source_table"]: record for record in facts}
        fact_values = by_table["fact_versions"]["source_values"]
        self.assertEqual(fact_values["legacy_extra"], "preserve-me")
        self.assertEqual(fact_values["status"], "active")
        self.assertEqual(
            by_table["user_profiles"]["source_values"]["unused_blob"],
            {"__sqlite_blob_base64__": "AQI="},
        )
        self.assertTrue(all(record["review_status"] == "pending_review" for record in facts))
        self.assertEqual(repo.list_memory_facts(), [])

    def test_changed_source_record_is_reported_without_overwriting_snapshot(self) -> None:
        target = self.data_dir / "mikoni_knowledge.sqlite3"
        first = run_import(self.source, stage=True, target_path=target)
        with opened_sqlite(self.source) as connection:
            connection.execute(
                "UPDATE fact_versions SET value = 'Updated value' WHERE id = 1"
            )
        changed = run_import(self.source, stage=True, target_path=target)
        self.assertNotEqual(first["batch_id"], changed["batch_id"])
        self.assertEqual(changed["staging_result"]["conflicts"], 1)
        repo = MemoryRepository(target.parent, database_name=target.name)
        old = next(
            record for record in repo.get_legacy_import_records(first["batch_id"])
            if record["source_table"] == "fact_versions"
        )
        self.assertEqual(old["source_values"]["value"], "Project B")
        self.assertEqual(repo.count_legacy_import_conflicts(changed["batch_id"]), 1)

    def test_unknown_fields_are_preserved_and_every_row_enters_pending_review(self) -> None:
        target = self.data_dir / "mikoni_knowledge.sqlite3"
        result = run_import(self.source, stage=True, target_path=target)
        repo = MemoryRepository(target.parent, database_name=target.name)
        fact = next(
            record for record in repo.get_legacy_import_records(result["batch_id"])
            if record["source_table"] == "fact_versions"
        )
        self.assertEqual(fact["source_values"]["legacy_extra"], "preserve-me")
        self.assertEqual(fact["review_status"], "pending_review")
        with opened_sqlite(target) as connection:
            statuses = connection.execute(
                "SELECT DISTINCT review_status FROM legacy_import_records"
            ).fetchall()
            active_facts = connection.execute("SELECT COUNT(*) FROM memory_facts").fetchone()[0]
        self.assertEqual(statuses, [("pending_review",)])
        self.assertEqual(active_facts, 0)

    def test_schema_v1_migrates_to_v3_without_losing_existing_data(self) -> None:
        repo = MemoryRepository(self.data_dir)
        path = repo.initialize()
        doc = repo.upsert_document(
            document_id="doc-1",
            source_type="obsidian",
            relative_path="notes/a.md",
            title="A",
        )
        with opened_sqlite(path) as connection:
            connection.execute("DROP TABLE legacy_import_conflicts")
            connection.execute("DROP TABLE legacy_import_records")
            connection.execute("DROP TABLE legacy_import_batches")
            connection.execute("DROP TRIGGER chunks_fts_after_insert")
            connection.execute("DROP TRIGGER chunks_fts_after_update")
            connection.execute("DROP TRIGGER chunks_fts_after_delete")
            connection.execute("DROP TRIGGER documents_fts_after_title_update")
            connection.execute("DROP TRIGGER documents_vector_metadata_after_update")
            connection.execute("DROP TABLE chunk_fts")
            connection.execute("PRAGMA user_version = 1")
        self.assertEqual(repo.initialize(), path)
        self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
        self.assertEqual(repo.get_document(doc.document_id).title, "A")
        with opened_sqlite(path) as connection:
            self.assertEqual(connection.execute("PRAGMA application_id").fetchone()[0], APPLICATION_ID)
            self.assertIsNotNone(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='legacy_import_records'"
                ).fetchone()
            )
            self.assertIsNotNone(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='chunk_fts'"
                ).fetchone()
            )

    def test_malformed_version_one_database_is_not_migrated(self) -> None:
        target_dir = self.data_dir / "malformed-v1"
        target_dir.mkdir(parents=True)
        path = target_dir / "mikoni_knowledge.sqlite3"
        with opened_sqlite(path) as connection:
            connection.execute("CREATE TABLE unexpected (value TEXT)")
            connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            connection.execute("PRAGMA user_version = 1")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaises(SchemaError):
            MemoryRepository(target_dir).initialize()
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_unknown_unversioned_target_is_not_modified(self) -> None:
        target = self.data_dir / "mikoni_knowledge.sqlite3"
        target.parent.mkdir(parents=True)
        with opened_sqlite(target) as connection:
            connection.execute("CREATE TABLE keep_me (value TEXT)")
            connection.execute("INSERT INTO keep_me VALUES ('untouched')")
        with self.assertRaises(SchemaError):
            run_import(self.source, stage=True, target_path=target)
        with opened_sqlite(target) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(
                connection.execute("SELECT value FROM keep_me").fetchone()[0],
                "untouched",
            )

    def test_staging_transaction_rolls_back_on_invalid_record(self) -> None:
        repo = MemoryRepository(self.data_dir / "rollback")
        repo.initialize()
        records = [
            {
                "record_id": "record-a",
                "source_table": "facts",
                "source_pk_json": '{"id":1}',
                "source_hash": "hash-a",
                "source_json": '{"id":1}',
            },
            {
                "record_id": "record-b",
                "source_table": "facts",
                "source_pk_json": '{"id":2}',
                "source_hash": "hash-b",
                "source_json": '{"id":2}',
                "review_status": "approved",
            },
        ]
        with self.assertRaises(ValueError):
            repo.stage_legacy_import(
                batch_id="batch",
                source_db_id="source",
                source_fingerprint="fingerprint",
                source_name="legacy.db",
                summary={},
                records=records,
            )
        self.assertIsNone(repo.get_legacy_import_batch("batch"))
        self.assertEqual(repo.get_legacy_import_records("batch"), [])

    def test_external_target_and_report_paths_are_rejected(self) -> None:
        target_outside = self.root / "outside.sqlite3"
        with self.assertRaises(LegacyImportError):
            run_import(self.source, stage=True, target_path=target_outside)
        report_outside = self.root / "outside.md"
        with self.assertRaises(LegacyImportError):
            run_import(self.source, report_path=report_outside)
        self.assertFalse(target_outside.exists())
        self.assertFalse(report_outside.exists())

    def test_report_cannot_overwrite_source_database(self) -> None:
        with self.assertRaises(LegacyImportError):
            run_import(self.source, report_path=self.source)
        self.assertTrue(self.source.exists())

    def test_staging_is_not_wired_into_voice_or_retrieval_modules(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        for relative in ("mikoni.py", "mikoni_memory.py"):
            path = project_root / relative
            if path.exists():
                self.assertNotIn("mikoni_legacy_import", path.read_text(encoding="utf-8"))

    def test_empty_required_values_are_counted_but_snapshot_is_still_preservable(self) -> None:
        with opened_sqlite(self.source) as connection:
            connection.execute("UPDATE fact_versions SET entity = '' WHERE id = 1")
        inventory = inspect_legacy_database(self.source)
        self.assertEqual(inventory["incomplete_rows"], 1)
        self.assertEqual(inventory["processable_rows"], 2)
        self.assertEqual(inventory["potential_exact_fact_duplicates"], 0)

    def test_duplicate_candidates_are_counted_without_merging_source_rows(self) -> None:
        with opened_sqlite(self.source) as connection:
            connection.execute(
                """
                INSERT INTO fact_versions VALUES (
                    2, ' person a ', 'WORKS_ON', ' project b ', 'llm_summary',
                    'historical', 1, 1791635282.0, 'second-origin'
                )
                """
            )
        inventory = inspect_legacy_database(self.source)
        self.assertEqual(inventory["potential_exact_fact_duplicates"], 1)
        self.assertEqual(inventory["processable_rows"], 3)
        self.assertEqual(len(inventory["records"]), 3)


if __name__ == "__main__":
    unittest.main()
