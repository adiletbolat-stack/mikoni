from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from mikoni_memory_writer import DraftValidationError, MemoryDraft, MemoryWriter
from mikoni_sqlite import MemoryRepository, SchemaError


class MemoryWriterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.repo = MemoryRepository(self.data)
        self.repo.initialize()
        self.writer = MemoryWriter(self.repo)
        self.vault = self.root / "vault"
        (self.vault / "Notes").mkdir(parents=True)
        self.env = patch.dict(os.environ, {
            "MIKONI_OBSIDIAN_VAULT": str(self.vault),
            "MIKONI_OBSIDIAN_INCLUDE_DIRS": "Notes",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def draft(self, **changes) -> MemoryDraft:
        values = dict(subject="User", predicate="prefers", value="short replies",
                      memory_type="profile", source="prepared", idempotency_key="op-1")
        values.update(changes)
        return MemoryDraft(**values)

    def test_preview_has_no_storage_effect(self):
        result = self.writer.preview_save(self.draft())
        self.assertEqual(result.status, "created")
        self.assertEqual(self.repo.list_memory_facts(), [])

    def test_commit_is_idempotent_and_writes_managed_markdown(self):
        first = self.writer.save_memory(self.draft())
        second = self.writer.save_memory(self.draft())
        self.assertEqual(first.status, "created")
        self.assertEqual(second.status, "duplicate")
        self.assertEqual(first.memory_id, second.memory_id)
        note = self.vault / "Mikoni" / "Memory" / f"{first.memory_id}.md"
        self.assertTrue(note.is_file())
        self.assertIn("managed_by: Mikoni", note.read_text(encoding="utf-8"))
        self.assertEqual(first.markdown_status, "synced")

    def test_normalized_exact_duplicate(self):
        self.writer.save_memory(self.draft())
        result = self.writer.save_memory(self.draft(subject=" user ", predicate="PREFERS", value="short   replies", idempotency_key="op-2"))
        self.assertEqual(result.status, "duplicate")
        self.assertEqual(len(self.repo.list_memory_facts()), 1)

    def test_idempotency_key_cannot_be_reused_for_changed_request(self):
        self.writer.save_memory(self.draft(), sync_markdown=False)
        with self.assertRaises(DraftValidationError) as raised:
            self.writer.save_memory(self.draft(evidence="changed"), sync_markdown=False)
        self.assertEqual(raised.exception.code, "idempotency_conflict")

    def test_conflicts_are_proposed_and_not_activated(self):
        self.writer.save_memory(self.draft())
        result = self.writer.save_memory(self.draft(value="long replies", idempotency_key="op-2"), sync_markdown=False)
        self.assertEqual(result.status, "conflict")
        self.assertEqual(self.repo.get_memory_fact(result.memory_id).status, "proposed")

    def test_possible_duplicate_is_not_merged(self):
        self.writer.save_memory(self.draft(subject="Mikoni desktop assistant", predicate="uses", value="Python 3.12 SQLite memory store"), sync_markdown=False)
        result = self.writer.save_memory(self.draft(subject="Mikoni desktop assistant", predicate="using", value="Python 3.12 and SQLite for memory storage", idempotency_key="op-2"), sync_markdown=False)
        self.assertEqual(result.status, "possible_duplicate")
        self.assertEqual(len(self.repo.list_memory_facts()), 2)

    def test_confirmed_supersede_keeps_history(self):
        old = self.writer.save_memory(self.draft(), sync_markdown=False)
        revised = self.writer.save_memory(self.draft(value="concise replies", idempotency_key="op-2", user_confirmed=True, supersedes_fact_id=old.memory_id), sync_markdown=False)
        self.assertEqual(revised.status, "superseded")
        self.assertEqual(self.repo.get_memory_fact(old.memory_id).status, "superseded")
        self.assertEqual(self.repo.get_memory_fact(revised.memory_id).status, "active")

    def test_invalid_supersede_rolls_back(self):
        with self.assertRaises(DraftValidationError):
            self.writer.save_memory(self.draft(supersedes_fact_id="missing", user_confirmed=True), sync_markdown=False)
        self.assertEqual(self.repo.list_memory_facts(), [])

    def test_transaction_rolls_back_on_insert_failure(self):
        with patch.object(self.repo, "_insert_fact", side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                self.writer.save_memory(self.draft(), sync_markdown=False)
        self.assertEqual(self.repo.list_memory_facts(), [])
        with self.repo._connection() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM memory_write_ops").fetchone()[0], 0)

    def test_concurrent_idempotent_operations_create_once(self):
        drafts = [self.draft() for _ in range(2)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.writer.save_memory, drafts))
        self.assertEqual(len(self.repo.list_memory_facts()), 1)
        self.assertEqual(len({result.memory_id for result in results}), 1)

    def test_secret_and_date_rejected_without_echoing_value(self):
        with self.assertRaises(DraftValidationError) as raised:
            self.writer.preview_save(self.draft(value="password=super-secret-value"))
        self.assertEqual(raised.exception.code, "secret_detected")
        self.assertNotIn("super-secret-value", str(raised.exception))
        with self.assertRaises(DraftValidationError):
            self.writer.preview_save(self.draft(observed_at="yesterday"))
        with self.assertRaises(DraftValidationError) as sensitive:
            self.writer.preview_save(self.draft(value="medical diagnosis: asthma"))
        self.assertEqual(sensitive.exception.code, "confirmation_required")

    def test_user_file_is_never_overwritten(self):
        target_dir = self.vault / "Mikoni" / "Memory"
        target_dir.mkdir(parents=True)
        target = target_dir / "fact-user.md"
        target.write_text("User note", encoding="utf-8")
        # Stable IDs are generated internally, so place an unmanaged file at that exact target
        # after insertion and before the explicit retry.
        result = self.writer.save_memory(self.draft(), sync_markdown=False)
        managed_target = target_dir / f"{result.memory_id}.md"
        managed_target.write_text("User note", encoding="utf-8")
        outcome = self.writer.sync_pending_markdown()
        self.assertEqual(outcome["failed"], 1)
        self.assertEqual(managed_target.read_text(encoding="utf-8"), "User note")

    def test_failed_file_sync_remains_retryable(self):
        result = self.writer.save_memory(self.draft(), sync_markdown=False)
        with patch("mikoni_memory_writer.Path.mkdir", side_effect=OSError("offline")):
            counts = self.writer.sync_pending_markdown()
        self.assertEqual(counts["failed"], 1)
        with self.repo._connection() as connection:
            self.assertEqual(connection.execute("SELECT markdown_status FROM memory_write_ops WHERE memory_id=?", (result.memory_id,)).fetchone()[0], "failed")

    def test_sync_retry_is_idempotent_and_markdown_escaped(self):
        result = self.writer.save_memory(self.draft(subject="User\n---\nmalicious", value='prefers "quoted" text'), sync_markdown=False)
        first = self.writer.sync_pending_markdown()
        second = self.writer.sync_pending_markdown()
        self.assertEqual(first["synced"], 1)
        self.assertEqual(second["synced"], 0)
        note = self.vault / "Mikoni" / "Memory" / f"{result.memory_id}.md"
        content = note.read_text(encoding="utf-8")
        self.assertIn(r'\"quoted\"', content)
        self.assertEqual(content.count("\n---\n"), 1)
        self.assertEqual(len(list(note.parent.glob("*.md"))), 1)

    def test_vault_symlink_escape_is_refused(self):
        outside = self.root / "outside"
        outside.mkdir()
        try:
            os.symlink(outside, self.vault / "Mikoni", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("directory symlinks are unavailable")
        result = self.writer.save_memory(self.draft(), sync_markdown=False)
        counts = self.writer.sync_pending_markdown()
        self.assertEqual(counts["failed"], 1)
        self.assertEqual(list(outside.iterdir()), [])

    def test_incompatible_schema_refuses_write(self):
        with self.repo._connection() as connection:
            connection.execute("PRAGMA user_version=3")
        with self.assertRaises(SchemaError):
            self.writer.save_memory(self.draft(), sync_markdown=False)

    def test_schema_three_migration_preserves_existing_facts(self):
        self.repo.add_memory_fact(memory_id="old-fact", text="old", fact_type="profile",
                                  subject="User", relation="likes", value="tea")
        with self.repo._connection() as connection:
            connection.execute("DROP TABLE memory_write_ops")
            connection.execute("PRAGMA user_version=3")
        self.repo.initialize()
        self.assertEqual(self.repo.schema_version(), 4)
        self.assertEqual(self.repo.get_memory_fact("old-fact").value, "tea")
        with self.repo._connection() as connection:
            self.assertIsNotNone(connection.execute("SELECT name FROM sqlite_master WHERE name='memory_write_ops'").fetchone())


if __name__ == "__main__":
    unittest.main()
