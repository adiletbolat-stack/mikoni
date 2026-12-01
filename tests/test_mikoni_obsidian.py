from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from mikoni_obsidian import (
    VaultConfigurationError,
    VaultNotConfiguredError,
    _extract_wikilinks,
    load_vault_config,
    read_markdown_file,
    scan_vault,
)
from mikoni_sqlite import MemoryRepository, MissingRecordError


@contextmanager
def opened_sqlite(path: Path):
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


class ObsidianIndexerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        (self.vault / ".obsidian").mkdir()
        (self.vault / "Notes").mkdir()
        self.data = self.root / "mikoni-data"
        self.config = load_vault_config(
            {
                "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                "MIKONI_OBSIDIAN_INCLUDE_DIRS": "Notes",
            },
            data_dir=self.data,
        )
        self.repo = MemoryRepository(self.data)

    def write(self, relative: str, content: str) -> Path:
        path = self.vault / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def rows(self, table: str):
        with opened_sqlite(self.repo.database_path) as connection:
            return connection.execute(f"SELECT * FROM {table}").fetchall()

    def test_reads_simple_markdown_without_modifying_source(self) -> None:
        path = self.write("Notes/Topic.md", "# Heading\n\nText.\n")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        parsed = read_markdown_file(path, self.config)
        self.assertEqual(parsed.title, "Topic")
        self.assertEqual(parsed.headings, ("Heading",))
        self.assertEqual(parsed.chunks[0].text, "Text.")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_direct_reader_rejects_non_markdown_files(self) -> None:
        path = self.write("Notes/Attachment.pdf", "not a markdown note")
        with self.assertRaisesRegex(VaultConfigurationError, "Only Markdown"):
            read_markdown_file(path, self.config)

    def test_parses_safe_yaml_frontmatter_properties(self) -> None:
        path = self.write(
            "Notes/Topic.md",
            "---\n"
            "title: Custom title\n"
            "aliases: [Alias One, Alias Two]\n"
            "tags:\n  - work\n  - game\n"
            "id: stable-1\n"
            "created: 2025-01-02\n"
            "updated: 2026-01-03\n"
            "ai_index: true\n"
            "ai_exclude: false\n"
            "---\n"
            "Body\n",
        )
        parsed = read_markdown_file(path, self.config)
        self.assertEqual(parsed.frontmatter["title"], "Custom title")
        self.assertEqual(parsed.frontmatter["aliases"], ["Alias One", "Alias Two"])
        self.assertEqual(parsed.frontmatter["tags"], ["work", "game"])
        self.assertEqual(parsed.frontmatter["id"], "stable-1")
        self.assertIn("created", parsed.frontmatter)
        self.assertIn("updated", parsed.frontmatter)
        self.assertFalse(parsed.excluded_by_frontmatter)
        self.assertIn("title: Custom title", parsed.frontmatter_raw)

    def test_yaml_errors_preserve_raw_frontmatter_and_document_body(self) -> None:
        path = self.write(
            "Notes/Bad.md", "---\ntitle: [broken\n---\nStill readable.\n"
        )
        parsed = read_markdown_file(path, self.config)
        self.assertEqual(parsed.frontmatter, {})
        self.assertTrue(parsed.frontmatter_error.startswith("yaml_parse_error:"))
        self.assertIn("title: [broken", parsed.frontmatter_raw)
        self.assertEqual(parsed.chunks[0].text, "Still readable.")

    def test_parses_all_obsidian_wikilink_forms_and_ignores_external_links(self) -> None:
        links = _extract_wikilinks(
            "[[Note]] [[Folder/Note]] [[Note#Heading]] "
            "[[Note|Shown]] [[Note#Heading|Shown]] [site](https://example.com)\n"
        )
        self.assertEqual(len(links), 5)
        self.assertEqual(links[0].target, "Note")
        self.assertEqual(links[1].target, "Folder/Note")
        self.assertEqual(links[2].heading, "Heading")
        self.assertEqual(links[3].display_text, "Shown")
        self.assertEqual(links[4].heading, "Heading")
        self.assertEqual(links[4].display_text, "Shown")

    def test_wikilinks_in_code_are_ignored(self) -> None:
        links = _extract_wikilinks(
            "Inline `[[Hidden]]` but [[Visible]].\n\n"
            "```md\n[[AlsoHidden]]\n```\n"
        )
        self.assertEqual([link.target for link in links], ["Visible"])

    def test_resolves_paths_and_leaves_ambiguous_basenames_unresolved(self) -> None:
        self.write("Notes/Folder/Shared.md", "inside")
        self.write("Notes/Other/Shared.md", "outside")
        source = self.write(
            "Notes/Folder/Source.md",
            "[[Shared]] and [[../Other/Shared]] and [[NotThere]]\n",
        )
        parsed = read_markdown_file(source, self.config)
        by_id = {chunk.document_id: chunk for chunk in parsed.chunks}
        result = scan_vault(self.config, dry_run=True)
        self.assertEqual(result.scanned_files, 3)
        self.assertEqual(result.resolved_links, 1)
        self.assertEqual(result.unresolved_links, 2)
        self.assertEqual(len(by_id), len(parsed.chunks))

    def test_only_explicitly_allowed_directories_are_scanned(self) -> None:
        self.write("Notes/Allowed.md", "ok")
        self.write("Private/Secret.md", "not allowed")
        result = scan_vault(self.config, dry_run=True)
        self.assertEqual(result.scanned_files, 1)
        self.assertFalse(self.data.exists())

    def test_explicit_root_allows_vault_but_skips_technical_and_attachment_dirs(self) -> None:
        self.write("Notes/Allowed.md", "ok")
        self.write("Attachments/Blob.md", "not implicitly allowed")
        self.write(".obsidian/Plugin.md", "never allowed")
        root_config = load_vault_config(
            {
                "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                "MIKONI_OBSIDIAN_INCLUDE_DIRS": ".",
            },
            data_dir=self.data,
        )
        result = scan_vault(root_config, dry_run=True)
        self.assertEqual(result.scanned_files, 1)

    def test_explicit_subdirectory_can_allow_attachment_folder(self) -> None:
        self.write("Attachments/Reference.md", "explicitly included")
        allowed = load_vault_config(
            {
                "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                "MIKONI_OBSIDIAN_INCLUDE_DIRS": ".;Attachments",
            },
            data_dir=self.data,
        )
        result = scan_vault(allowed, dry_run=True)
        self.assertEqual(result.scanned_files, 1)

    def test_obsidian_internal_folder_cannot_be_explicitly_allowed(self) -> None:
        with self.assertRaises(VaultConfigurationError):
            load_vault_config(
                {
                    "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                    "MIKONI_OBSIDIAN_INCLUDE_DIRS": ".obsidian",
                },
                data_dir=self.data,
            )

    def test_include_directory_traversal_is_rejected(self) -> None:
        with self.assertRaises(VaultConfigurationError):
            load_vault_config(
                {
                    "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                    "MIKONI_OBSIDIAN_INCLUDE_DIRS": "..",
                },
                data_dir=self.data,
            )

    def test_windows_paths_are_not_split_on_drive_colon(self) -> None:
        with self.assertRaises(VaultConfigurationError):
            load_vault_config(
                {
                    "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                    "MIKONI_OBSIDIAN_INCLUDE_DIRS": r"C:\Users\Somebody\Notes",
                },
                data_dir=self.data,
            )

    def test_data_directory_inside_vault_is_rejected(self) -> None:
        with self.assertRaises(VaultConfigurationError):
            load_vault_config(
                {
                    "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                    "MIKONI_OBSIDIAN_INCLUDE_DIRS": "Notes",
                },
                data_dir=self.vault / "app-data",
            )

    def test_directory_and_file_symlinks_cannot_escape_allowlist(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        outside_file = outside / "Escape.md"
        outside_file.write_text("outside", encoding="utf-8")
        file_link = self.vault / "Notes" / "Escape.md"
        file_link.write_text("not the external target", encoding="utf-8")
        directory_link = self.vault / "Notes" / "EscapeDir"
        directory_link.mkdir()
        (directory_link / "Child.md").write_text("not scanned", encoding="utf-8")
        original_is_symlink = Path.is_symlink
        original_resolve = Path.resolve
        mocked_links = {file_link.resolve(), directory_link.resolve()}

        def is_symlink(path: Path) -> bool:
            return path in mocked_links or original_is_symlink(path)

        def resolve(path: Path, strict: bool = False) -> Path:
            if path == file_link:
                return outside_file
            if path == directory_link:
                return outside
            return original_resolve(path, strict=strict)

        with (
            patch.object(Path, "is_symlink", is_symlink),
            patch.object(Path, "resolve", resolve),
        ):
            result = scan_vault(self.config, dry_run=True)
        self.assertEqual(result.scanned_files, 0)
        self.assertFalse(result.complete)
        self.assertTrue(any("outside allowed area" in item for item in result.errors))

    def test_long_document_is_chunked_with_heading_paths_and_duplicates(self) -> None:
        long_text = " ".join(f"word{i}" for i in range(1400))
        self.write(
            "Notes/Long.md",
            "# Repeated\n\n" + long_text + "\n\n# Repeated\n\nSecond section.\n",
        )
        parsed = read_markdown_file(
            self.vault / "Notes" / "Long.md",
            self.config,
            target_tokens=80,
            max_tokens=100,
        )
        self.assertGreater(len(parsed.chunks), 5)
        self.assertTrue(all(chunk.section_path for chunk in parsed.chunks))
        self.assertIn("Repeated (2)", parsed.chunks[-1].section_path)
        self.assertTrue(all(chunk.token_count <= 100 for chunk in parsed.chunks))

    def test_empty_and_frontmatter_excluded_documents_have_no_chunks(self) -> None:
        empty = read_markdown_file(self.write("Notes/Empty.md", ""), self.config)
        excluded = read_markdown_file(
            self.write("Notes/Excluded.md", "---\nai_exclude: true\n---\nSecret text"),
            self.config,
        )
        self.assertEqual(empty.chunks, ())
        self.assertTrue(excluded.excluded_by_frontmatter)
        self.assertEqual(excluded.chunks[0].text, "Secret text")
        result = scan_vault(self.config, dry_run=False)
        self.assertEqual(result.excluded_documents, 1)
        self.assertEqual(result.chunks_created, 0)
        self.assertEqual(self.repo.get_document_by_path("obsidian", "Notes/Excluded.md"), None)

    def test_empty_vault_and_excluded_note_sync_no_empty_chunks(self) -> None:
        self.write("Notes/Empty.md", "")
        self.write("Notes/Excluded.md", "---\nai_index: false\n---\nNo index")
        result = scan_vault(self.config, dry_run=False)
        self.assertEqual(result.scanned_files, 2)
        self.assertEqual(self.rows("chunks"), [])

    def test_importing_module_has_no_filesystem_or_database_side_effects(self) -> None:
        target = self.root / "fresh-import"
        target.mkdir()
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import mikoni_obsidian; import pathlib; "
                "assert list(pathlib.Path(r'%s').iterdir()) == []" % target,
            ],
            check=True,
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(list(target.iterdir()), [])

    def test_repeated_scan_is_idempotent(self) -> None:
        self.write("Notes/Doc.md", "# Heading\n\nText.\n")
        first = scan_vault(self.config, dry_run=False)
        before_docs = self.rows("documents")
        before_chunks = self.rows("chunks")
        second = scan_vault(self.config, dry_run=False)
        self.assertEqual(first.changed_documents, 1)
        self.assertEqual(second.changed_documents, 0)
        self.assertEqual(second.unchanged_documents, 1)
        self.assertEqual(self.rows("documents"), before_docs)
        self.assertEqual(self.rows("chunks"), before_chunks)

    def test_changed_file_updates_hash_and_chunks_atomically(self) -> None:
        path = self.write("Notes/Doc.md", "Original.\n")
        scan_vault(self.config, dry_run=False)
        document = self.repo.get_document_by_path("obsidian", "Notes/Doc.md")
        old_hash = document.content_hash
        path.write_text("Changed content.\n", encoding="utf-8")
        result = scan_vault(self.config, dry_run=False)
        updated = self.repo.get_document(document.document_id)
        self.assertEqual(result.changed_documents, 1)
        self.assertNotEqual(updated.content_hash, old_hash)
        self.assertEqual(self.repo.get_chunks(document.document_id)[0].text, "Changed content.")

    def test_frontmatter_id_is_stable_across_rename(self) -> None:
        self.write("Notes/Before.md", "---\nid: stable-note\n---\nContent\n")
        scan_vault(self.config, dry_run=False)
        before = self.repo.get_document_by_path("obsidian", "Notes/Before.md")
        (self.vault / "Notes" / "Before.md").rename(self.vault / "Notes" / "After.md")
        result = scan_vault(self.config, dry_run=False)
        after = self.repo.get_document_by_path("obsidian", "Notes/After.md")
        self.assertEqual(after.document_id, before.document_id)
        self.assertEqual(after.status, "indexed")
        self.assertEqual(result.missing_documents, 0)

    def test_unique_content_hash_preserves_id_on_rename(self) -> None:
        self.write("Notes/Before.md", "Unique content.\n")
        scan_vault(self.config, dry_run=False)
        before = self.repo.get_document_by_path("obsidian", "Notes/Before.md")
        (self.vault / "Notes" / "Before.md").rename(self.vault / "Notes" / "After.md")
        scan_vault(self.config, dry_run=False)
        after = self.repo.get_document_by_path("obsidian", "Notes/After.md")
        self.assertEqual(after.document_id, before.document_id)

    def test_copy_with_same_content_does_not_steal_existing_identity(self) -> None:
        self.write("Notes/Original.md", "Identical body.\n")
        scan_vault(self.config, dry_run=False)
        original = self.repo.get_document_by_path("obsidian", "Notes/Original.md")
        self.write("Notes/Copy.md", "Identical body.\n")
        scan_vault(self.config, dry_run=False)
        copied = self.repo.get_document_by_path("obsidian", "Notes/Copy.md")
        self.assertNotEqual(copied.document_id, original.document_id)

    def test_ambiguous_content_rename_does_not_guess(self) -> None:
        self.write("Notes/First.md", "Same body.\n")
        self.write("Notes/Second.md", "Same body.\n")
        scan_vault(self.config, dry_run=False)
        before_ids = {
            self.repo.get_document_by_path("obsidian", f"Notes/{name}.md").document_id
            for name in ("First", "Second")
        }
        (self.vault / "Notes" / "First.md").rename(self.vault / "Notes" / "Renamed.md")
        result = scan_vault(self.config, dry_run=False)
        renamed = self.repo.get_document_by_path("obsidian", "Notes/Renamed.md")
        self.assertNotIn(renamed.document_id, before_ids)
        self.assertFalse(result.complete)
        self.assertTrue(any("ambiguous" in item for item in result.errors))

    def test_deleted_source_is_marked_missing_and_chunks_removed(self) -> None:
        path = self.write("Notes/Doc.md", "No longer available text.\n")
        scan_vault(self.config, dry_run=False)
        doc = self.repo.get_document_by_path("obsidian", "Notes/Doc.md")
        self.assertTrue(self.repo.get_chunks(doc.document_id))
        path.unlink()
        result = scan_vault(self.config, dry_run=False)
        self.assertEqual(result.missing_documents, 1)
        self.assertEqual(self.repo.get_document(doc.document_id).status, "missing")
        self.assertEqual(self.repo.get_chunks(doc.document_id), [])

    def test_partial_read_failure_never_marks_other_docs_missing_or_drops_links(self) -> None:
        self.write("Notes/Target.md", "Target")
        source = self.write("Notes/Source.md", "[[Target]]")
        scan_vault(self.config, dry_run=False)
        old_links = self.rows("memory_links")
        (self.vault / "Notes" / "Target.md").unlink()
        with patch("mikoni_obsidian.Path.read_bytes", side_effect=PermissionError):
            result = scan_vault(self.config, dry_run=False)
        self.assertFalse(result.complete)
        self.assertEqual(result.missing_documents, 0)
        self.assertEqual(self.rows("memory_links"), old_links)
        self.assertTrue(source.exists())

    def test_snapshot_and_link_changes_roll_back_together(self) -> None:
        self.repo.initialize()
        chunk = read_markdown_file(
            self.write("Notes/New.md", "will roll back"),
            self.config,
            document_id="new-doc",
        ).chunks
        document = {
            "document_id": "new-doc",
            "source_type": "obsidian",
            "relative_path": "Notes/New.md",
            "title": "New",
            "content_hash": "hash",
            "metadata": {},
            "chunks": chunk,
        }
        with self.assertRaises(MissingRecordError):
            self.repo.synchronize_indexed_documents(
                documents=[document],
                missing_document_ids=[],
                links=[
                    {
                        "link_id": "invalid-link",
                        "source_id": "new-doc",
                        "target_id": "does-not-exist",
                        "metadata": {},
                    }
                ],
            )
        self.assertEqual(self.repo.list_documents(), [])
        self.assertEqual(self.rows("chunks"), [])

    def test_dry_run_does_not_write_database_or_vault(self) -> None:
        path = self.write("Notes/Doc.md", "Read only.\n")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        result = scan_vault(self.config, dry_run=True)
        self.assertEqual(result.changed_documents, 1)
        self.assertFalse(self.repo.database_path.exists())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_resolved_internal_links_are_stored_as_document_relationships(self) -> None:
        self.write("Notes/Target.md", "# Anchor\nTarget")
        self.write("Notes/Source.md", "[[Target#Anchor|shown]] [[Target#Anchor|again]]")
        result = scan_vault(self.config, dry_run=False)
        links = self.repo.list_memory_links("document", self.repo.get_document_by_path("obsidian", "Notes/Source.md").document_id)
        wiki_links = [link for link in links if link.relation_type == "obsidian_wikilink"]
        self.assertEqual(result.resolved_links, 2)
        self.assertEqual(len(wiki_links), 1)
        self.assertEqual(len(wiki_links[0].metadata["references"]), 2)
        self.assertEqual(wiki_links[0].metadata["references"][0]["heading"], "Anchor")
        self.assertEqual(wiki_links[0].metadata["references"][0]["display_text"], "shown")

    def test_unresolved_wikilinks_do_not_create_fake_documents(self) -> None:
        self.write("Notes/Source.md", "[[Missing Note]]")
        result = scan_vault(self.config, dry_run=False)
        self.assertEqual(result.unresolved_links, 1)
        self.assertEqual(len(self.repo.list_documents()), 1)
        self.assertEqual(self.repo.list_memory_links("document", self.repo.list_documents()[0].document_id), [])

    def test_mikoni_memory_subtree_uses_dedicated_source_type_if_allowed(self) -> None:
        memory_root = self.vault / "Mikoni" / "Memory"
        memory_root.mkdir(parents=True)
        config = load_vault_config(
            {
                "MIKONI_OBSIDIAN_VAULT": str(self.vault),
                "MIKONI_OBSIDIAN_INCLUDE_DIRS": "Mikoni\\Memory",
            },
            data_dir=self.data,
        )
        (memory_root / "fact.md").write_text("Fact", encoding="utf-8")
        scan_vault(config, repository=self.repo, dry_run=False)
        self.assertIsNotNone(self.repo.get_document_by_path("mikoni_memory", "Mikoni/Memory/fact.md"))

    def test_missing_vault_and_include_configuration_fail_closed(self) -> None:
        with self.assertRaises(VaultNotConfiguredError):
            load_vault_config({}, data_dir=self.data)
        with self.assertRaises(VaultConfigurationError):
            load_vault_config(
                {"MIKONI_OBSIDIAN_VAULT": str(self.vault)},
                data_dir=self.data,
            )

    def test_no_obsidian_gui_dependency(self) -> None:
        import mikoni_obsidian

        self.assertNotIn("customtkinter", mikoni_obsidian.__dict__)


if __name__ == "__main__":
    unittest.main()
