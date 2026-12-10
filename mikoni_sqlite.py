"""Versioned SQLite repository for Mikoni's structured long-term memory.

This module is deliberately independent of the live voice-memory and ChromaDB
code. Constructing a repository or importing this module performs no I/O.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator, Mapping, Sequence

from mikoni_paths import DataDirectoryError, get_data_dir

SCHEMA_VERSION = 4
DATABASE_NAME = "mikoni_knowledge.sqlite3"
APPLICATION_ID = 0x4D494B4F  # "MIKO"
BUSY_TIMEOUT_MS = 5000

FACT_TYPES = frozenset(
    {"profile", "project_knowledge", "session_event", "interaction_rule"}
)
FACT_STATUSES = frozenset({"proposed", "active", "superseded", "retracted"})
DOCUMENT_SOURCE_TYPES = frozenset({"obsidian", "mikoni_memory"})
DOCUMENT_STATUSES = frozenset({"pending", "indexed", "failed", "missing"})
LINK_OBJECT_TYPES = frozenset({"fact", "document", "entity", "episode"})
INDEX_OBJECT_TYPES = frozenset({"document", "chunk", "fact"})
INDEX_OPERATIONS = frozenset({"add", "update", "delete"})


class RepositoryError(RuntimeError):
    """Base error for repository-specific failures."""


class SchemaError(RepositoryError):
    """Raised when a database is not a compatible Mikoni database."""


class RecordConflictError(RepositoryError):
    """Raised when a stable identifier is reused for different data."""


class MissingRecordError(RepositoryError):
    """Raised when an operation requires a record that does not exist."""


class DataPathError(RepositoryError):
    """Raised when the selected database location is unsafe or unusable."""


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    source_type: str
    relative_path: str
    title: str
    content_hash: str | None
    source_modified_at: str | None
    indexed_at: str | None
    status: str
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    position: int
    section_path: str | None
    text: str
    content_hash: str
    token_count: int | None
    metadata: dict[str, Any]
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class Entity:
    entity_id: str
    entity_type: str
    canonical_name: str
    normalized_name: str
    aliases: list[str]
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class MemoryFact:
    memory_id: str
    text: str
    fact_type: str
    subject: str | None
    relation: str | None
    value: str | None
    scope_type: str | None
    scope_id: str | None
    source_type: str | None
    source_event_id: str | None
    canonical_document_id: str | None
    status: str
    confidence: float | None
    created_at: str
    updated_at: str
    approved_at: str | None
    valid_from: str | None
    valid_to: str | None
    expires_at: str | None
    supersedes_memory_id: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MemoryLink:
    link_id: str
    source_type: str
    source_id: str
    target_type: str
    target_id: str
    relation_type: str
    metadata: dict[str, Any]
    created_at: str


@dataclass(frozen=True, slots=True)
class IndexJob:
    job_id: str
    object_type: str
    object_id: str
    operation: str
    payload: dict[str, Any]
    status: str
    attempts: int
    max_attempts: int
    created_at: str
    updated_at: str
    next_retry_at: str | None
    lease_expires_at: str | None
    last_error: str | None


@dataclass(frozen=True, slots=True)
class FTSResult:
    chunk_id: str
    document_id: str
    text: str
    section_path: str | None
    source_type: str
    relative_path: str
    title: str
    rank: float


@dataclass(frozen=True, slots=True)
class LegacyStageResult:
    batch_id: str
    inserted: int
    unchanged: int
    conflicts: int


def normalize_name(name: str) -> str:
    """Normalize a name for type-scoped entity identity."""
    return " ".join(name.casefold().split())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value: Mapping[str, Any] | Sequence[Any] | None) -> str:
    return json.dumps(
        value if value is not None else {},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _decode_json(value: str) -> dict[str, Any]:
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise SchemaError("Stored metadata is not a JSON object")
    return decoded


def _normalize_relative_path(value: str) -> str:
    path = value.replace("\\", "/")
    parts = path.split("/")
    if not path or path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise ValueError("relative_path must be a non-empty relative path")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("relative_path must not contain empty, '.' or '..' parts")
    return "/".join(parts)


def _row_to_document(row: sqlite3.Row) -> Document:
    return Document(
        document_id=row["document_id"],
        source_type=row["source_type"],
        relative_path=row["relative_path"],
        title=row["title"],
        content_hash=row["content_hash"],
        source_modified_at=row["source_modified_at"],
        indexed_at=row["indexed_at"],
        status=row["status"],
        metadata=_decode_json(row["metadata_json"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        position=row["position"],
        section_path=row["section_path"],
        text=row["text"],
        content_hash=row["content_hash"],
        token_count=row["token_count"],
        metadata=_decode_json(row["metadata_json"]),
        updated_at=row["updated_at"],
    )


def _row_to_entity(row: sqlite3.Row) -> Entity:
    return Entity(
        entity_id=row["entity_id"],
        entity_type=row["entity_type"],
        canonical_name=row["canonical_name"],
        normalized_name=row["normalized_name"],
        aliases=json.loads(row["aliases_json"]),
        metadata=_decode_json(row["metadata_json"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_fact(row: sqlite3.Row) -> MemoryFact:
    return MemoryFact(
        memory_id=row["memory_id"],
        text=row["text"],
        fact_type=row["fact_type"],
        subject=row["subject"],
        relation=row["relation"],
        value=row["value"],
        scope_type=row["scope_type"],
        scope_id=row["scope_id"],
        source_type=row["source_type"],
        source_event_id=row["source_event_id"],
        canonical_document_id=row["canonical_document_id"],
        status=row["status"],
        confidence=row["confidence"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        approved_at=row["approved_at"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        expires_at=row["expires_at"],
        supersedes_memory_id=row["supersedes_memory_id"],
        metadata=_decode_json(row["metadata_json"]),
    )


def _row_to_link(row: sqlite3.Row) -> MemoryLink:
    return MemoryLink(
        link_id=row["link_id"],
        source_type=row["source_type"],
        source_id=row["source_id"],
        target_type=row["target_type"],
        target_id=row["target_id"],
        relation_type=row["relation_type"],
        metadata=_decode_json(row["metadata_json"]),
        created_at=row["created_at"],
    )


def _row_to_job(row: sqlite3.Row) -> IndexJob:
    return IndexJob(
        job_id=row["job_id"],
        object_type=row["object_type"],
        object_id=row["object_id"],
        operation=row["operation"],
        payload=_decode_json(row["payload_json"]),
        status=row["status"],
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        next_retry_at=row["next_retry_at"],
        lease_expires_at=row["lease_expires_at"],
        last_error=row["last_error"],
    )


class MemoryRepository:
    """Thread-friendly repository using a short-lived connection per operation."""

    def __init__(
        self,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        database_name: str = DATABASE_NAME,
        busy_timeout_ms: int = BUSY_TIMEOUT_MS,
    ) -> None:
        if Path(database_name).name != database_name or database_name in {"", ".", ".."}:
            raise ValueError("database_name must be a file name")
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must not be negative")
        self.data_dir = Path(data_dir) if data_dir is not None else get_data_dir()
        self.database_path = self.data_dir / database_name
        self.busy_timeout_ms = busy_timeout_ms

    def schema_version(self) -> int:
        if not self.database_path.exists():
            return 0
        connection = self._open_read_only()
        try:
            return int(connection.execute("PRAGMA user_version").fetchone()[0])
        finally:
            connection.close()

    def initialize(self) -> Path:
        """Create the data directory/database and apply supported migrations."""
        self._reject_obsidian_vault_path()
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DataPathError(
                f"Cannot create Mikoni data directory: {self.data_dir}"
            ) from error
        if not self.data_dir.is_dir():
            raise DataPathError(f"Mikoni data path is not a directory: {self.data_dir}")

        exists = self.database_path.exists()
        if exists:
            version, application_id, tables = self._inspect_existing_database()
            if version > SCHEMA_VERSION:
                raise SchemaError(
                    f"Database schema version {version} is newer than supported "
                    f"version {SCHEMA_VERSION}"
                )
            if version == 0 and tables:
                raise SchemaError(
                    "Refusing to initialize an unversioned database with existing tables"
                )
            if version > 0 and application_id != APPLICATION_ID:
                raise SchemaError("Database application_id does not identify Mikoni")
            if version == SCHEMA_VERSION and not _REQUIRED_TABLES.issubset(tables):
                raise SchemaError("Mikoni database is missing required tables")
            if version == SCHEMA_VERSION and "chunk_fts" not in tables:
                raise SchemaError("Mikoni database is missing the FTS5 index")
            if version not in {0, 1, 2, 3, SCHEMA_VERSION}:
                raise SchemaError(f"No migration path from schema version {version}")
            if version == 1:
                connection = self._open_read_only()
                try:
                    self._verify_schema(connection, expected_version=1)
                finally:
                    connection.close()
            if version in {2, 3, SCHEMA_VERSION}:
                connection = self._open_read_only()
                try:
                    self._verify_schema(connection, expected_version=version)
                finally:
                    connection.close()
        else:
            try:
                connection = sqlite3.connect(
                    self.database_path,
                    timeout=self.busy_timeout_ms / 1000,
                    isolation_level=None,
                )
                connection.close()
            except (OSError, sqlite3.Error) as error:
                raise RepositoryError(
                    f"Could not create Mikoni database at {self.database_path}: "
                    f"{type(error).__name__}"
                ) from error

        try:
            with self._connection() as connection:
                self._configure_journal_mode(connection)
                self._apply_migrations(connection)
                self._verify_schema(connection)
        except sqlite3.Error as error:
            if "fts5" in str(error).casefold():
                raise RepositoryError(
                    "SQLite FTS5 support is required to initialize the memory repository"
                ) from error
            raise RepositoryError(
                f"Could not initialize Mikoni database at {self.database_path}: "
                f"{type(error).__name__}"
            ) from error
        return self.database_path

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        if not self.database_path.is_file():
            raise RepositoryError(
                f"Mikoni database is not initialized at {self.database_path}"
            )
        try:
            connection = sqlite3.connect(
                self.database_path,
                timeout=self.busy_timeout_ms / 1000,
                isolation_level=None,
            )
        except sqlite3.Error as error:
            raise RepositoryError(
                f"Could not open Mikoni database at {self.database_path}: "
                f"{type(error).__name__}"
            ) from error
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(
        self, *, immediate: bool = True
    ) -> Generator[sqlite3.Connection, None, None]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def _open_read_only(self) -> sqlite3.Connection:
        uri = self.database_path.resolve().as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True, timeout=self.busy_timeout_ms / 1000)
        except sqlite3.Error as error:
            raise RepositoryError(
                f"Could not inspect database at {self.database_path}: "
                f"{type(error).__name__}"
            ) from error
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        return connection

    def _inspect_existing_database(self) -> tuple[int, int, set[str]]:
        connection = self._open_read_only()
        try:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            application_id = int(
                connection.execute("PRAGMA application_id").fetchone()[0]
            )
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%'"
                )
            }
            return version, application_id, tables
        finally:
            connection.close()

    def _reject_obsidian_vault_path(self) -> None:
        candidate = self.data_dir.expanduser().resolve()
        if any((parent / ".obsidian").is_dir() for parent in (candidate, *candidate.parents)):
            raise DataPathError(
                "Mikoni's SQLite database must be outside an Obsidian Vault"
            )

    def _configure_journal_mode(self, connection: sqlite3.Connection) -> None:
        if self._is_local_filesystem():
            connection.execute("PRAGMA journal_mode = WAL").fetchone()
        else:
            connection.execute("PRAGMA journal_mode = DELETE").fetchone()

    def _is_local_filesystem(self) -> bool:
        if os.name != "nt":
            return True
        drive, _ = os.path.splitdrive(str(self.database_path.resolve()))
        if not drive or drive.startswith("\\\\"):
            return False
        drive_root = drive + os.sep
        get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
        get_drive_type.argtypes = [ctypes.c_wchar_p]
        get_drive_type.restype = ctypes.c_uint
        return get_drive_type(drive_root) == 3  # DRIVE_FIXED

    def _apply_migrations(self, connection: sqlite3.Connection) -> None:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            existing = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing:
                raise SchemaError(
                    "Refusing to apply Mikoni migrations to an unknown database"
                )
            self._run_migration(
                connection,
                from_version=0,
                to_version=1,
                sql=_SCHEMA_V1
                + f"\nPRAGMA application_id = {APPLICATION_ID};",
            )
            version = 1
        if version == 1:
            self._ensure_migration_tables(
                connection,
                tables={
                    "legacy_import_batches",
                    "legacy_import_records",
                    "legacy_import_conflicts",
                },
                migration_sql=_SCHEMA_V2,
            )
            self._run_migration(
                connection,
                from_version=1,
                to_version=2,
                sql="",
            )
            version = 2
        if version == 2:
            chunk_fts_exists = self._table_exists(connection, "chunk_fts")
            if chunk_fts_exists:
                self._verify_fts_schema(connection)
                missing_triggers = self._missing_fts_triggers(connection)
                if missing_triggers:
                    self._run_migration(
                        connection,
                        from_version=2,
                        to_version=3,
                        sql=_SCHEMA_V3_REPAIR,
                    )
                else:
                    self._run_migration(
                        connection,
                        from_version=2,
                        to_version=3,
                        sql="",
                    )
            else:
                self._run_migration(
                    connection,
                    from_version=2,
                    to_version=3,
                    sql=_SCHEMA_V3,
                )
            version = 3
        if version == 3:
            if self._table_exists(connection, "memory_write_ops"):
                self._verify_memory_write_ops(connection)
                self._run_migration(
                    connection,
                    from_version=3,
                    to_version=4,
                    sql="",
                )
            else:
                self._run_migration(
                    connection,
                    from_version=3,
                    to_version=4,
                    sql=_SCHEMA_V4,
                )
            version = SCHEMA_VERSION
        if version != SCHEMA_VERSION:
            raise SchemaError(f"No migration path from schema version {version}")

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    @staticmethod
    def _missing_fts_triggers(connection: sqlite3.Connection) -> set[str]:
        required = {
            "chunks_fts_after_insert",
            "chunks_fts_after_update",
            "chunks_fts_after_delete",
            "documents_fts_after_title_update",
            "documents_vector_metadata_after_update",
        }
        existing = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        return required - existing

    @staticmethod
    def _verify_fts_schema(connection: sqlite3.Connection) -> None:
        row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunk_fts'"
        ).fetchone()
        if row is None or not str(row[0] or "").upper().startswith("CREATE VIRTUAL TABLE"):
            raise SchemaError("Mikoni database has an inconsistent chunk_fts schema")
        if not fts5_runtime_available():
            raise SchemaError("Mikoni database requires SQLite FTS5 support")

    @staticmethod
    def _verify_memory_write_ops(connection: sqlite3.Connection) -> None:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(memory_write_ops)")
        }
        required = {
            "idempotency_key", "request_hash", "memory_id", "markdown_status",
            "markdown_path", "last_error", "updated_at",
        }
        if not required.issubset(columns):
            raise SchemaError(
                "Mikoni database has an inconsistent memory_write_ops schema"
            )

    def _ensure_migration_tables(
        self,
        connection: sqlite3.Connection,
        *,
        tables: set[str],
        migration_sql: str,
    ) -> None:
        present = {table for table in tables if self._table_exists(connection, table)}
        if not present:
            self._run_migration(
                connection,
                from_version=1,
                to_version=2,
                sql=migration_sql,
                skip_user_version=True,
            )
            return
        missing = tables - present
        if missing:
            raise SchemaError(
                "Mikoni database has an incomplete v2 schema: missing "
                + ", ".join(sorted(missing))
            )

    def _run_migration(
        self,
        connection: sqlite3.Connection,
        *,
        from_version: int,
        to_version: int,
        sql: str,
        skip_user_version: bool = False,
    ) -> None:
        actual = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if actual != from_version:
            raise SchemaError(
                f"Migration requires schema version {from_version}, found {actual}"
            )
        script = (
            "BEGIN IMMEDIATE;\n"
            + sql
            + ("" if skip_user_version else f"\nPRAGMA user_version = {to_version};")
            + "\nCOMMIT;"
        )
        try:
            connection.executescript(script)
        except sqlite3.Error:
            connection.rollback()
            raise

    def _verify_schema(
        self,
        connection: sqlite3.Connection,
        *,
        expected_version: int = SCHEMA_VERSION,
    ) -> None:
        actual_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        application_id = int(
            connection.execute("PRAGMA application_id").fetchone()[0]
        )
        if (
            actual_version != expected_version
            or expected_version not in {1, 2, 3, SCHEMA_VERSION}
            or application_id != APPLICATION_ID
        ):
            raise SchemaError("Mikoni schema verification failed")
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        required_tables = (
            _REQUIRED_TABLES_V1
            if expected_version == 1
            else (_REQUIRED_TABLES if expected_version >= 4 else _REQUIRED_TABLES - {"memory_write_ops"})
        )
        if not required_tables.issubset(tables):
            raise SchemaError("Mikoni database is missing required tables")
        if expected_version >= 3:
            triggers = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
            if "chunk_fts" not in tables or not {
                "chunks_fts_after_insert",
                "chunks_fts_after_update",
                "chunks_fts_after_delete",
                "documents_fts_after_title_update",
                "documents_vector_metadata_after_update",
            }.issubset(triggers):
                raise SchemaError("Mikoni database has an incomplete search index schema")
        required_columns = {
            "documents": {
                "document_id", "source_type", "relative_path", "title", "content_hash",
                "source_modified_at", "indexed_at", "status", "metadata_json",
                "created_at", "updated_at",
            },
            "chunks": {
                "chunk_id", "document_id", "position", "section_path", "text",
                "content_hash", "token_count", "metadata_json", "updated_at",
            },
            "entities": {
                "entity_id", "entity_type", "canonical_name", "normalized_name",
                "aliases_json", "metadata_json", "created_at", "updated_at",
            },
            "memory_facts": {
                "memory_id", "text", "fact_type", "subject", "relation", "value",
                "scope_type", "scope_id", "source_type", "source_event_id",
                "canonical_document_id", "status", "confidence", "created_at",
                "updated_at", "approved_at", "valid_from", "valid_to", "expires_at",
                "supersedes_memory_id", "metadata_json",
            },
            "memory_links": {
                "link_id", "source_type", "source_id", "target_type", "target_id",
                "relation_type", "metadata_json", "created_at",
            },
            "index_jobs": {
                "job_id", "object_type", "object_id", "operation", "payload_json",
                "status", "attempts", "max_attempts", "created_at", "updated_at",
                "next_retry_at", "lease_expires_at", "last_error",
            },
            "memory_write_ops": {
                "idempotency_key", "request_hash", "memory_id", "markdown_status", "markdown_path",
                "last_error", "updated_at",
            },
            "legacy_import_batches": {
                "batch_id", "source_db_id", "source_fingerprint", "source_name",
                "created_at", "summary_json",
            },
            "legacy_import_records": {
                "record_id", "batch_id", "source_db_id", "source_table",
                "source_pk_json", "source_hash", "source_json", "normalized_json",
                "proposed_classification", "review_status", "imported_at",
                "metadata_json",
            },
            "legacy_import_conflicts": {
                "conflict_id", "batch_id", "source_db_id", "source_table",
                "source_pk_json", "existing_record_id", "existing_hash", "incoming_hash",
                "detected_at",
            },
        }
        if expected_version == 1:
            required_columns.pop("legacy_import_batches")
            required_columns.pop("legacy_import_records")
            required_columns.pop("legacy_import_conflicts")
        if expected_version < 4:
            required_columns.pop("memory_write_ops", None)
        for table, expected in required_columns.items():
            columns = {
                row["name"]
                for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if not expected.issubset(columns):
                raise SchemaError(f"Mikoni table '{table}' is missing required columns")

    def stage_legacy_import(
        self,
        *,
        batch_id: str,
        source_db_id: str,
        source_fingerprint: str,
        source_name: str,
        summary: Mapping[str, Any],
        records: Sequence[Mapping[str, Any]],
    ) -> LegacyStageResult:
        """Store immutable, unreviewed legacy snapshots without promotion."""
        now = _utc_now()
        inserted = unchanged = conflicts = 0
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO legacy_import_batches (
                    batch_id, source_db_id, source_fingerprint, source_name,
                    created_at, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id) DO NOTHING
                """,
                (
                    batch_id, source_db_id, source_fingerprint, source_name,
                    now, _json(summary),
                ),
            )
            batch = connection.execute(
                "SELECT source_db_id, source_fingerprint, source_name, summary_json "
                "FROM legacy_import_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if batch is None or (
                batch["source_db_id"], batch["source_fingerprint"], batch["source_name"],
                batch["summary_json"],
            ) != (
                source_db_id, source_fingerprint, source_name, _json(summary),
            ):
                raise RecordConflictError(
                    "batch_id is already assigned to different import data"
                )

            for record in records:
                table_name = str(record["source_table"])
                source_pk_json = str(record["source_pk_json"])
                source_hash = str(record["source_hash"])
                existing = connection.execute(
                    """
                    SELECT record_id, source_hash FROM legacy_import_records
                    WHERE source_db_id = ? AND source_table = ? AND source_pk_json = ?
                    """,
                    (source_db_id, table_name, source_pk_json),
                ).fetchone()
                if existing:
                    if existing["source_hash"] == source_hash:
                        unchanged += 1
                    else:
                        conflict_id = f"{batch_id}:{table_name}:{source_pk_json}"
                        connection.execute(
                            """
                            INSERT INTO legacy_import_conflicts (
                                conflict_id, batch_id, source_db_id, source_table,
                                source_pk_json, existing_record_id, existing_hash,
                                incoming_hash, detected_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(conflict_id) DO NOTHING
                            """,
                            (
                                conflict_id, batch_id, source_db_id, table_name,
                                source_pk_json, existing["record_id"],
                                existing["source_hash"], source_hash, now,
                            ),
                        )
                        conflicts += 1
                    continue
                status = str(record.get("review_status", "pending_review"))
                if status != "pending_review":
                    raise ValueError("Legacy records must enter staging as pending_review")
                connection.execute(
                    """
                    INSERT INTO legacy_import_records (
                        record_id, batch_id, source_db_id, source_table, source_pk_json,
                        source_hash, source_json, normalized_json,
                        proposed_classification, review_status, imported_at,
                        metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_review', ?, ?)
                    """,
                    (
                        str(record["record_id"]), batch_id, source_db_id, table_name,
                        source_pk_json, source_hash, str(record["source_json"]),
                        str(record.get("normalized_json", "{}")),
                        str(record.get("proposed_classification", "unclassified")),
                        now, _json(record.get("metadata")),
                    ),
                )
                inserted += 1
        return LegacyStageResult(batch_id, inserted, unchanged, conflicts)

    def get_legacy_import_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM legacy_import_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["summary"] = _decode_json(result.pop("summary_json"))
            return result

    def get_legacy_import_records(
        self, batch_id: str
    ) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM legacy_import_records
                WHERE batch_id = ? ORDER BY source_table, source_pk_json
                """,
                (batch_id,),
            ).fetchall()
            records = []
            for row in rows:
                record = dict(row)
                record["source_values"] = json.loads(record.pop("source_json"))
                record["normalized_fields"] = json.loads(
                    record.pop("normalized_json")
                )
                record["metadata"] = _decode_json(record.pop("metadata_json"))
                records.append(record)
            return records

    def count_legacy_import_conflicts(self, batch_id: str) -> int:
        with self._connection() as connection:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM legacy_import_conflicts WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()[0]
            )

    def upsert_document(
        self,
        *,
        document_id: str,
        source_type: str,
        relative_path: str,
        title: str,
        content_hash: str | None = None,
        source_modified_at: str | None = None,
        indexed_at: str | None = None,
        status: str = "pending",
        metadata: Mapping[str, Any] | None = None,
    ) -> Document:
        if source_type not in DOCUMENT_SOURCE_TYPES:
            raise ValueError(f"Unsupported document source_type: {source_type}")
        if status not in DOCUMENT_STATUSES:
            raise ValueError(f"Unsupported document status: {status}")
        relative_path = _normalize_relative_path(relative_path)
        now = _utc_now()
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if existing and (
                existing["source_type"] != source_type
                or existing["relative_path"] != relative_path
            ):
                raise RecordConflictError(
                    "document_id is already assigned to a different source path"
                )
            path_record = connection.execute(
                "SELECT document_id FROM documents "
                "WHERE source_type = ? AND relative_path = ?",
                (source_type, relative_path),
            ).fetchone()
            if path_record and path_record["document_id"] != document_id:
                raise RecordConflictError(
                    "A document already exists for this source path"
                )
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, source_type, relative_path, title, content_hash,
                    source_modified_at, indexed_at, status, metadata_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    title=excluded.title, content_hash=excluded.content_hash,
                    source_modified_at=excluded.source_modified_at,
                    indexed_at=excluded.indexed_at, status=excluded.status,
                    metadata_json=excluded.metadata_json, updated_at=excluded.updated_at
                """,
                (
                    document_id, source_type, relative_path, title, content_hash,
                    source_modified_at, indexed_at, status, _json(metadata), now, now,
                ),
            )
            return _row_to_document(
                connection.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
            )

    def get_document(self, document_id: str) -> Document | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return _row_to_document(row) if row else None

    def get_document_by_path(
        self, source_type: str, relative_path: str
    ) -> Document | None:
        relative_path = _normalize_relative_path(relative_path)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE source_type = ? AND relative_path = ?",
                (source_type, relative_path),
            ).fetchone()
            return _row_to_document(row) if row else None

    def list_documents(
        self, source_type: str | None = None
    ) -> list[Document]:
        if source_type is not None and source_type not in DOCUMENT_SOURCE_TYPES:
            raise ValueError(f"Unsupported document source_type: {source_type}")
        with self._connection() as connection:
            if source_type is None:
                rows = connection.execute(
                    "SELECT * FROM documents ORDER BY source_type, relative_path"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM documents WHERE source_type = ? "
                    "ORDER BY relative_path",
                    (source_type,),
                ).fetchall()
            return [_row_to_document(row) for row in rows]

    def synchronize_indexed_documents(
        self,
        *,
        documents: Sequence[Mapping[str, Any]],
        missing_document_ids: Sequence[str],
        links: Sequence[Mapping[str, Any]],
        replace_links: bool = True,
        link_scope_key: str | None = None,
    ) -> None:
        """Atomically replace indexed snapshots, missing content, and wikilinks."""
        now = _utc_now()
        with self._transaction() as connection:
            upserted_ids: set[str] = set()
            for item in documents:
                document_id = str(item["document_id"])
                source_type = str(item["source_type"])
                relative_path = _normalize_relative_path(str(item["relative_path"]))
                title = str(item["title"])
                content_hash = str(item["content_hash"])
                source_modified_at = item.get("source_modified_at")
                indexed_at = str(item.get("indexed_at") or now)
                metadata = item.get("metadata")
                chunks = item.get("chunks", ())
                if source_type not in DOCUMENT_SOURCE_TYPES:
                    raise ValueError(f"Unsupported document source_type: {source_type}")
                existing = connection.execute(
                    "SELECT source_type FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if existing and existing["source_type"] != source_type:
                    raise RecordConflictError(
                        "document_id cannot change its source_type"
                    )
                path_record = connection.execute(
                    "SELECT document_id FROM documents "
                    "WHERE source_type = ? AND relative_path = ?",
                    (source_type, relative_path),
                ).fetchone()
                if path_record and path_record["document_id"] != document_id:
                    raise RecordConflictError(
                        "A different document already uses this source path"
                    )
                connection.execute(
                    """
                    INSERT INTO documents (
                        document_id, source_type, relative_path, title,
                        content_hash, source_modified_at, indexed_at, status,
                        metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'indexed', ?, ?, ?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        relative_path=excluded.relative_path,
                        title=excluded.title,
                        content_hash=excluded.content_hash,
                        source_modified_at=excluded.source_modified_at,
                        indexed_at=excluded.indexed_at,
                        status='indexed',
                        metadata_json=excluded.metadata_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        document_id, source_type, relative_path, title,
                        content_hash, source_modified_at, indexed_at,
                        _json(metadata), now, now,
                    ),
                )
                if not item.get("content_unchanged", False):
                    connection.execute(
                        "DELETE FROM chunks WHERE document_id = ?", (document_id,)
                    )
                    for chunk in chunks:
                        if chunk.document_id != document_id:
                            raise ValueError(
                                "Every indexed chunk must belong to its document"
                            )
                        connection.execute(
                            """
                            INSERT INTO chunks (
                                chunk_id, document_id, position, section_path, text,
                                content_hash, token_count, metadata_json, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk.chunk_id, document_id, chunk.position,
                                chunk.section_path, chunk.text, chunk.content_hash,
                                chunk.token_count, _json(chunk.metadata), now,
                            ),
                        )
                upserted_ids.add(document_id)

            for document_id in set(missing_document_ids) - upserted_ids:
                connection.execute(
                    """
                    UPDATE documents
                    SET status='missing', content_hash=NULL, indexed_at=NULL,
                        metadata_json='{}', updated_at=?
                    WHERE document_id = ? AND source_type IN ('obsidian', 'mikoni_memory')
                    """,
                    (now, document_id),
                )
                connection.execute(
                    "DELETE FROM chunks WHERE document_id = ?", (document_id,)
                )

            existing_links = connection.execute(
                "SELECT * FROM memory_links WHERE relation_type = 'obsidian_wikilink'"
            ).fetchall()
            scoped_existing: dict[str, sqlite3.Row] = {}
            if replace_links:
                for existing_link in existing_links:
                    existing_metadata = _decode_json(existing_link["metadata_json"])
                    if (
                        link_scope_key is None
                        or existing_metadata.get("vault_key") == link_scope_key
                    ):
                        scoped_existing[existing_link["link_id"]] = existing_link
            desired_ids: set[str] = set()
            for link in links if replace_links else ():
                source_id = str(link["source_id"])
                target_id = str(link["target_id"])
                for document_id in (source_id, target_id):
                    endpoint = connection.execute(
                        "SELECT status FROM documents WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()
                    if endpoint is None or endpoint["status"] != "indexed":
                        raise MissingRecordError(
                            "Wikilink endpoints must be indexed documents"
                        )
                link_id = str(link["link_id"])
                relation_type = "obsidian_wikilink"
                metadata_json = _json(link.get("metadata"))
                desired_ids.add(link_id)
                existing_link = scoped_existing.get(link_id)
                expected = ("document", source_id, "document", target_id, metadata_json)
                if existing_link:
                    actual = (
                        existing_link["source_type"],
                        existing_link["source_id"],
                        existing_link["target_type"],
                        existing_link["target_id"],
                        existing_link["metadata_json"],
                    )
                    if actual != expected:
                        connection.execute(
                            "UPDATE memory_links SET source_type=?, source_id=?, "
                            "target_type=?, target_id=?, metadata_json=? WHERE link_id=?",
                            (*expected, link_id),
                        )
                else:
                    connection.execute(
                        """
                        INSERT INTO memory_links (
                            link_id, source_type, source_id, target_type, target_id,
                            relation_type, metadata_json, created_at
                        ) VALUES (?, 'document', ?, 'document', ?, ?, ?, ?)
                        """,
                        (
                            link_id, source_id, target_id, relation_type,
                            metadata_json, now,
                        ),
                    )
            for link_id in scoped_existing.keys() - desired_ids:
                connection.execute(
                    "DELETE FROM memory_links WHERE link_id = ?", (link_id,)
                )

    def replace_chunks(
        self, document_id: str, chunks: Sequence[Chunk]
    ) -> list[Chunk]:
        now = _utc_now()
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone():
                raise MissingRecordError(f"Document does not exist: {document_id}")
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            for chunk in chunks:
                if chunk.document_id != document_id:
                    raise ValueError("Every replacement chunk must belong to the document")
                if chunk.position < 0:
                    raise ValueError("Chunk position must not be negative")
                if chunk.token_count is not None and chunk.token_count < 0:
                    raise ValueError("Chunk token_count must not be negative")
                connection.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, position, section_path, text,
                        content_hash, token_count, metadata_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id, document_id, chunk.position,
                        chunk.section_path, chunk.text, chunk.content_hash,
                        chunk.token_count, _json(chunk.metadata), now,
                    ),
                )
            rows = connection.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY position",
                (document_id,),
            ).fetchall()
            return [_row_to_chunk(row) for row in rows]

    def add_chunks(self, document_id: str, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Add chunks without deleting existing ones; stable IDs are idempotent."""
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone():
                raise MissingRecordError(f"Document does not exist: {document_id}")
            for chunk in chunks:
                if chunk.document_id != document_id:
                    raise ValueError("Every chunk must belong to the document")
                values = (
                    chunk.chunk_id, document_id, chunk.position, chunk.section_path,
                    chunk.text, chunk.content_hash, chunk.token_count,
                    _json(chunk.metadata), _utc_now(),
                )
                connection.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, position, section_path, text,
                        content_hash, token_count, metadata_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO NOTHING
                    """,
                    values,
                )
                row = connection.execute(
                    "SELECT document_id, position, section_path, text, content_hash, "
                    "token_count, metadata_json "
                    "FROM chunks WHERE chunk_id = ?", (chunk.chunk_id,)
                ).fetchone()
                if row is None or (
                    row["document_id"], row["text"], row["content_hash"]
                ) != (document_id, chunk.text, chunk.content_hash):
                    raise RecordConflictError(
                        "chunk_id is already assigned to different chunk content"
                    )
                expected_metadata = _json(chunk.metadata)
                if (
                    row["position"], row["section_path"], row["token_count"],
                    row["metadata_json"],
                ) != (
                    chunk.position, chunk.section_path, chunk.token_count,
                    expected_metadata,
                ):
                    connection.execute(
                        """
                        UPDATE chunks
                        SET position=?, section_path=?, token_count=?,
                            metadata_json=?, updated_at=?
                        WHERE chunk_id=?
                        """,
                        (
                            chunk.position, chunk.section_path, chunk.token_count,
                            expected_metadata, _utc_now(), chunk.chunk_id,
                        ),
                    )
            return self._get_chunks(connection, document_id)

    def get_chunks(self, document_id: str) -> list[Chunk]:
        with self._connection() as connection:
            return self._get_chunks(connection, document_id)

    def get_indexable_chunks(
        self, chunk_ids: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return current indexed chunks with scalar source metadata."""
        with self._connection() as connection:
            parameters: list[Any] = []
            filter_sql = ""
            if chunk_ids is not None:
                if not chunk_ids:
                    return []
                placeholders = ",".join("?" for _ in chunk_ids)
                filter_sql = f" AND c.chunk_id IN ({placeholders})"
                parameters.extend(chunk_ids)
            rows = connection.execute(
                """
                SELECT c.*, d.source_type, d.relative_path, d.title,
                       d.metadata_json AS document_metadata_json
                FROM chunks AS c
                JOIN documents AS d ON d.document_id = c.document_id
                WHERE d.status = 'indexed'
                """ + filter_sql + " ORDER BY c.document_id, c.position",
                parameters,
            ).fetchall()
            return [
                {
                    "chunk": _row_to_chunk(row),
                    "source_type": row["source_type"],
                    "relative_path": row["relative_path"],
                    "title": row["title"],
                    "document_metadata": _decode_json(
                        row["document_metadata_json"]
                    ),
                }
                for row in rows
            ]

    def index_counts(self) -> dict[str, int]:
        with self._connection() as connection:
            return {
                "documents": int(connection.execute(
                    "SELECT count(*) FROM documents WHERE status = 'indexed'"
                ).fetchone()[0]),
                "chunks": int(connection.execute(
                    """
                    SELECT count(*) FROM chunks AS c
                    JOIN documents AS d ON d.document_id = c.document_id
                    WHERE d.status = 'indexed'
                    """
                ).fetchone()[0]),
            }

    def fts5_available(self) -> bool:
        with self._connection() as connection:
            try:
                connection.execute(
                    "SELECT rowid FROM chunk_fts LIMIT 0"
                ).fetchall()
            except sqlite3.OperationalError as error:
                if "fts5" in str(error).casefold() or "no such table" in str(error).casefold():
                    raise RepositoryError(
                        "SQLite FTS5 index is unavailable; initialize schema version 3 "
                        "with an SQLite build that includes FTS5"
                    ) from error
                raise
        return True

    def rebuild_fts5(self) -> int:
        """Rebuild the derived full-text index from current indexed chunks."""
        with self._transaction() as connection:
            try:
                connection.execute("DELETE FROM chunk_fts")
                connection.execute(
                    """
                    INSERT INTO chunk_fts (
                        rowid, chunk_id, document_id, text, section_path, title
                    )
                    SELECT c.rowid, c.chunk_id, c.document_id, c.text,
                           COALESCE(c.section_path, ''), d.title
                    FROM chunks AS c
                    JOIN documents AS d ON d.document_id = c.document_id
                    WHERE d.status = 'indexed'
                    """
                )
                return int(connection.execute(
                    "SELECT count(*) FROM chunk_fts"
                ).fetchone()[0])
            except sqlite3.OperationalError as error:
                if "fts5" in str(error).casefold() or "no such table" in str(error).casefold():
                    raise RepositoryError(
                        "Cannot rebuild FTS5: initialize schema version 3 with "
                        "SQLite FTS5 support"
                    ) from error
                raise

    def search_fts5(self, query: str, *, limit: int = 20) -> list[FTSResult]:
        """Search quoted Unicode tokens with AND semantics, not raw FTS syntax."""
        if limit < 1:
            raise ValueError("limit must be positive")
        tokens = re.findall(r"[^\W_]+(?:[_-][^\W_]+)*", query, flags=re.UNICODE)
        if not tokens:
            return []
        expression = " AND ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens)
        with self._connection() as connection:
            try:
                rows = connection.execute(
                    """
                    SELECT f.chunk_id, f.document_id, f.text, f.section_path,
                           d.source_type, d.relative_path, d.title,
                           bm25(chunk_fts, 0.0, 0.0, 1.0, 0.8, 1.2) AS rank
                    FROM chunk_fts AS f
                    JOIN chunks AS c ON c.chunk_id = f.chunk_id
                    JOIN documents AS d ON d.document_id = f.document_id
                    WHERE chunk_fts MATCH ? AND d.status = 'indexed'
                    ORDER BY rank, f.chunk_id LIMIT ?
                    """,
                    (expression, limit),
                ).fetchall()
            except sqlite3.OperationalError as error:
                if "fts5" in str(error).casefold() or "no such table" in str(error).casefold():
                    raise RepositoryError(
                        "SQLite FTS5 is unavailable; initialize schema version 3 "
                        "with an SQLite build that includes FTS5"
                    ) from error
                raise
            return [
                FTSResult(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    text=row["text"],
                    section_path=row["section_path"],
                    source_type=row["source_type"],
                    relative_path=row["relative_path"],
                    title=row["title"],
                    rank=float(row["rank"]),
                )
                for row in rows
            ]

    @staticmethod
    def _get_chunks(connection: sqlite3.Connection, document_id: str) -> list[Chunk]:
        rows = connection.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def upsert_entity(
        self,
        *,
        entity_id: str,
        entity_type: str,
        canonical_name: str,
        aliases: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> Entity:
        normalized = normalize_name(canonical_name)
        if not normalized:
            raise ValueError("canonical_name must not be empty")
        now = _utc_now()
        aliases_json = json.dumps(
            list(dict.fromkeys(alias.strip() for alias in aliases if alias.strip())),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM entities WHERE entity_type = ? AND normalized_name = ?",
                (entity_type, normalized),
            ).fetchone()
            by_id = connection.execute(
                "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
            ).fetchone()
            if by_id and (
                by_id["entity_type"] != entity_type
                or by_id["normalized_name"] != normalized
            ):
                raise RecordConflictError(
                    "entity_id is already assigned to a different canonical entity"
                )
            if existing:
                if existing["entity_id"] != entity_id and by_id:
                    raise RecordConflictError(
                        "entity_id and normalized name identify different entities"
                    )
                actual_id = existing["entity_id"]
                connection.execute(
                    """
                    UPDATE entities SET canonical_name = ?, aliases_json = ?,
                        metadata_json = ?, updated_at = ?
                    WHERE entity_id = ?
                    """,
                    (canonical_name.strip(), aliases_json, _json(metadata), now, actual_id),
                )
            else:
                actual_id = entity_id
                connection.execute(
                    """
                    INSERT INTO entities (
                        entity_id, entity_type, canonical_name, normalized_name,
                        aliases_json, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        actual_id, entity_type, canonical_name.strip(), normalized,
                        aliases_json, _json(metadata), now, now,
                    ),
                )
            return _row_to_entity(
                connection.execute(
                    "SELECT * FROM entities WHERE entity_id = ?", (actual_id,)
                ).fetchone()
            )

    def get_entity(self, entity_id: str) -> Entity | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
            ).fetchone()
            return _row_to_entity(row) if row else None

    def find_entity(
        self, name: str, entity_type: str | None = None
    ) -> Entity | None:
        normalized = normalize_name(name)
        with self._connection() as connection:
            if entity_type is None:
                rows = connection.execute(
                    "SELECT * FROM entities WHERE normalized_name = ? ORDER BY entity_type",
                    (normalized,),
                ).fetchall()
                if len(rows) > 1:
                    raise RecordConflictError(
                        "Name matches multiple entity types; specify entity_type"
                    )
                row = rows[0] if rows else None
            else:
                row = connection.execute(
                    "SELECT * FROM entities WHERE normalized_name = ? AND entity_type = ?",
                    (normalized, entity_type),
                ).fetchone()
            return _row_to_entity(row) if row else None

    def list_entities(self, *, limit: int = 1000) -> list[Entity]:
        """Return canonical entities for read-only retrieval and disambiguation."""
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM entities ORDER BY entity_type, normalized_name LIMIT ?",
                (limit,),
            ).fetchall()
            return [_row_to_entity(row) for row in rows]

    def search_memory_facts(
        self,
        terms: Sequence[str],
        *,
        scope_ids: Sequence[str] = (),
        statuses: Sequence[str] | None = None,
        fact_types: Sequence[str] = (),
        limit: int = 200,
    ) -> list[MemoryFact]:
        """Find facts by literal terms and/or exact canonical scope IDs."""
        if limit < 1:
            raise ValueError("limit must be positive")
        selected_statuses = tuple(dict.fromkeys(statuses or FACT_STATUSES))
        if any(status not in FACT_STATUSES for status in selected_statuses):
            raise ValueError("Unsupported memory fact status")
        if not selected_statuses:
            return []

        normalized_terms = tuple(
            dict.fromkeys(term.casefold().strip() for term in terms if term.strip())
        )
        scopes = tuple(dict.fromkeys(scope_id for scope_id in scope_ids if scope_id))
        selected_types = tuple(dict.fromkeys(fact_type for fact_type in fact_types if fact_type))
        supported_types = {
            "profile",
            "project_knowledge",
            "session_event",
            "interaction_rule",
        }
        if any(fact_type not in supported_types for fact_type in selected_types):
            raise ValueError("Unsupported memory fact type")
        if not normalized_terms and not scopes and not selected_types:
            return []

        status_placeholders = ",".join("?" for _ in selected_statuses)
        match_predicates: list[str] = []
        match_parameters: list[Any] = []
        type_parameters: list[str] = []
        for term in normalized_terms:
            match_predicates.append(
                "(casefold_contains(text, ?) OR "
                "casefold_contains(COALESCE(subject, ''), ?) OR "
                "casefold_contains(COALESCE(relation, ''), ?) OR "
                "casefold_contains(COALESCE(value, ''), ?))"
            )
            match_parameters.extend((term, term, term, term))
        if scopes:
            scope_placeholders = ",".join("?" for _ in scopes)
            match_predicates.append(f"scope_id IN ({scope_placeholders})")
            match_parameters.extend(scopes)
        type_predicate = ""
        if selected_types:
            type_placeholders = ",".join("?" for _ in selected_types)
            type_predicate = f"fact_type IN ({type_placeholders})"
            type_parameters.extend(selected_types)
        if match_predicates:
            where_match = "(" + " OR ".join(match_predicates) + ")"
            if type_predicate:
                where_match = f"{type_predicate} AND {where_match}"
        elif type_predicate:
            where_match = type_predicate
        else:
            return []
        with self._connection() as connection:
            connection.create_function(
                "casefold_contains",
                2,
                lambda value, term: int(
                    str(term).casefold() in str(value).casefold()
                ),
                deterministic=True,
            )
            rows = connection.execute(
                "SELECT * FROM memory_facts WHERE status IN ("
                + status_placeholders
                + ") AND ("
                + where_match
                + ") ORDER BY created_at DESC, memory_id LIMIT ?",
                (
                    *selected_statuses,
                    *type_parameters,
                    *match_parameters,
                    limit,
                ),
            ).fetchall()
            return [_row_to_fact(row) for row in rows]

    def add_memory_fact(
        self,
        *,
        memory_id: str,
        text: str,
        fact_type: str,
        subject: str | None = None,
        relation: str | None = None,
        value: str | None = None,
        scope_type: str | None = None,
        scope_id: str | None = None,
        source_type: str | None = None,
        source_event_id: str | None = None,
        canonical_document_id: str | None = None,
        status: str = "proposed",
        confidence: float | None = None,
        created_at: str | None = None,
        approved_at: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        expires_at: str | None = None,
        supersedes_memory_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryFact:
        if fact_type not in FACT_TYPES:
            raise ValueError(f"Unsupported fact_type: {fact_type}")
        if status not in FACT_STATUSES:
            raise ValueError(f"Unsupported fact status: {status}")
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not text.strip():
            raise ValueError("Memory fact text must not be empty")
        if supersedes_memory_id == memory_id:
            raise ValueError("A memory fact cannot supersede itself")
        created = created_at or _utc_now()
        now = _utc_now()
        values = (
            memory_id, text.strip(), fact_type, subject, relation, value, scope_type,
            scope_id, source_type, source_event_id, canonical_document_id, status,
            confidence, created, now, approved_at, valid_from, valid_to, expires_at,
            supersedes_memory_id, _json(metadata),
        )
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO memory_facts (
                    memory_id, text, fact_type, subject, relation, value,
                    scope_type, scope_id, source_type, source_event_id,
                    canonical_document_id, status, confidence, created_at,
                    updated_at, approved_at, valid_from, valid_to, expires_at,
                    supersedes_memory_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO NOTHING
                """,
                values,
            )
            existing = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            expected = {
                "text": text.strip(),
                "fact_type": fact_type,
                "subject": subject,
                "relation": relation,
                "value": value,
                "scope_type": scope_type,
                "scope_id": scope_id,
                "source_type": source_type,
                "source_event_id": source_event_id,
                "canonical_document_id": canonical_document_id,
                "confidence": confidence,
                "supersedes_memory_id": supersedes_memory_id,
                "metadata_json": _json(metadata),
                "approved_at": approved_at,
                "valid_from": valid_from,
                "valid_to": valid_to,
                "expires_at": expires_at,
            }
            if created_at is not None:
                expected["created_at"] = created_at
            if any(existing[key] != value for key, value in expected.items()):
                raise RecordConflictError(
                    "memory_id is already assigned to different fact data"
                )
            return _row_to_fact(existing)

    def get_memory_fact(self, memory_id: str) -> MemoryFact | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return _row_to_fact(row) if row else None

    def list_memory_facts(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[MemoryFact]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._connection() as connection:
            if status is None:
                rows = connection.execute(
                    "SELECT * FROM memory_facts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM memory_facts WHERE status = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            return [_row_to_fact(row) for row in rows]

    def update_memory_fact_status(self, memory_id: str, status: str) -> MemoryFact:
        if status not in FACT_STATUSES:
            raise ValueError(f"Unsupported fact status: {status}")
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE memory_facts SET status = ?, updated_at = ? WHERE memory_id = ?",
                (status, _utc_now(), memory_id),
            )
            if cursor.rowcount != 1:
                raise MissingRecordError(f"Memory fact does not exist: {memory_id}")
            row = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return _row_to_fact(row)

    def create_memory_fact_version(
        self,
        *,
        memory_id: str,
        supersedes_memory_id: str,
        text: str,
        fact_type: str,
        status: str = "active",
        **fact_fields: Any,
    ) -> MemoryFact:
        if memory_id == supersedes_memory_id:
            raise ValueError("A memory fact cannot supersede itself")
        with self._transaction() as connection:
            previous = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?",
                (supersedes_memory_id,),
            ).fetchone()
            if previous is None:
                raise MissingRecordError(
                    f"Memory fact to supersede does not exist: {supersedes_memory_id}"
                )
            existing = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if existing:
                if existing["supersedes_memory_id"] != supersedes_memory_id:
                    raise RecordConflictError(
                        "New memory_id is already linked to a different prior fact"
                    )
                if (
                    existing["text"] != text.strip()
                    or existing["fact_type"] != fact_type
                    or any(
                        existing[field] != value
                        for field, value in fact_fields.items()
                        if field in {
                            "subject", "relation", "value", "scope_type", "scope_id",
                            "source_type", "source_event_id", "canonical_document_id",
                            "confidence", "approved_at", "valid_from", "valid_to",
                            "expires_at",
                        }
                    )
                    or existing["metadata_json"] != _json(fact_fields.get("metadata"))
                ):
                    raise RecordConflictError(
                        "memory_id is already assigned to different fact data"
                    )
                return _row_to_fact(existing)
            now = _utc_now()
            self._insert_fact(
                connection,
                memory_id=memory_id,
                text=text,
                fact_type=fact_type,
                status=status,
                supersedes_memory_id=supersedes_memory_id,
                **fact_fields,
            )
            connection.execute(
                "UPDATE memory_facts SET status = 'superseded', updated_at = ? "
                "WHERE memory_id = ?",
                (now, supersedes_memory_id),
            )
            link_id = f"supersedes:{memory_id}"
            connection.execute(
                """
                INSERT INTO memory_links (
                    link_id, source_type, source_id, target_type, target_id,
                    relation_type, metadata_json, created_at
                ) VALUES (?, 'fact', ?, 'fact', ?, 'supersedes', '{}', ?)
                """,
                (link_id, memory_id, supersedes_memory_id, now),
            )
            row = connection.execute(
                "SELECT * FROM memory_facts WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return _row_to_fact(row)

    @staticmethod
    def _insert_fact(
        connection: sqlite3.Connection,
        *,
        memory_id: str,
        text: str,
        fact_type: str,
        status: str,
        supersedes_memory_id: str,
        **fields: Any,
    ) -> None:
        if fact_type not in FACT_TYPES:
            raise ValueError(f"Unsupported fact_type: {fact_type}")
        if status not in FACT_STATUSES:
            raise ValueError(f"Unsupported fact status: {status}")
        allowed_fields = {
            "subject", "relation", "value", "scope_type", "scope_id", "source_type",
            "source_event_id", "canonical_document_id", "confidence", "created_at",
            "approved_at", "valid_from", "valid_to", "expires_at", "metadata",
        }
        unknown_fields = set(fields) - allowed_fields
        if unknown_fields:
            raise TypeError(f"Unexpected memory fact fields: {', '.join(sorted(unknown_fields))}")
        confidence = fields.pop("confidence", None)
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        now = _utc_now()
        connection.execute(
            """
            INSERT INTO memory_facts (
                memory_id, text, fact_type, subject, relation, value,
                scope_type, scope_id, source_type, source_event_id,
                canonical_document_id, status, confidence, created_at,
                updated_at, approved_at, valid_from, valid_to, expires_at,
                supersedes_memory_id, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id, text.strip(), fact_type, fields.get("subject"),
                fields.get("relation"), fields.get("value"), fields.get("scope_type"),
                fields.get("scope_id"), fields.get("source_type"),
                fields.get("source_event_id"), fields.get("canonical_document_id"),
                status, confidence, fields.get("created_at") or now, now,
                fields.get("approved_at"), fields.get("valid_from"),
                fields.get("valid_to"), fields.get("expires_at"),
                supersedes_memory_id, _json(fields.get("metadata")),
            ),
        )

    def add_memory_link(
        self,
        *,
        link_id: str,
        source_type: str,
        source_id: str,
        target_type: str,
        target_id: str,
        relation_type: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryLink:
        if source_type not in LINK_OBJECT_TYPES or target_type not in LINK_OBJECT_TYPES:
            raise ValueError("Unsupported memory-link endpoint type")
        with self._transaction() as connection:
            self._validate_link_endpoint(connection, source_type, source_id)
            self._validate_link_endpoint(connection, target_type, target_id)
            connection.execute(
                """
                INSERT INTO memory_links (
                    link_id, source_type, source_id, target_type, target_id,
                    relation_type, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(link_id) DO NOTHING
                """,
                (
                    link_id, source_type, source_id, target_type, target_id,
                    relation_type, _json(metadata), _utc_now(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM memory_links WHERE link_id = ?", (link_id,)
            ).fetchone()
            expected = (
                source_type, source_id, target_type, target_id, relation_type,
                _json(metadata),
            )
            actual = (
                row["source_type"], row["source_id"], row["target_type"],
                row["target_id"], row["relation_type"], row["metadata_json"],
            )
            if actual != expected:
                raise RecordConflictError(
                    "link_id is already assigned to a different relationship"
                )
            return _row_to_link(row)

    @staticmethod
    def _validate_link_endpoint(
        connection: sqlite3.Connection, object_type: str, object_id: str
    ) -> None:
        table_column = {
            "fact": ("memory_facts", "memory_id"),
            "document": ("documents", "document_id"),
            "entity": ("entities", "entity_id"),
        }.get(object_type)
        if table_column is None:
            return
        table, column = table_column
        if not connection.execute(
            f"SELECT 1 FROM {table} WHERE {column} = ?", (object_id,)
        ).fetchone():
            raise MissingRecordError(
                f"Memory-link {object_type} endpoint does not exist: {object_id}"
            )

    def get_memory_link(self, link_id: str) -> MemoryLink | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM memory_links WHERE link_id = ?", (link_id,)
            ).fetchone()
            return _row_to_link(row) if row else None

    def list_memory_links(
        self, object_type: str, object_id: str
    ) -> list[MemoryLink]:
        if object_type not in LINK_OBJECT_TYPES:
            raise ValueError("Unsupported memory-link endpoint type")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memory_links WHERE "
                "(source_type = ? AND source_id = ?) OR "
                "(target_type = ? AND target_id = ?) ORDER BY created_at",
                (object_type, object_id, object_type, object_id),
            ).fetchall()
            return [_row_to_link(row) for row in rows]

    def get_fact_entity_links(
        self, memory_ids: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Read fact/entity links for a candidate batch in one query."""
        ids = tuple(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT source_type, source_id, target_type, target_id "
                "FROM memory_links WHERE "
                f"(source_type = 'fact' AND source_id IN ({placeholders}) "
                "AND target_type = 'entity') OR "
                f"(target_type = 'fact' AND target_id IN ({placeholders}) "
                "AND source_type = 'entity')",
                (*ids, *ids),
            ).fetchall()
        related: dict[str, list[str]] = {}
        for row in rows:
            fact_id = row["source_id"] if row["source_type"] == "fact" else row["target_id"]
            entity_id = row["target_id"] if row["target_type"] == "entity" else row["source_id"]
            related.setdefault(fact_id, []).append(entity_id)
        return {
            fact_id: tuple(dict.fromkeys(entity_ids))
            for fact_id, entity_ids in related.items()
        }

    def add_index_job(
        self,
        *,
        job_id: str,
        object_type: str,
        object_id: str,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        max_attempts: int = 5,
    ) -> IndexJob:
        if object_type not in INDEX_OBJECT_TYPES:
            raise ValueError(f"Unsupported index object_type: {object_type}")
        if operation not in INDEX_OPERATIONS:
            raise ValueError(f"Unsupported index operation: {operation}")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        now = _utc_now()
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO index_jobs (
                    job_id, object_type, object_id, operation, payload_json,
                    status, attempts, max_attempts, created_at, updated_at,
                    next_retry_at, lease_expires_at, last_error
                ) VALUES (?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?, NULL, NULL, NULL)
                ON CONFLICT(job_id) DO NOTHING
                """,
                (
                    job_id, object_type, object_id, operation, _json(payload),
                    max_attempts, now, now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM index_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if (
                row["object_type"], row["object_id"], row["operation"],
                row["payload_json"], row["max_attempts"]
            ) != (object_type, object_id, operation, _json(payload), max_attempts):
                raise RecordConflictError(
                    "job_id is already assigned to a different index operation"
                )
            return _row_to_job(row)

    def get_index_job(self, job_id: str) -> IndexJob | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM index_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _row_to_job(row) if row else None

    def get_pending_index_jobs(
        self,
        *,
        limit: int = 50,
        now: datetime | None = None,
        object_type: str | None = None,
    ) -> list[IndexJob]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if object_type is not None and object_type not in INDEX_OBJECT_TYPES:
            raise ValueError(f"Unsupported index object_type: {object_type}")
        current = (now or datetime.now(timezone.utc)).isoformat()
        with self._connection() as connection:
            object_filter = " AND object_type = ?" if object_type else ""
            parameters: list[Any] = [current]
            if object_type:
                parameters.append(object_type)
            parameters.append(limit)
            rows = connection.execute(
                f"""
                SELECT * FROM index_jobs
                WHERE status = 'queued'
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                  {object_filter}
                ORDER BY created_at, job_id LIMIT ?
                """,
                parameters,
            ).fetchall()
            return [_row_to_job(row) for row in rows]

    def claim_index_jobs(
        self,
        *,
        limit: int = 50,
        now: datetime | None = None,
        lease_seconds: float = 300,
        object_type: str | None = None,
    ) -> list[IndexJob]:
        if limit < 1 or lease_seconds <= 0:
            raise ValueError("limit and lease_seconds must be positive")
        if object_type is not None and object_type not in INDEX_OBJECT_TYPES:
            raise ValueError(f"Unsupported index object_type: {object_type}")
        clock = now or datetime.now(timezone.utc)
        if clock.tzinfo is None:
            raise ValueError("now must include a timezone")
        current = clock.astimezone(timezone.utc).isoformat()
        lease_expires_at = (
            clock.astimezone(timezone.utc) + timedelta(seconds=lease_seconds)
        ).isoformat()
        with self._transaction() as connection:
            connection.execute(
                """
                UPDATE index_jobs
                SET status = 'failed', updated_at = ?, lease_expires_at = NULL,
                    next_retry_at = NULL,
                    last_error = COALESCE(last_error, 'Worker lease expired after final attempt')
                WHERE status = 'running' AND lease_expires_at <= ?
                  AND attempts >= max_attempts
                """,
                (_utc_now(), current),
            )
            object_filter = " AND object_type = ?" if object_type else ""
            parameters: list[Any] = [current, current]
            if object_type:
                parameters.append(object_type)
            parameters.append(limit)
            rows = connection.execute(
                f"""
                SELECT job_id FROM index_jobs
                WHERE attempts < max_attempts AND (
                    (status = 'queued' AND
                        (next_retry_at IS NULL OR next_retry_at <= ?))
                    OR (status = 'running' AND lease_expires_at <= ?)
                )
                {object_filter}
                ORDER BY created_at, job_id LIMIT ?
                """,
                parameters,
            ).fetchall()
            job_ids = [row["job_id"] for row in rows]
            for job_id in job_ids:
                connection.execute(
                    "UPDATE index_jobs SET status = 'running', attempts = attempts + 1, "
                    "updated_at = ?, next_retry_at = NULL, lease_expires_at = ? "
                    "WHERE job_id = ?",
                    (_utc_now(), lease_expires_at, job_id),
                )
            if not job_ids:
                return []
            placeholders = ",".join("?" for _ in job_ids)
            claimed = connection.execute(
                f"SELECT * FROM index_jobs WHERE job_id IN ({placeholders}) "
                "ORDER BY created_at, job_id",
                job_ids,
            ).fetchall()
            return [_row_to_job(row) for row in claimed]

    def complete_index_job(self, job_id: str) -> IndexJob:
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE index_jobs SET status = 'completed', updated_at = ?, "
                "next_retry_at = NULL, lease_expires_at = NULL, last_error = NULL "
                "WHERE job_id = ? AND status = 'running'",
                (_utc_now(), job_id),
            )
            if cursor.rowcount != 1:
                raise MissingRecordError(f"Running index job does not exist: {job_id}")
            return _row_to_job(
                connection.execute(
                    "SELECT * FROM index_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
            )

    def schedule_index_job_retry(
        self,
        job_id: str,
        *,
        error_summary: str,
        delay_seconds: float,
    ) -> IndexJob:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must be non-negative")
        safe_error = _sanitize_error(error_summary)
        now = datetime.now(timezone.utc)
        retry_at = (now + timedelta(seconds=delay_seconds)).isoformat()
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT attempts, max_attempts, status FROM index_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None or row["status"] != "running":
                raise MissingRecordError(f"Running index job does not exist: {job_id}")
            exhausted = row["attempts"] >= row["max_attempts"]
            connection.execute(
                """
                UPDATE index_jobs SET status = ?, updated_at = ?,
                    next_retry_at = ?, lease_expires_at = NULL, last_error = ?
                WHERE job_id = ?
                """,
                (
                    "failed" if exhausted else "queued",
                    _utc_now(),
                    None if exhausted else retry_at,
                    safe_error,
                    job_id,
                ),
            )
            return _row_to_job(
                connection.execute(
                    "SELECT * FROM index_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
            )

    def fail_index_job(self, job_id: str, *, error_summary: str) -> IndexJob:
        safe_error = _sanitize_error(error_summary)
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE index_jobs SET status = 'failed', updated_at = ?, "
                "next_retry_at = NULL, lease_expires_at = NULL, last_error = ? "
                "WHERE job_id = ? AND status = 'running'",
                (_utc_now(), safe_error, job_id),
            )
            if cursor.rowcount != 1:
                raise MissingRecordError(f"Running index job does not exist: {job_id}")
            return _row_to_job(
                connection.execute(
                    "SELECT * FROM index_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
            )


def _sanitize_error(value: str) -> str:
    text = " ".join(value.split())
    text = re.sub(
        r"(?i)\b(api[_ -]?key|token|password|secret)\b\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        text,
    )
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)
    return text[:500]


def fts5_runtime_available() -> bool:
    """Probe the active SQLite library without creating persistent files."""
    try:
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE temp.fts5_probe USING fts5(value)"
            )
        finally:
            connection.close()
    except sqlite3.OperationalError as error:
        if "fts5" in str(error).casefold() or "no such module" in str(error).casefold():
            return False
        raise
    return True


_SCHEMA_V1 = """
CREATE TABLE documents (
    document_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN ('obsidian', 'mikoni_memory')),
    relative_path TEXT NOT NULL CHECK (length(relative_path) > 0),
    title TEXT NOT NULL,
    content_hash TEXT,
    source_modified_at TEXT,
    indexed_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'indexed', 'failed', 'missing')),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (source_type, relative_path)
);

CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    section_path TEXT,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    token_count INTEGER CHECK (token_count IS NULL OR token_count >= 0),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    UNIQUE (document_id, position)
);
CREATE INDEX chunks_document_position ON chunks(document_id, position);

CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL CHECK (length(entity_type) > 0),
    canonical_name TEXT NOT NULL CHECK (length(canonical_name) > 0),
    normalized_name TEXT NOT NULL CHECK (length(normalized_name) > 0),
    aliases_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (entity_type, normalized_name)
);
CREATE INDEX entities_normalized_name ON entities(normalized_name);

CREATE TABLE memory_facts (
    memory_id TEXT PRIMARY KEY,
    text TEXT NOT NULL CHECK (length(text) > 0),
    fact_type TEXT NOT NULL CHECK (
        fact_type IN ('profile', 'project_knowledge', 'session_event', 'interaction_rule')
    ),
    subject TEXT,
    relation TEXT,
    value TEXT,
    scope_type TEXT,
    scope_id TEXT,
    source_type TEXT,
    source_event_id TEXT,
    canonical_document_id TEXT REFERENCES documents(document_id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (
        status IN ('proposed', 'active', 'superseded', 'retracted')
    ),
    confidence REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    approved_at TEXT,
    valid_from TEXT,
    valid_to TEXT,
    expires_at TEXT,
    supersedes_memory_id TEXT REFERENCES memory_facts(memory_id) ON DELETE SET NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX memory_facts_status ON memory_facts(status);
CREATE INDEX memory_facts_subject ON memory_facts(subject);
CREATE INDEX memory_facts_scope ON memory_facts(scope_type, scope_id);

CREATE TABLE memory_links (
    link_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (
        source_type IN ('fact', 'document', 'entity', 'episode')
    ),
    source_id TEXT NOT NULL,
    target_type TEXT NOT NULL CHECK (
        target_type IN ('fact', 'document', 'entity', 'episode')
    ),
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL CHECK (length(relation_type) > 0),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (source_type, source_id, target_type, target_id, relation_type)
);
CREATE INDEX memory_links_source ON memory_links(source_type, source_id);
CREATE INDEX memory_links_target ON memory_links(target_type, target_id);

CREATE TABLE index_jobs (
    job_id TEXT PRIMARY KEY,
    object_type TEXT NOT NULL CHECK (object_type IN ('document', 'chunk', 'fact')),
    object_id TEXT NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('add', 'update', 'delete')),
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'failed', 'completed')
    ),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 5 CHECK (max_attempts > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    next_retry_at TEXT,
    lease_expires_at TEXT,
    last_error TEXT
);
CREATE INDEX index_jobs_due ON index_jobs(status, next_retry_at, lease_expires_at, created_at);
"""

_SCHEMA_V2 = """
CREATE TABLE legacy_import_batches (
    batch_id TEXT PRIMARY KEY,
    source_db_id TEXT NOT NULL,
    source_fingerprint TEXT NOT NULL,
    source_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE legacy_import_records (
    record_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES legacy_import_batches(batch_id),
    source_db_id TEXT NOT NULL,
    source_table TEXT NOT NULL,
    source_pk_json TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    source_json TEXT NOT NULL,
    normalized_json TEXT NOT NULL,
    proposed_classification TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK (
        review_status IN ('pending_review', 'approved', 'rejected', 'promoted')
    ),
    imported_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    UNIQUE(source_db_id, source_table, source_pk_json)
);
CREATE INDEX legacy_import_records_batch
    ON legacy_import_records(batch_id, source_table, source_pk_json);
CREATE TABLE legacy_import_conflicts (
    conflict_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES legacy_import_batches(batch_id),
    source_db_id TEXT NOT NULL,
    source_table TEXT NOT NULL,
    source_pk_json TEXT NOT NULL,
    existing_record_id TEXT NOT NULL REFERENCES legacy_import_records(record_id),
    existing_hash TEXT NOT NULL,
    incoming_hash TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    UNIQUE(batch_id, source_table, source_pk_json)
);
"""

_SCHEMA_V3 = """
CREATE VIRTUAL TABLE chunk_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    text,
    section_path,
    title,
    tokenize='unicode61'
);

INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
SELECT c.rowid, c.chunk_id, c.document_id, c.text,
       COALESCE(c.section_path, ''), d.title
FROM chunks AS c
JOIN documents AS d ON d.document_id = c.document_id
WHERE d.status = 'indexed';

CREATE TRIGGER chunks_fts_after_insert
AFTER INSERT ON chunks
BEGIN
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT NEW.rowid, NEW.chunk_id, NEW.document_id, NEW.text,
           COALESCE(NEW.section_path, ''), d.title
    FROM documents AS d
    WHERE d.document_id = NEW.document_id AND d.status = 'indexed';

    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', NEW.chunk_id, 'add', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER chunks_fts_after_update
AFTER UPDATE ON chunks
BEGIN
    DELETE FROM chunk_fts WHERE rowid = OLD.rowid;
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT NEW.rowid, NEW.chunk_id, NEW.document_id, NEW.text,
           COALESCE(NEW.section_path, ''), d.title
    FROM documents AS d
    WHERE d.document_id = NEW.document_id AND d.status = 'indexed';

    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', NEW.chunk_id, 'update', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER chunks_fts_after_delete
AFTER DELETE ON chunks
BEGIN
    DELETE FROM chunk_fts WHERE rowid = OLD.rowid;

    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', OLD.chunk_id, 'delete', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER documents_fts_after_title_update
AFTER UPDATE OF title, status ON documents
WHEN OLD.title IS NOT NEW.title OR OLD.status IS NOT NEW.status
BEGIN
    DELETE FROM chunk_fts
    WHERE rowid IN (SELECT rowid FROM chunks WHERE document_id = NEW.document_id);
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT c.rowid, c.chunk_id, c.document_id, c.text,
           COALESCE(c.section_path, ''), NEW.title
    FROM chunks AS c
    WHERE c.document_id = NEW.document_id AND NEW.status = 'indexed';
END;

CREATE TRIGGER documents_vector_metadata_after_update
AFTER UPDATE OF title, relative_path, source_type, status, metadata_json ON documents
WHEN OLD.title IS NOT NEW.title
  OR OLD.relative_path IS NOT NEW.relative_path
  OR OLD.source_type IS NOT NEW.source_type
  OR OLD.status IS NOT NEW.status
  OR OLD.metadata_json IS NOT NEW.metadata_json
BEGIN
    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    )
    SELECT lower(hex(randomblob(16))), 'chunk', c.chunk_id, 'update', '{}',
           'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
           strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    FROM chunks AS c
    WHERE c.document_id = NEW.document_id;
END;

INSERT INTO index_jobs (
    job_id, object_type, object_id, operation, payload_json,
    status, attempts, max_attempts, created_at, updated_at
)
SELECT lower(hex(randomblob(16))), 'chunk', c.chunk_id, 'add', '{}',
       'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
       strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
FROM chunks AS c
JOIN documents AS d ON d.document_id = c.document_id
WHERE d.status = 'indexed';
"""

_SCHEMA_V3_REPAIR = """
DELETE FROM chunk_fts;
INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
SELECT c.rowid, c.chunk_id, c.document_id, c.text,
       COALESCE(c.section_path, ''), d.title
FROM chunks AS c
JOIN documents AS d ON d.document_id = c.document_id
WHERE d.status = 'indexed';

CREATE TRIGGER IF NOT EXISTS chunks_fts_after_insert
AFTER INSERT ON chunks
BEGIN
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT NEW.rowid, NEW.chunk_id, NEW.document_id, NEW.text,
           COALESCE(NEW.section_path, ''), d.title
    FROM documents AS d
    WHERE d.document_id = NEW.document_id AND d.status = 'indexed';
    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', NEW.chunk_id, 'add', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_after_update
AFTER UPDATE ON chunks
BEGIN
    DELETE FROM chunk_fts WHERE rowid = OLD.rowid;
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT NEW.rowid, NEW.chunk_id, NEW.document_id, NEW.text,
           COALESCE(NEW.section_path, ''), d.title
    FROM documents AS d
    WHERE d.document_id = NEW.document_id AND d.status = 'indexed';
    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', NEW.chunk_id, 'update', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_after_delete
AFTER DELETE ON chunks
BEGIN
    DELETE FROM chunk_fts WHERE rowid = OLD.rowid;
    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    ) VALUES (
        lower(hex(randomblob(16))), 'chunk', OLD.chunk_id, 'delete', '{}',
        'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    );
END;

CREATE TRIGGER IF NOT EXISTS documents_fts_after_title_update
AFTER UPDATE OF title, status ON documents
WHEN OLD.title IS NOT NEW.title OR OLD.status IS NOT NEW.status
BEGIN
    DELETE FROM chunk_fts
    WHERE rowid IN (SELECT rowid FROM chunks WHERE document_id = NEW.document_id);
    INSERT INTO chunk_fts (rowid, chunk_id, document_id, text, section_path, title)
    SELECT c.rowid, c.chunk_id, c.document_id, c.text,
           COALESCE(c.section_path, ''), NEW.title
    FROM chunks AS c
    WHERE c.document_id = NEW.document_id AND NEW.status = 'indexed';
END;

CREATE TRIGGER IF NOT EXISTS documents_vector_metadata_after_update
AFTER UPDATE OF title, relative_path, source_type, status, metadata_json ON documents
WHEN OLD.title IS NOT NEW.title
  OR OLD.relative_path IS NOT NEW.relative_path
  OR OLD.source_type IS NOT NEW.source_type
  OR OLD.status IS NOT NEW.status
  OR OLD.metadata_json IS NOT NEW.metadata_json
BEGIN
    INSERT INTO index_jobs (
        job_id, object_type, object_id, operation, payload_json,
        status, attempts, max_attempts, created_at, updated_at
    )
    SELECT lower(hex(randomblob(16))), 'chunk', c.chunk_id, 'update', '{}',
           'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
           strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    FROM chunks AS c
    WHERE c.document_id = NEW.document_id;
END;

INSERT INTO index_jobs (
    job_id, object_type, object_id, operation, payload_json,
    status, attempts, max_attempts, created_at, updated_at
)
SELECT lower(hex(randomblob(16))), 'chunk', c.chunk_id, 'add', '{}',
       'queued', 0, 5, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
       strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
FROM chunks AS c
JOIN documents AS d ON d.document_id = c.document_id
WHERE d.status = 'indexed';
"""

_SCHEMA_V4 = """
CREATE TABLE memory_write_ops (
    idempotency_key TEXT PRIMARY KEY CHECK (length(idempotency_key) > 0),
    request_hash TEXT NOT NULL CHECK (length(request_hash) = 64),
    memory_id TEXT NOT NULL UNIQUE REFERENCES memory_facts(memory_id),
    markdown_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (markdown_status IN ('pending', 'synced', 'failed')),
    markdown_path TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX memory_write_ops_sync ON memory_write_ops(markdown_status, updated_at);
"""

_REQUIRED_TABLES = frozenset(
    {
        "documents", "chunks", "entities", "memory_facts", "memory_links", "index_jobs",
        "legacy_import_batches", "legacy_import_records", "legacy_import_conflicts",
        "memory_write_ops",
    }
)
_REQUIRED_TABLES_V1 = frozenset(
    {"documents", "chunks", "entities", "memory_facts", "memory_links", "index_jobs"}
)


__all__ = [
    "APPLICATION_ID",
    "BUSY_TIMEOUT_MS",
    "DATABASE_NAME",
    "DOCUMENT_SOURCE_TYPES",
    "FACT_STATUSES",
    "FACT_TYPES",
    "INDEX_OBJECT_TYPES",
    "INDEX_OPERATIONS",
    "Chunk",
    "DataDirectoryError",
    "DataPathError",
    "Document",
    "Entity",
    "FTSResult",
    "IndexJob",
    "LegacyStageResult",
    "MemoryFact",
    "MemoryLink",
    "MemoryRepository",
    "MissingRecordError",
    "RecordConflictError",
    "RepositoryError",
    "SCHEMA_VERSION",
    "SchemaError",
    "fts5_runtime_available",
    "get_data_dir",
    "normalize_name",
]
