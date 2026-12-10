# SQLite Migration Report

## Root cause

A v1 database could retain or encounter `memory_write_ops` while `_apply_migrations()` unconditionally executed `_SCHEMA_V4`. This is not a correct use of `IF NOT EXISTS`; the failure exposed inconsistent migration-state assumptions:

- schema version could disagree with physical objects,
- v1 test data was downgraded while retaining v4-era objects,
- v4 migration did not verify or preserve an existing table,
- migration scripts used independent `executescript()` blocks,
- a successful object creation could precede the next migration step.

The confirmed failing path was v1/v4-shape inconsistency followed by v4 SQL. No existing records need to be deleted to repair it.

## Implemented mechanism

[mikoni_sqlite.py](../mikoni_sqlite.py) now uses state-aware migration helpers:

- `_run_migration()` verifies the starting `PRAGMA user_version` before executing SQL,
- each migration updates `PRAGMA user_version` only in the same migration script,
- SQL failure calls `connection.rollback()` explicitly,
- v2 checks all legacy-import tables and rejects partial v2 state explicitly,
- v3 verifies or repairs `chunk_fts` and trigger objects,
- v4 verifies existing `memory_write_ops` columns and does not recreate it,
- missing v4 creates `_SCHEMA_V4` once,
- reinitialization at the current version performs no migration SQL.

This is not a blind `IF NOT EXISTS` implementation. Existing objects are inspected before reuse or creation.

## Changed functions

- `MemoryRepository._apply_migrations`
- `MemoryRepository._run_migration`
- `MemoryRepository._ensure_migration_tables`
- `MemoryRepository._verify_fts_schema`
- `MemoryRepository._verify_memory_write_ops`
- `MemoryRepository._missing_fts_triggers`
- `MemoryRepository._table_exists`

## Verified scenarios

The following temporary-database tests passed in Python 3.11:

- v1→latest migration preserves an existing document,
- v1→latest migration repairs missing FTS and v4 objects,
- reinitialization does not duplicate migration objects,
- v3→v4 failure rolls back created objects and leaves schema version 3,
- reinitialization preserves existing document and fact data.

## Rollback behavior

Before a migration stage:

1. `_run_migration()` verifies `user_version`,
2. `BEGIN IMMEDIATE` starts the stage,
3. migration SQL and version update run together,
4. SQL error triggers explicit rollback,
5. `COMMIT` occurs only after SQL succeeds.

The rollback test confirms that a marker table created before a simulated SQL failure is removed and `user_version` remains 3.

## Full verification

The isolated Python 3.12 environment completed:

- `pytest`: 157 passed, 1 skipped,
- `unittest`: 158 tests run, 0 failures, 1 skipped,
- migration, FTS5, ChromaDB, retrieval, memory, and legacy-import suites passed.

## Limitations

- partial v2 schema state is reported as inconsistent rather than repaired,
- partial v3 state is repaired for FTS/triggers,
- partial v4 state with missing required columns is reported as inconsistent,
- unknown future schema versions remain explicitly rejected.
