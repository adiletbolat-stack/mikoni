"""Read-only inventory and isolated staging for legacy Mikoni SQLite data."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from mikoni_paths import get_data_dir
from mikoni_sqlite import DATABASE_NAME, MemoryRepository, SchemaError

_FACT_REQUIRED = ("entity", "predicate", "value")
_EXPECTED_FACT_FIELDS = {
    "entity", "predicate", "value", "source", "status", "confirmations", "updated_at"
}


class LegacyImportError(RuntimeError):
    """Raised when a legacy database cannot be safely inspected or staged."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_identity(source: Path) -> str:
    return _digest(os.path.normcase(str(source.resolve())).encode("utf-8"))


def _file_fingerprint(source: Path) -> str:
    digest = hashlib.sha256()
    for candidate in (source, Path(f"{source}-wal")):
        digest.update(candidate.name.encode("utf-8"))
        if not candidate.exists():
            digest.update(b"\0missing")
            continue
        with candidate.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _sqlite_json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__sqlite_blob_base64__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        return {"__sqlite_nonfinite_float__": repr(value)}
    return value


def _quoted(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _read_only_connection(source: Path) -> sqlite3.Connection:
    uri = source.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        return connection
    except sqlite3.Error as error:
        raise LegacyImportError("Cannot open legacy SQLite source read-only") from error


def _table_schema(
    connection: sqlite3.Connection, table: str
) -> tuple[
    list[dict[str, Any]], list[str], list[list[str]], list[dict[str, Any]]
]:
    columns = [
        dict(row)
        for row in connection.execute(f"PRAGMA table_info({_quoted(table)})")
    ]
    primary_key = [
        column["name"]
        for column in sorted(columns, key=lambda item: item["pk"])
        if column["pk"]
    ]
    unique_keys: list[list[str]] = []
    indexes: list[dict[str, Any]] = []
    for index in connection.execute(f"PRAGMA index_list({_quoted(table)})"):
        details = [
            dict(row)
            for row in connection.execute(
                f"PRAGMA index_info({_quoted(index['name'])})"
            )
        ]
        names = [item["name"] for item in details if item["name"] is not None]
        if index["unique"]:
            unique_keys.append(names)
        indexes.append(
            {
                "name": index["name"],
                "unique": bool(index["unique"]),
                "origin": index["origin"],
                "columns": names,
            }
        )
    return columns, primary_key, unique_keys, indexes


def _value_label(value: Any) -> str:
    value = _sqlite_json_value(value)
    if value is None:
        return "<NULL>"
    if isinstance(value, (dict, list)):
        return _canonical_json(value)
    return str(value)


def _timestamp_value(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _safe_normalized_fact(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "entity": " ".join(str(row["entity"]).casefold().split()),
        "predicate": " ".join(str(row["predicate"]).casefold().split()),
        "value": " ".join(str(row["value"]).casefold().split()),
    }


def inspect_legacy_database(source_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inventory a SQLite source without opening it for writes or returning facts."""
    source = Path(source_path).expanduser()
    if not source.is_file():
        raise LegacyImportError("Legacy SQLite source file does not exist")
    source = source.resolve()
    fingerprint_before = _file_fingerprint(source)
    connection = _read_only_connection(source)
    try:
        table_names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        tables: dict[str, Any] = {}
        records: list[dict[str, Any]] = []
        total_rows = 0
        valid_rows = 0
        incomplete_rows = 0
        malformed_rows = 0
        exact_fact_keys: Counter[str] = Counter()
        fact_timestamps: list[float] = []
        invalid_fact_timestamps = 0
        fact_entities: set[str] = set()
        fact_predicates: set[str] = set()
        fact_values: set[str] = set()
        fact_entity_predicates: set[str] = set()
        source_status_counts: Counter[str] = Counter()
        status_confirmation_counts: Counter[str] = Counter()
        distributions: dict[str, dict[str, dict[str, int]]] = {}

        for table in table_names:
            columns, primary_key, unique_keys, indexes = _table_schema(connection, table)
            column_names = [column["name"] for column in columns]
            cursor = connection.execute(f"SELECT * FROM {_quoted(table)}")
            rows = cursor.fetchall()
            row_count = len(rows)
            total_rows += row_count
            expected_missing = (
                sorted(_EXPECTED_FACT_FIELDS - set(column_names))
                if table == "fact_versions"
                else []
            )
            required_columns = {
                column["name"] for column in columns if column["notnull"]
            }
            if table == "fact_versions":
                required_columns.update(
                    name for name in _FACT_REQUIRED if name in column_names
                )

            column_types = Counter()
            source_distribution: Counter[str] = Counter()
            status_distribution: Counter[str] = Counter()
            confirmations_distribution: Counter[str] = Counter()
            empty_required = 0
            unstageable = 0

            for row in rows:
                data = dict(row)
                for name, value in data.items():
                    column_types[f"{name}:{type(value).__name__}"] += 1
                missing_values = [
                    name for name in required_columns
                    if data.get(name) is None
                    or (isinstance(data.get(name), str) and not data[name].strip())
                ]
                row_incomplete = bool(missing_values or expected_missing)
                if row_incomplete:
                    empty_required += 1
                    incomplete_rows += 1

                source_value = data.get("source")
                status_value = data.get("status")
                confirmations_value = data.get("confirmations")
                if "source" in data:
                    source_distribution[_value_label(source_value)] += 1
                if "status" in data:
                    status_distribution[_value_label(status_value)] += 1
                if "confirmations" in data:
                    confirmations_distribution[_value_label(confirmations_value)] += 1
                if table == "fact_versions":
                    if source_value is not None and status_value is not None:
                        source_status_counts[
                            f"{_value_label(source_value)} / {_value_label(status_value)}"
                        ] += 1
                    if status_value is not None and confirmations_value is not None:
                        status_confirmation_counts[
                            f"{_value_label(status_value)} / "
                            f"{_value_label(confirmations_value)}"
                        ] += 1

                row_malformed = not primary_key
                if not primary_key:
                    unstageable += 1
                    malformed_rows += 1
                else:
                    pk_values = {name: _sqlite_json_value(data.get(name)) for name in primary_key}
                    if any(data.get(name) is None for name in primary_key):
                        row_malformed = True
                        unstageable += 1
                        malformed_rows += 1
                    else:
                        raw_values = {
                            name: _sqlite_json_value(value)
                            for name, value in data.items()
                        }
                        raw_json = _canonical_json(raw_values)
                        pk_json = _canonical_json(pk_values)
                        normalized = (
                            _safe_normalized_fact(data)
                            if table == "fact_versions"
                            and all(name in data for name in _FACT_REQUIRED)
                            and all(data[name] is not None for name in _FACT_REQUIRED)
                            else {}
                        )
                        if normalized:
                            exact_fact_keys[_canonical_json(normalized)] += 1
                            fact_entities.add(normalized["entity"])
                            fact_predicates.add(normalized["predicate"])
                            fact_values.add(normalized["value"])
                            fact_entity_predicates.add(
                                _canonical_json(
                                    [normalized["entity"], normalized["predicate"]]
                                )
                            )
                        timestamp = _timestamp_value(data.get("updated_at"))
                        if table == "fact_versions" and timestamp is not None:
                            fact_timestamps.append(timestamp)
                        elif table == "fact_versions":
                            invalid_fact_timestamps += 1
                        source_db_id = _source_identity(source)
                        source_hash = _digest(raw_json.encode("utf-8"))
                        records.append(
                            {
                                "source_table": table,
                                "source_pk_json": pk_json,
                                "source_hash": source_hash,
                                "source_json": raw_json,
                                "normalized_json": _canonical_json(normalized),
                                "proposed_classification": (
                                    "legacy_fact_candidate"
                                    if table == "fact_versions"
                                    else "legacy_record_unclassified"
                                ),
                                "review_status": "pending_review",
                                "record_id": _digest(
                                    f"{source_db_id}\0{table}\0{pk_json}".encode("utf-8")
                                ),
                                "metadata": {
                                    "source_primary_key_columns": primary_key,
                                },
                            }
                        )
                if not row_incomplete and not row_malformed:
                    valid_rows += 1

            distributions[table] = {
                "source": dict(source_distribution),
                "status": dict(status_distribution),
                "confirmations": dict(confirmations_distribution),
            }
            tables[table] = {
                "columns": [
                    {
                        "name": column["name"],
                        "declared_type": column["type"],
                        "not_null": bool(column["notnull"]),
                        "default": column["dflt_value"],
                        "primary_key_order": column["pk"],
                    }
                    for column in columns
                ],
                "primary_key": primary_key,
                "unique_keys": unique_keys,
                "indexes": indexes,
                "row_count": row_count,
                "empty_required_rows": empty_required,
                "unstageable_rows": unstageable,
                "missing_expected_fact_fields": expected_missing,
                "sqlite_value_types": dict(column_types),
            }

        if _file_fingerprint(source) != fingerprint_before:
            raise LegacyImportError(
                "Legacy source changed during inspection; no consistent snapshot is available"
            )
        duplicate_keys = sum(count - 1 for count in exact_fact_keys.values() if count > 1)
        return {
            "source_name": source.name,
            "source_db_id": _source_identity(source),
            "source_fingerprint": fingerprint_before,
            "tables": tables,
            "table_names": table_names,
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "processable_rows": len(records),
            "incomplete_rows": incomplete_rows,
            "malformed_rows": malformed_rows,
            "potential_exact_fact_duplicates": duplicate_keys,
            "fact_semantic_aggregates": {
                "distinct_entities": len(fact_entities),
                "distinct_predicates": len(fact_predicates),
                "distinct_values": len(fact_values),
                "distinct_exact_triples": len(exact_fact_keys),
                "distinct_entity_predicate_pairs": len(fact_entity_predicates),
                "source_status_counts": dict(source_status_counts),
                "status_confirmations_counts": dict(status_confirmation_counts),
                "unparseable_updated_at_rows": invalid_fact_timestamps,
            },
            "fact_updated_at_range": (
                {
                    "min_epoch": min(fact_timestamps),
                    "max_epoch": max(fact_timestamps),
                    "min_utc": datetime.fromtimestamp(
                        min(fact_timestamps), timezone.utc
                    ).isoformat(),
                    "max_utc": datetime.fromtimestamp(
                        max(fact_timestamps), timezone.utc
                    ).isoformat(),
                }
                if fact_timestamps
                else None
            ),
            "distributions": distributions,
            "records": records,
        }
    except sqlite3.Error as error:
        raise LegacyImportError("Cannot inspect legacy SQLite schema or rows") from error
    finally:
        connection.close()


def _ensure_safe_data_path(path: Path, data_root: Path) -> None:
    resolved = path.resolve()
    root = data_root.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise LegacyImportError(
            "Target and report paths must remain inside Mikoni's configured data directory"
        ) from error
    if any((parent / ".obsidian").is_dir() for parent in (resolved, *resolved.parents)):
        raise LegacyImportError("Target and report paths must be outside Obsidian Vaults")


def _render_report(
    inventory: Mapping[str, Any],
    batch_id: str,
    staging_result: Mapping[str, Any] | None,
) -> str:
    lines = [
        "# Legacy SQLite inventory and import report",
        "",
        f"- Batch ID: `{batch_id}`",
        f"- Source file: `{inventory['source_name']}`",
        f"- Source identity (SHA-256): `{inventory['source_db_id']}`",
        f"- Source fingerprint (SHA-256): `{inventory['source_fingerprint']}`",
        (
            "- Mode: staging; snapshots were written only to legacy staging tables."
            if staging_result is not None
            else "- Mode: dry-run; no database was written."
        ),
        "",
        "## Table inventory",
        "",
        "| Table | Rows | Primary key | Unique keys | Missing expected fact fields |",
        "|---|---:|---|---|---|",
    ]
    for table, details in inventory["tables"].items():
        unique_keys = ", ".join(
            "(" + ", ".join(key) + ")" for key in details["unique_keys"]
        ) or "none"
        lines.append(
            f"| `{table}` | {details['row_count']} | "
            f"{', '.join(details['primary_key']) or 'none'} | {unique_keys} | "
            f"{', '.join(details['missing_expected_fact_fields']) or 'none'} |"
        )
    lines.extend(
        [
            "",
            "## Data-quality aggregates",
            "",
            f"- Total rows: {inventory['total_rows']}",
            f"- Complete rows: {inventory['valid_rows']}",
            f"- Rows eligible for snapshot staging: {inventory['processable_rows']}",
            f"- Rows with empty required fields: {inventory['incomplete_rows']}",
            f"- Rows without a stable primary key: {inventory['malformed_rows']}",
            "- Quality counters can overlap when one row has multiple issues.",
            f"- Potential exact normalized fact duplicates: "
            f"{inventory['potential_exact_fact_duplicates']}",
            f"- Distinct normalized entities / predicates / values / "
            f"entity-predicate pairs / exact triples: "
            f"{inventory['fact_semantic_aggregates']['distinct_entities']} / "
            f"{inventory['fact_semantic_aggregates']['distinct_predicates']} / "
            f"{inventory['fact_semantic_aggregates']['distinct_values']} / "
            f"{inventory['fact_semantic_aggregates']['distinct_entity_predicate_pairs']} / "
            f"{inventory['fact_semantic_aggregates']['distinct_exact_triples']}",
            f"- `source`/`status` aggregate: "
            f"`{inventory['fact_semantic_aggregates']['source_status_counts']}`",
            f"- `status`/`confirmations` aggregate: "
            f"`{inventory['fact_semantic_aggregates']['status_confirmations_counts']}`",
            f"- Unparseable `updated_at` rows: "
            f"{inventory['fact_semantic_aggregates']['unparseable_updated_at_rows']}",
            f"- `fact_versions.updated_at` range: "
            f"`{inventory['fact_updated_at_range'] or 'unavailable'}`",
            "",
            "## Source distributions",
            "",
        ]
    )
    for table, distributions in inventory["distributions"].items():
        lines.append(f"### `{table}`")
        for field, values in distributions.items():
            if values:
                lines.append(f"- `{field}`: " + ", ".join(
                    f"`{key}` = {count}" for key, count in sorted(values.items())
                ))
        if not any(distributions.values()):
            lines.append("- No source/status/confirmations columns.")
        lines.append("")
    fields_present = set()
    fact_table = inventory["tables"].get("fact_versions")
    if fact_table:
        fields_present = {column["name"] for column in fact_table["columns"]}
    mapped = sorted(fields_present & _EXPECTED_FACT_FIELDS)
    uninterpreted = sorted(fields_present - _EXPECTED_FACT_FIELDS)
    lines.extend(
        [
            "## Mapping and constraints",
            "",
            f"- Candidate mappings: {', '.join(mapped) or 'none'}.",
            f"- Fields not safely interpreted: {', '.join(uninterpreted) or 'none'}.",
            "- SQLite runtime value types by column: "
            f"`{(fact_table or {}).get('sqlite_value_types', {})}`.",
            "- All source columns are preserved in the staged serialized source snapshot.",
            "- `status`, `confirmations`, and timestamps are preserved as provided; "
            "they are not treated as proof of current validity or trust.",
            "- No semantic deduplication, merging, approval, or promotion is performed.",
            "- Duplicate screening only detects exact normalized entity/predicate/value "
            "triples; semantic similarity remains for human review.",
            "- No records were written to canonical memory, FTS5, or ChromaDB.",
            (
                f"- Staging result: inserted={staging_result['inserted']}, "
                f"unchanged={staging_result['unchanged']}, "
                f"conflicts={staging_result['conflicts']}."
                if staging_result is not None
                else "- No staging import was executed for this dry-run."
            ),
            "- No `memory.json` or other actual JSON archive was found in the "
            "available project during the audit; JSON migration is not implemented.",
            "",
        ]
    )
    return "\n".join(lines)


def run_import(
    source_path: str | os.PathLike[str],
    *,
    stage: bool = False,
    target_path: str | os.PathLike[str] | None = None,
    report_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run dry-run by default, or explicitly stage snapshots into a new repository."""
    source = Path(source_path).expanduser().resolve()
    inventory = inspect_legacy_database(source)
    batch_id = _digest(
        f"{inventory['source_db_id']}\0{inventory['source_fingerprint']}".encode("utf-8")
    )
    data_root = get_data_dir()
    target = (
        Path(target_path).expanduser()
        if target_path is not None
        else data_root / DATABASE_NAME
    )
    target = target.resolve()
    _ensure_safe_data_path(target, data_root)
    default_report = data_root / "legacy_import_reports" / f"{batch_id}.md"
    report = Path(report_path).expanduser() if report_path else default_report
    report = report.resolve()
    _ensure_safe_data_path(report, data_root)
    if report in {source, target}:
        raise LegacyImportError("Report path collides with a database path")
    if stage:
        if target == source:
            raise LegacyImportError("The target database cannot be the legacy source")
        repository = MemoryRepository(target.parent, database_name=target.name)
        repository.initialize()
        result = repository.stage_legacy_import(
            batch_id=batch_id,
            source_db_id=inventory["source_db_id"],
            source_fingerprint=inventory["source_fingerprint"],
            source_name=inventory["source_name"],
            summary={
                key: value for key, value in inventory.items() if key != "records"
            },
            records=inventory["records"],
        )
        inventory["staging_result"] = {
            "inserted": result.inserted,
            "unchanged": result.unchanged,
            "conflicts": result.conflicts,
        }
    else:
        inventory["staging_result"] = None

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        _render_report(inventory, batch_id, inventory["staging_result"]),
        encoding="utf-8",
    )
    return {
        key: value for key, value in inventory.items() if key != "records"
    } | {"batch_id": batch_id, "report_path": str(report)}


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(
        f"{'Staging' if summary.get('staging_result') is not None else 'Dry-run'} summary: "
        f"tables={len(summary['tables'])}, rows={summary['total_rows']}, "
        f"processable={summary['processable_rows']}, "
        f"incomplete={summary['incomplete_rows']}, "
        f"malformed={summary['malformed_rows']}, "
        f"potential_duplicates={summary['potential_exact_fact_duplicates']}"
    )
    print(f"Batch: {summary['batch_id']}")
    print(f"Report: {summary['report_path']}")
    staging = summary.get("staging_result")
    if staging is not None:
        print(
            "Staging: "
            f"inserted={staging['inserted']}, unchanged={staging['unchanged']}, "
            f"conflicts={staging['conflicts']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Legacy SQLite source path")
    parser.add_argument(
        "--target",
        help="New Mikoni database path (must be under MIKONI_DATA_DIR)",
    )
    parser.add_argument(
        "--report",
        help="Report path (must be under MIKONI_DATA_DIR)",
    )
    parser.add_argument(
        "--stage",
        action="store_true",
        help="Explicitly stage snapshots as pending_review records",
    )
    args = parser.parse_args(argv)
    try:
        summary = run_import(
            args.source,
            stage=args.stage,
            target_path=args.target,
            report_path=args.report,
        )
    except (LegacyImportError, SchemaError, OSError, ValueError) as error:
        print(f"Legacy import failed: {error}", file=sys.stderr)
        return 2
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
