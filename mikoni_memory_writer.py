"""Explicit, validated writes of prepared memory drafts to Mikoni storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from mikoni_obsidian import load_vault_config
from mikoni_sqlite import FACT_TYPES, MemoryRepository, SchemaError, _utc_now

_SECRET_RE = re.compile(
    r"(?i)(?:\b(?:password|passwd|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|secret|private[_ -]?key)\b\s*[:=]\s*|\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b)"
)
_SENSITIVE_RE = re.compile(
    r"(?i)\b(?:social security|ssn|credit card|card number|medical diagnosis|health condition|bank account|passport number)\b"
)
_MAX_FIELD = 10_000
_MAX_TAGS = 50


class DraftValidationError(ValueError):
    """A safe-to-report, machine-readable invalid draft error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class MemoryDraft:
    subject: str
    predicate: str
    value: str
    memory_type: str
    source: str | None = None
    source_ref: str | None = None
    observed_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float | None = None
    evidence: str | None = None
    user_confirmed: bool = False
    supersedes_fact_id: str | None = None
    idempotency_key: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "MemoryDraft":
        if not isinstance(data, dict):
            raise DraftValidationError("invalid_shape", "Draft must be a JSON object")
        allowed = set(cls.__dataclass_fields__)
        extra = set(data) - allowed
        if extra:
            raise DraftValidationError("unknown_fields", "Draft contains unsupported fields")
        if "tags" in data and isinstance(data["tags"], list):
            data = {**data, "tags": tuple(data["tags"])}
        try:
            return cls(**data)
        except (TypeError, ValueError) as error:
            raise DraftValidationError("invalid_shape", "Draft has invalid fields") from error


@dataclass(frozen=True, slots=True)
class WriteResult:
    status: str
    memory_id: str | None
    reason: str
    matches: tuple[str, ...] = ()
    markdown_status: str | None = None


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def _parse_date(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DraftValidationError("invalid_date", f"{field_name} must be ISO 8601")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as error:
        raise DraftValidationError("invalid_date", f"{field_name} must be ISO 8601") from error
    if parsed.tzinfo is None:
        raise DraftValidationError("invalid_date", f"{field_name} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def validate_draft(draft: MemoryDraft) -> None:
    sensitive_content = " ".join(str(getattr(draft, name, "")) for name in ("subject", "predicate", "value", "evidence"))
    if _SENSITIVE_RE.search(sensitive_content) and draft.user_confirmed is not True:
        raise DraftValidationError("confirmation_required", "Sensitive personal data requires explicit confirmation")
    for name in ("subject", "predicate", "value", "memory_type"):
        value = getattr(draft, name)
        if not isinstance(value, str) or not value.strip():
            raise DraftValidationError("required", f"{name} must be a non-empty string")
        if len(value) > _MAX_FIELD:
            raise DraftValidationError("too_long", f"{name} exceeds the allowed length")
        if _SECRET_RE.search(value):
            raise DraftValidationError("secret_detected", "Draft appears to contain a credential")
    if draft.memory_type not in FACT_TYPES:
        raise DraftValidationError("invalid_type", "memory_type is not supported by this repository")
    if draft.confidence is not None and (
        isinstance(draft.confidence, bool) or not isinstance(draft.confidence, (int, float))
        or not 0 <= draft.confidence <= 1
    ):
        raise DraftValidationError("invalid_confidence", "confidence must be between 0 and 1")
    if not isinstance(draft.user_confirmed, bool):
        raise DraftValidationError("invalid_confirmation", "user_confirmed must be boolean")
    if not isinstance(draft.tags, (tuple, list)) or len(draft.tags) > _MAX_TAGS or any(not isinstance(tag, str) or not tag.strip() or len(tag) > 100 for tag in draft.tags):
        raise DraftValidationError("invalid_tags", "tags must be short non-empty strings")
    for name in ("source", "source_ref", "evidence", "idempotency_key", "supersedes_fact_id"):
        value = getattr(draft, name)
        if value is not None and (not isinstance(value, str) or len(value) > _MAX_FIELD):
            raise DraftValidationError("invalid_field", f"{name} must be a short string")
        if value is not None and _SECRET_RE.search(value):
            raise DraftValidationError("secret_detected", "Draft appears to contain a credential")
    for name in ("observed_at", "valid_from", "valid_to"):
        _parse_date(getattr(draft, name), name)
    if draft.valid_from and draft.valid_to and _parse_date(draft.valid_from, "valid_from") > _parse_date(draft.valid_to, "valid_to"):
        raise DraftValidationError("invalid_date_range", "valid_from must not follow valid_to")
    try:
        json.dumps({"tags": list(draft.tags), "evidence": draft.evidence}, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise DraftValidationError("not_serializable", "Draft cannot be safely serialized") from error


class MemoryWriter:
    def __init__(self, repository: MemoryRepository):
        self.repository = repository

    def _matches(self, draft: MemoryDraft) -> tuple[str, list[str]]:
        rows = self.repository.list_memory_facts(limit=100000)
        exact: list[str] = []
        conflicts: list[str] = []
        possible: list[str] = []
        words = set(re.findall(r"\w+", " ".join((draft.subject, draft.predicate, draft.value)).casefold()))
        for row in rows:
            if (_norm(row.subject or "") == _norm(draft.subject)
                and _norm(row.relation or "") == _norm(draft.predicate)
                and _norm(row.value or "") == _norm(draft.value)):
                exact.append(row.memory_id)
            elif (_norm(row.subject or "") == _norm(draft.subject)
                  and _norm(row.relation or "") == _norm(draft.predicate)
                  and _norm(row.value or "") != _norm(draft.value)):
                conflicts.append(row.memory_id)
            else:
                other = set(re.findall(r"\w+", " ".join((row.subject or "", row.relation or "", row.value or "")).casefold()))
                if words and len(words & other) / len(words | other) >= 0.55:
                    possible.append(row.memory_id)
        if exact:
            return "duplicate", exact
        if conflicts:
            return "conflict", conflicts
        return ("possible_duplicate", possible) if possible else ("created", [])

    def preview_save(self, draft: MemoryDraft) -> WriteResult:
        validate_draft(draft)
        status, matches = self._matches(draft)
        reasons = {"duplicate": "normalized exact match", "conflict": "same subject/predicate has a different value", "possible_duplicate": "high token overlap; review required", "created": "no existing match"}
        return WriteResult(status, None, reasons[status], tuple(matches))

    def find_duplicates(self, draft: MemoryDraft) -> WriteResult:
        """Return exact or review-only possible duplicate candidates."""
        validate_draft(draft)
        status, matches = self._matches(draft)
        return WriteResult(status, None, "normalized exact match" if status == "duplicate" else "candidate requires review" if matches else "no existing match", tuple(matches))

    def save_memory(self, draft: MemoryDraft, *, sync_markdown: bool = True) -> WriteResult:
        validate_draft(draft)
        if self.repository.schema_version() != 4:
            raise SchemaError("Memory writes require schema version 4; run the explicit migration command")
        now = _utc_now()
        memory_id = "fact-" + uuid.uuid4().hex
        request_hash = hashlib.sha256(json.dumps(asdict(draft), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        metadata = {"source_ref": draft.source_ref, "observed_at": draft.observed_at,
                    "evidence": draft.evidence, "user_confirmed": draft.user_confirmed,
                    "tags": list(draft.tags), "writer_version": 1}
        status = "active" if draft.user_confirmed else "proposed"
        result_status = "created"
        reason = "new prepared fact"
        with self.repository._transaction() as connection:
            if draft.idempotency_key:
                row = connection.execute("SELECT memory_id, request_hash, markdown_status FROM memory_write_ops WHERE idempotency_key = ?", (draft.idempotency_key,)).fetchone()
                if row:
                    if row["request_hash"] != request_hash:
                        raise DraftValidationError("idempotency_conflict", "idempotency_key was already used for different memory data")
                    return WriteResult("duplicate", row["memory_id"], "idempotency key already processed", (), row["markdown_status"])
            rows = connection.execute("SELECT memory_id, subject, relation, value, status FROM memory_facts").fetchall()
            exact = [r for r in rows if _norm(r["subject"] or "") == _norm(draft.subject) and _norm(r["relation"] or "") == _norm(draft.predicate) and _norm(r["value"] or "") == _norm(draft.value)]
            if exact:
                return WriteResult("duplicate", exact[0]["memory_id"], "normalized exact match", tuple(r["memory_id"] for r in exact))
            conflicts = [r for r in rows if _norm(r["subject"] or "") == _norm(draft.subject) and _norm(r["relation"] or "") == _norm(draft.predicate)]
            possible = list(conflicts)
            if not conflicts:
                words = set(re.findall(r"\w+", " ".join((draft.subject, draft.predicate, draft.value)).casefold()))
                for row in rows:
                    tokens = set(re.findall(r"\w+", " ".join(str(row[k] or "") for k in ("subject", "relation", "value")).casefold()))
                    if words and len(words & tokens) / max(1, len(words | tokens)) >= .55:
                        possible.append(row)
            previous = None
            if draft.supersedes_fact_id:
                previous = connection.execute("SELECT * FROM memory_facts WHERE memory_id = ?", (draft.supersedes_fact_id,)).fetchone()
                if not draft.user_confirmed or previous is None or _norm(previous["subject"] or "") != _norm(draft.subject) or _norm(previous["relation"] or "") != _norm(draft.predicate) or previous["status"] not in {"active", "proposed"}:
                    raise DraftValidationError("invalid_supersedes", "supersedes_fact_id does not identify a replaceable matching fact")
            elif conflicts:
                result_status, reason = "conflict", "same subject/predicate with a different value; manual review required"
                status = "proposed"
            elif possible:
                result_status, reason = "possible_duplicate", "high token overlap; stored for review without merging"
                status = "proposed"
            if result_status in {"conflict", "possible_duplicate"}:
                metadata["review_status"] = result_status
                metadata["review_matches"] = [row["memory_id"] for row in possible]
                metadata["review_reason"] = reason
            self.repository._insert_fact(connection, memory_id=memory_id, text=f"{draft.subject.strip()} {draft.predicate.strip()} {draft.value.strip()}", fact_type=draft.memory_type, status=status, supersedes_memory_id=draft.supersedes_fact_id, subject=draft.subject.strip(), relation=draft.predicate.strip(), value=draft.value.strip(), source_type=draft.source, source_event_id=draft.source_ref, confidence=draft.confidence, approved_at=now if draft.user_confirmed else None, valid_from=_parse_date(draft.valid_from, "valid_from"), valid_to=_parse_date(draft.valid_to, "valid_to"), metadata=metadata)
            if previous is not None:
                connection.execute("UPDATE memory_facts SET status='superseded', updated_at=? WHERE memory_id=?", (now, draft.supersedes_fact_id))
                connection.execute("INSERT INTO memory_links (link_id,source_type,source_id,target_type,target_id,relation_type,metadata_json,created_at) VALUES (?,?,?,?,?,?,?,?)", (f"supersedes:{memory_id}", "fact", memory_id, "fact", draft.supersedes_fact_id, "supersedes", "{}", now))
                result_status = "superseded"
            connection.execute("INSERT INTO memory_write_ops (idempotency_key,request_hash,memory_id,markdown_status,updated_at) VALUES (?,?,?,?,?)", (draft.idempotency_key or f"internal:{memory_id}", request_hash, memory_id, "pending", now))
        sync_status = self._sync_one(memory_id) if sync_markdown else "pending"
        if sync_status in {"failed", "pending"}:
            reason += "; Markdown synchronization pending or failed"
        return WriteResult(result_status, memory_id, reason, tuple(r["memory_id"] for r in possible), sync_status)

    def _sync_one(self, memory_id: str) -> str:
        with self.repository._connection() as connection:
            row = connection.execute("SELECT f.*, o.idempotency_key FROM memory_facts f JOIN memory_write_ops o ON o.memory_id=f.memory_id WHERE f.memory_id=?", (memory_id,)).fetchone()
        if not row:
            return "pending"
        try:
            config = load_vault_config(data_dir=self.repository.data_dir)
            allowed = (config.vault_root / "Mikoni" / "Memory")
            if allowed.is_symlink():
                raise OSError("managed directory cannot be a symlink")
            allowed.mkdir(parents=True, exist_ok=True)
            root = allowed.resolve(strict=True)
            if root != allowed.resolve() or root.parent.parent != config.vault_root:
                raise OSError("managed path escaped the configured Vault")
            target = root / f"{memory_id}.md"
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise OSError("unsafe managed target")
            content = self._markdown(row)
            target_owned = target.exists()
            if target_owned:
                old = target.read_text(encoding="utf-8")
                if "managed_by: Mikoni" not in old or f"fact_id: {memory_id}" not in old:
                    raise OSError("refusing to overwrite an unmanaged Markdown file")
            temp = root / f".{memory_id}.{uuid.uuid4().hex}.tmp"
            try:
                with temp.open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                if target_owned:
                    if (not target.exists() or target.is_symlink()
                            or "managed_by: Mikoni" not in target.read_text(encoding="utf-8")
                            or f"fact_id: {memory_id}" not in target.read_text(encoding="utf-8")):
                        raise OSError("managed target changed during synchronization")
                    os.replace(temp, target)
                else:
                    # Hard-link creation is atomic and fails if another file appeared.
                    os.link(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            sync_status, relative, error = "synced", target.relative_to(config.vault_root).as_posix(), None
        except Exception as exc:
            sync_status, relative, error = "failed", None, type(exc).__name__
        with self.repository._transaction() as connection:
            connection.execute("UPDATE memory_write_ops SET markdown_status=?, markdown_path=?, last_error=?, updated_at=? WHERE memory_id=?", (sync_status, relative, error, _utc_now(), memory_id))
        return sync_status

    @staticmethod
    def _markdown(row: Any) -> str:
        metadata = json.loads(row["metadata_json"])
        fm = {
            "managed_by": "Mikoni", "fact_id": row["memory_id"],
            "memory_type": row["fact_type"], "status": row["status"],
            "created_at": row["created_at"], "observed_at": metadata.get("observed_at"),
            "valid_from": row["valid_from"], "valid_to": row["valid_to"],
            "source": row["source_type"], "source_ref": row["source_event_id"],
            "confidence": row["confidence"], "supersedes_fact_id": row["supersedes_memory_id"],
            "user_confirmed": metadata.get("user_confirmed"), "tags": metadata.get("tags", []),
        }
        return "---\n" + yaml.safe_dump(fm, allow_unicode=True, sort_keys=True, default_flow_style=False).rstrip() + "\n---\n\n" + "# " + str(row["subject"]).replace("\n", " ") + "\n\n> " + json.dumps(str(row["text"]), ensure_ascii=False) + "\n"

    def sync_pending_markdown(self, *, limit: int = 1000) -> dict[str, int]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if self.repository.schema_version() != 4:
            raise SchemaError("Markdown synchronization requires schema version 4")
        with self.repository._connection() as connection:
            rows = connection.execute("SELECT memory_id FROM memory_write_ops WHERE markdown_status IN ('pending','failed') ORDER BY updated_at LIMIT ?", (limit,)).fetchall()
        counts = {"synced": 0, "failed": 0}
        for row in rows:
            counts[self._sync_one(row["memory_id"])] += 1
        return counts


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--preview")
    mode.add_argument("--commit")
    mode.add_argument("--sync-markdown", action="store_true")
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    if (args.commit is not None or args.sync_markdown) and not args.data_dir and not os.environ.get("MIKONI_DATA_DIR", "").strip():
        parser.error("mutating commands require --data-dir or explicit MIKONI_DATA_DIR")
    repo = MemoryRepository(args.data_dir) if args.data_dir else MemoryRepository()
    if args.check:
        version = repo.schema_version()
        print(json.dumps({"database_path": str(repo.database_path), "schema_version": version, "compatible": version == 4}, ensure_ascii=False))
        return 0 if version == 4 else 2
    writer = MemoryWriter(repo)
    if args.sync_markdown:
        try:
            print(json.dumps(writer.sync_pending_markdown(), ensure_ascii=False))
            return 0
        except (SchemaError, ValueError) as exc:
            print(json.dumps({"status": "rejected", "message": str(exc)}, ensure_ascii=False))
            return 2
    try:
        raw = json.loads(args.preview or args.commit)
        draft = MemoryDraft.from_mapping(raw)
        result = writer.preview_save(draft) if args.preview is not None else writer.save_memory(draft)
        print(json.dumps({"status": result.status, "memory_id": result.memory_id, "reason": result.reason, "matches": result.matches, "markdown_status": result.markdown_status}, ensure_ascii=False))
        return 0
    except (ValueError, SchemaError) as exc:
        print(json.dumps({"status": "rejected", "error": getattr(exc, "code", "storage_error"), "message": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["DraftValidationError", "MemoryDraft", "MemoryWriter", "WriteResult", "validate_draft"]
