"""Read-only Obsidian Markdown indexing for Mikoni's standalone memory store."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote

import yaml

from mikoni_paths import get_data_dir
from mikoni_sqlite import (
    DATABASE_NAME,
    Chunk,
    DataPathError,
    Document,
    MemoryRepository,
    RepositoryError,
)

DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".obsidian", ".trash", ".git", ".svn", ".cache", "node_modules",
        "attachments", "attachment", "assets", "templates", "template",
        "temp", "tmp", "trash",
    }
)
FRONTMATTER_PROPERTIES = (
    "title", "aliases", "tags", "id", "created", "updated", "ai_index",
    "ai_exclude",
)
WIKILINK_RE = re.compile(r"\[\[([^\]\r\n]+)\]\]")
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
CODE_MASK_RE = re.compile(r"(`+)[^\n]*?\1")
MEMORY_RELATIVE_PATH = ("Mikoni", "Memory")


class ObsidianIndexerError(RuntimeError):
    """Base error for safe Vault configuration and indexing."""


class VaultNotConfiguredError(ObsidianIndexerError):
    """Raised when no Vault path is configured."""


class VaultConfigurationError(ObsidianIndexerError):
    """Raised when Vault configuration is invalid or unsafe."""


@dataclass(frozen=True, slots=True)
class VaultConfig:
    vault_root: Path
    include_dirs: tuple[Path, ...]
    data_dir: Path
    vault_key: str


@dataclass(frozen=True, slots=True)
class WikiLink:
    raw: str
    target: str
    heading: str | None
    display_text: str | None
    section_path: str | None
    line_number: int
    occurrence: int


@dataclass(frozen=True, slots=True)
class ParsedMarkdown:
    relative_path: str
    title: str
    raw_text: str
    content_hash: str
    source_modified_at: str
    frontmatter_raw: str | None
    frontmatter: dict[str, Any]
    frontmatter_error: str | None
    headings: tuple[str, ...]
    chunks: tuple[Chunk, ...]
    wikilinks: tuple[WikiLink, ...]
    excluded_by_frontmatter: bool


@dataclass(frozen=True, slots=True)
class ScanResult:
    scanned_files: int
    changed_documents: int
    unchanged_documents: int
    excluded_documents: int
    missing_documents: int
    chunks_created: int
    resolved_links: int
    unresolved_links: int
    errors: tuple[str, ...]
    complete: bool
    database_path: Path


def _stable_id(prefix: str, value: str) -> str:
    return f"{prefix}-{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _path_document_id(vault_key: str, relative_path: str) -> str:
    return _stable_id(
        "obsidian",
        f"{vault_key}\0{_normalize_key(relative_path)}",
    )


def _frontmatter_document_id(
    vault_key: str, frontmatter_id: Any, source_type: str
) -> str:
    return _stable_id(
        "obsidian-id",
        f"{vault_key}\0{source_type}\0{_normalize_key(str(frontmatter_id))}",
    )


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalize_key(value: str) -> str:
    return " ".join(value.replace("\\", "/").casefold().split())


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _parse_include_dirs(raw: str | None, vault_root: Path) -> tuple[Path, ...]:
    if raw is None or not raw.strip():
        raise VaultConfigurationError(
            "MIKONI_OBSIDIAN_INCLUDE_DIRS must explicitly list allowed directories"
        )
    entries = [entry.strip().strip('"').strip("'") for entry in raw.split(";")]
    if any(not entry for entry in entries):
        raise VaultConfigurationError(
            "Include directories use semicolons and must not contain empty entries"
        )
    roots: list[Path] = []
    seen: set[str] = set()
    for entry in entries:
        windows_path = PureWindowsPath(entry)
        candidate_path = Path(entry.replace("\\", os.sep).replace("/", os.sep))
        if windows_path.drive or windows_path.root or candidate_path.is_absolute():
            raise VaultConfigurationError(
                "Include directories must be relative to the Vault root"
            )
        parts = candidate_path.parts
        if any(part in {"..", ""} for part in parts):
            raise VaultConfigurationError(
                "Include directories cannot contain parent traversal"
            )
        normalized_parts = () if entry in {".", "./", ".\\"} else parts
        candidate = vault_root.joinpath(*normalized_parts).resolve()
        if not _is_relative_to(candidate, vault_root):
            raise VaultConfigurationError(
                "An include directory resolves outside the Vault"
            )
        if not candidate.is_dir():
            raise VaultConfigurationError(
                "An explicitly allowed Vault directory does not exist"
            )
        obsidian_root = (vault_root / ".obsidian").resolve()
        if _is_relative_to(candidate, obsidian_root):
            raise VaultConfigurationError("The Obsidian application directory is excluded")
        key = _normalize_key(candidate.relative_to(vault_root).as_posix())
        if key not in seen:
            roots.append(candidate)
            seen.add(key)
    return tuple(roots)


def load_vault_config(
    environ: Mapping[str, str] | None = None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> VaultConfig:
    """Load and validate Vault configuration without scanning or creating files."""
    variables = os.environ if environ is None else environ
    vault_value = variables.get("MIKONI_OBSIDIAN_VAULT", "").strip()
    if not vault_value:
        raise VaultNotConfiguredError(
            "Set MIKONI_OBSIDIAN_VAULT to configure an Obsidian Vault"
        )
    raw_root = Path(os.path.expandvars(vault_value)).expanduser()
    if not raw_root.is_absolute():
        raise VaultConfigurationError("MIKONI_OBSIDIAN_VAULT must be an absolute path")
    try:
        vault_root = raw_root.resolve(strict=True)
    except OSError as error:
        raise VaultConfigurationError(
            "The configured Obsidian Vault path does not exist or cannot be resolved"
        ) from error
    if not vault_root.is_dir():
        raise VaultConfigurationError("The configured Vault path is not a directory")
    selected_data_dir = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else get_data_dir()
    ).resolve()
    if _is_relative_to(selected_data_dir, vault_root):
        raise VaultConfigurationError(
            "Mikoni's data directory must not be inside the Obsidian Vault"
        )
    include_dirs = _parse_include_dirs(
        variables.get("MIKONI_OBSIDIAN_INCLUDE_DIRS"), vault_root
    )
    vault_key = _hash_text(os.path.normcase(str(vault_root)).casefold())
    return VaultConfig(vault_root, include_dirs, selected_data_dir, vault_key)


def _extract_frontmatter(text: str) -> tuple[str | None, str, dict[str, Any], str | None]:
    if not text.startswith("---"):
        return None, text, {}, None
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return None, text, {}, None
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() in {"---", "..."}:
            closing = index
            break
    if closing is None:
        return None, text, {}, "unclosed_frontmatter"
    raw = "".join(lines[1:closing])
    body = "".join(lines[closing + 1 :])
    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        return raw, body, {}, f"yaml_parse_error:{type(error).__name__}"
    if parsed is None:
        return raw, body, {}, None
    if not isinstance(parsed, dict):
        return raw, body, {}, "frontmatter_root_not_mapping"
    metadata = {str(key): _json_safe(value) for key, value in parsed.items()}
    return raw, body, metadata, None


def _field_list(value: Any) -> list[str]:
    if isinstance(value, str):
        values: Iterable[Any] = value.split(",") if "," in value else (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = value
    else:
        return []
    result: list[str] = []
    for item in values:
        if isinstance(item, (str, int, float)):
            normalized = str(item).strip()
            if normalized and normalized not in result:
                result.append(normalized)
    return result


def _strip_code_for_parse(text: str) -> str:
    lines = text.splitlines(keepends=True)
    output: list[str] = []
    fence_char: str | None = None
    fence_length = 0
    for line in lines:
        match = FENCE_RE.match(line)
        if fence_char is None and match:
            fence_char = match.group(1)[0]
            fence_length = len(match.group(1))
            output.append("\n" if line.endswith("\n") else "")
            continue
        if fence_char is not None:
            close = re.match(r"^\s{0,3}(`+|~+)", line)
            if close and close.group(1)[0] == fence_char and len(close.group(1)) >= fence_length:
                fence_char = None
                fence_length = 0
            output.append("\n" if line.endswith("\n") else "")
            continue
        output.append(CODE_MASK_RE.sub("", line))
    return "".join(output)


def _heading_plain_text(value: str) -> str:
    value = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]", lambda match: match.group(2) or match.group(1), value)
    value = re.sub(r"[*_`~]", "", value)
    return " ".join(value.split()).strip()


def _token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def _split_oversized_text(text: str, budget: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        proposed = " ".join((*current, word))
        if current and _token_count(proposed) > budget:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _markdown_blocks(lines: Sequence[str], budget: int) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current).strip())
            current = []
    if current:
        blocks.append("\n".join(current).strip())

    result: list[str] = []
    for block in blocks:
        block_lines = block.splitlines()
        is_table = (
            len(block_lines) > 1
            and "|" in block_lines[0]
            and bool(re.search(r"\|\s*:?-{3,}", block_lines[1]))
        )
        if _token_count(block) <= budget:
            result.append(block)
        elif is_table:
            header = block_lines[:2]
            rows = block_lines[2:]
            current_rows = list(header)
            for row in rows:
                if len(current_rows) > 2 and _token_count("\n".join((*current_rows, row))) > budget:
                    result.append("\n".join(current_rows))
                    current_rows = list(header)
                current_rows.append(row)
            if len(current_rows) > 2:
                result.append("\n".join(current_rows))
            elif not rows:
                result.append("\n".join(header))
        else:
            result.extend(_split_oversized_text(block, budget))
    return result


def _chunk_markdown(
    document_id: str,
    title: str,
    body: str,
    *,
    target_tokens: int = 250,
    max_tokens: int = 350,
) -> list[Chunk]:
    if target_tokens < 1 or max_tokens < target_tokens:
        raise ValueError("Chunk token budgets must be positive and ordered")
    source_lines = body.splitlines(keepends=True)
    sections: list[tuple[str | None, list[str]]] = []
    current_lines: list[str] = []
    heading_stack: list[tuple[int, str]] = []
    duplicate_counts: Counter[tuple[tuple[str, ...], int, str]] = Counter()
    sections.append((None, current_lines))
    in_fence: tuple[str, int] | None = None

    for line in source_lines:
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if in_fence is None:
                in_fence = (marker[0], len(marker))
            else:
                closing = re.match(r"^\s{0,3}(`+|~+)", line)
                if closing and closing.group(1)[0] == in_fence[0] and len(closing.group(1)) >= in_fence[1]:
                    in_fence = None
            current_lines.append(line.rstrip("\r\n"))
            continue
        heading_match = HEADING_RE.match(line) if in_fence is None else None
        if not heading_match:
            current_lines.append(line.rstrip("\r\n"))
            continue
        title_text = _heading_plain_text(heading_match.group(2))
        level = len(heading_match.group(1))
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        parent = tuple(name for _, name in heading_stack)
        key = (parent, level, _normalize_key(title_text))
        duplicate_counts[key] += 1
        qualified = (
            f"{title_text} ({duplicate_counts[key]})"
            if duplicate_counts[key] > 1
            else title_text
        )
        sections.append((None, []))
        sections[-1] = (" > ".join((*parent, qualified)), [])
        current_lines = sections[-1][1]
        heading_stack.append((level, qualified))

    output_chunks: list[Chunk] = []
    duplicate_chunks: Counter[tuple[str, str]] = Counter()
    position = 0
    for section_path, section_lines in sections:
        blocks = _markdown_blocks(section_lines, max_tokens)
        grouped: list[str] = []
        group_tokens = 0
        section_chunks: list[str] = []
        for block in blocks:
            count = _token_count(block)
            if grouped and group_tokens + count > max_tokens:
                section_chunks.append("\n\n".join(grouped))
                grouped, group_tokens = [], 0
            grouped.append(block)
            group_tokens += count
            if group_tokens >= target_tokens:
                section_chunks.append("\n\n".join(grouped))
                grouped, group_tokens = [], 0
        if grouped:
            section_chunks.append("\n\n".join(grouped))
        for text in section_chunks:
            text = text.strip()
            if not text:
                continue
            content_hash = _hash_text(text)
            duplicate_key = (section_path or "", content_hash)
            duplicate_chunks[duplicate_key] += 1
            chunk_id = _stable_id(
                "chunk",
                f"{document_id}\0{section_path or ''}\0{content_hash}"
                f"\0{duplicate_chunks[duplicate_key]}",
            )
            output_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    position=position,
                    section_path=section_path,
                    text=text,
                    content_hash=content_hash,
                    token_count=_token_count(text),
                    metadata={
                        "document_title": title,
                        "heading_path": section_path.split(" > ") if section_path else [],
                    },
                )
            )
            position += 1
    return output_chunks


def _extract_headings(body: str) -> tuple[str, ...]:
    result: list[str] = []
    stack: list[tuple[int, str]] = []
    counts: Counter[tuple[tuple[str, ...], int, str]] = Counter()
    in_fence: tuple[str, int] | None = None
    for line in body.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if in_fence is None:
                in_fence = (marker[0], len(marker))
            else:
                closing = re.match(r"^\s{0,3}(`+|~+)", line)
                if closing and closing.group(1)[0] == in_fence[0] and len(closing.group(1)) >= in_fence[1]:
                    in_fence = None
            continue
        match = HEADING_RE.match(line) if in_fence is None else None
        if not match:
            continue
        level, title = len(match.group(1)), _heading_plain_text(match.group(2))
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = tuple(name for _, name in stack)
        key = (parent, level, _normalize_key(title))
        counts[key] += 1
        qualified = f"{title} ({counts[key]})" if counts[key] > 1 else title
        stack.append((level, qualified))
        result.append(" > ".join(name for _, name in stack))
    return tuple(result)


def _extract_wikilinks(body: str) -> tuple[WikiLink, ...]:
    parseable = _strip_code_for_parse(body)
    headings: list[tuple[int, tuple[int, str]]] = []
    stack: list[tuple[int, str]] = []
    in_fence: tuple[str, int] | None = None
    for line_no, line in enumerate(parseable.splitlines(), 1):
        match = HEADING_RE.match(line)
        if match:
            level, name = len(match.group(1)), _heading_plain_text(match.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        headings.append((line_no, (0, " > ".join(name for _, name in stack))))
    result: list[WikiLink] = []
    for match in WIKILINK_RE.finditer(parseable):
        inner = match.group(1).strip()
        target_and_heading, separator, display = inner.partition("|")
        target, hash_separator, heading = target_and_heading.partition("#")
        if not target.strip():
            continue
        line_number = parseable.count("\n", 0, match.start()) + 1
        section_path = next(
            (path for line, (_, path) in reversed(headings) if line <= line_number),
            "",
        )
        result.append(
            WikiLink(
                raw=match.group(0),
                target=target.strip(),
                heading=heading.strip() if hash_separator and heading.strip() else None,
                display_text=display.strip() if separator and display.strip() else None,
                section_path=section_path or None,
                line_number=line_number,
                occurrence=len(result),
            )
        )
    return tuple(result)


def read_markdown_file(
    path: str | os.PathLike[str],
    config: VaultConfig,
    *,
    document_id: str | None = None,
    target_tokens: int = 250,
    max_tokens: int = 350,
) -> ParsedMarkdown:
    """Read and parse one Markdown file; it never writes to the source."""
    root = config.vault_root
    file_path = Path(path)
    resolved = file_path.resolve(strict=True)
    if not _is_relative_to(resolved, root):
        raise VaultConfigurationError("Markdown file resolves outside the Vault")
    if not any(
        _is_relative_to(resolved, allowed_root.resolve())
        for allowed_root in config.include_dirs
    ):
        raise VaultConfigurationError(
            "Markdown file is outside the explicitly allowed directories"
        )
    relative_parts = resolved.relative_to(root).parent
    explicit_roots = {
        _normalize_key(allowed.relative_to(root).as_posix())
        for allowed in config.include_dirs
    }
    if _directory_excluded(relative_parts, config, explicit_roots):
        raise VaultConfigurationError("Markdown file is in an excluded directory")
    if resolved.suffix.casefold() != ".md":
        raise VaultConfigurationError("Only Markdown files can be indexed")
    if resolved.suffix.casefold() != ".md":
        raise VaultConfigurationError("Only .md files can be read by the indexer")
    relative = resolved.relative_to(root).as_posix()
    raw_bytes = resolved.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ObsidianIndexerError("Markdown file is not valid UTF-8") from error
    stat = resolved.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
    frontmatter_raw, body, frontmatter, frontmatter_error = _extract_frontmatter(raw_text)
    title_value = frontmatter.get("title")
    title = title_value.strip() if isinstance(title_value, str) and title_value.strip() else resolved.stem
    doc_id = document_id or _stable_id("obsidian", _normalize_key(relative))
    chunks = _chunk_markdown(
        doc_id, title, body, target_tokens=target_tokens, max_tokens=max_tokens
    )
    links = _extract_wikilinks(body)
    excluded = (
        frontmatter.get("ai_exclude") is True
        or frontmatter.get("ai_index") is False
    )
    return ParsedMarkdown(
        relative_path=relative,
        title=title,
        raw_text=raw_text,
        content_hash=hashlib.sha256(raw_bytes).hexdigest(),
        source_modified_at=modified,
        frontmatter_raw=frontmatter_raw,
        frontmatter=frontmatter,
        frontmatter_error=frontmatter_error,
        headings=_extract_headings(body),
        chunks=tuple(chunks),
        wikilinks=links,
        excluded_by_frontmatter=excluded,
    )


def _directory_excluded(
    relative: Path, config: VaultConfig, explicit_relative_roots: set[str]
) -> bool:
    parts = relative.parts
    for index, part in enumerate(parts):
        name = part.casefold()
        if name == ".obsidian":
            return True
        if name not in DEFAULT_EXCLUDED_DIRS:
            continue
        excluded_relative = Path(*parts[: index + 1]).as_posix().casefold()
        explicit_exception = any(
            root != "."
            and (root == excluded_relative or root.startswith(excluded_relative + "/"))
            for root in explicit_relative_roots
        )
        if not explicit_exception:
            return True
    return False


def _temporary_markdown_file(name: str) -> bool:
    lowered = name.casefold()
    return (
        name.startswith((".", "~"))
        or lowered.endswith((".tmp.md", ".temp.md", ".bak.md", ".swp.md"))
    )


def _walk_markdown(config: VaultConfig) -> tuple[list[Path], list[str], bool]:
    files: dict[str, Path] = {}
    errors: list[str] = []
    complete = True
    explicit_roots = {
        _normalize_key(root.relative_to(config.vault_root).as_posix())
        for root in config.include_dirs
    }
    for allowed_root in config.include_dirs:
        if not _is_relative_to(allowed_root.resolve(), config.vault_root):
            errors.append("An allowed directory resolves outside the Vault")
            complete = False
            continue
        def report_walk_error(error: OSError) -> None:
            nonlocal complete
            error_path = Path(error.filename) if error.filename else allowed_root
            try:
                relative_error = error_path.relative_to(config.vault_root).as_posix()
            except ValueError:
                relative_error = "an allowed directory"
            errors.append(f"{relative_error}: directory cannot be read")
            complete = False

        for current, dirs, names in os.walk(
            allowed_root, topdown=True, followlinks=False, onerror=report_walk_error
        ):
            current_path = Path(current)
            try:
                current_resolved = current_path.resolve(strict=True)
            except OSError:
                errors.append(
                    f"{current_path.relative_to(config.vault_root).as_posix()}: "
                    "directory cannot be resolved"
                )
                complete = False
                dirs[:] = []
                continue
            if not _is_relative_to(current_resolved, allowed_root.resolve()):
                errors.append(
                    f"{current_path.relative_to(config.vault_root).as_posix()}: "
                    "directory escaped its allowed root"
                )
                complete = False
                dirs[:] = []
                continue
            kept: list[str] = []
            for name in dirs:
                candidate = current_path / name
                relative = candidate.relative_to(config.vault_root)
                if _directory_excluded(relative, config, explicit_roots):
                    continue
                if candidate.is_symlink():
                    try:
                        target = candidate.resolve(strict=True)
                    except OSError:
                        errors.append(f"{relative.as_posix()}: directory link cannot be resolved")
                        complete = False
                        continue
                    if not _is_relative_to(target, allowed_root.resolve()):
                        errors.append(f"{relative.as_posix()}: directory link outside allowed area ignored")
                        complete = False
                        continue
                    errors.append(f"{relative.as_posix()}: directory symlink ignored")
                    complete = False
                    continue
                kept.append(name)
            dirs[:] = kept
            for name in names:
                if Path(name).suffix.casefold() != ".md":
                    continue
                if _temporary_markdown_file(name):
                    continue
                candidate = current_path / name
                relative = candidate.relative_to(config.vault_root)
                if _directory_excluded(relative.parent, config, explicit_roots):
                    continue
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    errors.append(f"{relative.as_posix()}: file cannot be resolved")
                    complete = False
                    continue
                if (
                    not _is_relative_to(resolved, config.vault_root)
                    or not any(_is_relative_to(resolved, root.resolve()) for root in config.include_dirs)
                ):
                    errors.append(f"{relative.as_posix()}: file link outside allowed area ignored")
                    complete = False
                    continue
                key = _normalize_key(resolved.relative_to(config.vault_root).as_posix())
                files[key] = resolved
    return sorted(files.values(), key=lambda path: _normalize_key(path.as_posix())), errors, complete


def _frontmatter_value(parsed: ParsedMarkdown, key: str) -> Any:
    return parsed.frontmatter.get(key)


def _document_source_type(relative_path: str) -> str:
    parts = [part.casefold() for part in relative_path.replace("\\", "/").split("/")]
    if len(parts) >= 2 and tuple(parts[:2]) == tuple(
        item.casefold() for item in MEMORY_RELATIVE_PATH
    ):
        return "mikoni_memory"
    return "obsidian"


def _within_allowed(relative: str, config: VaultConfig) -> bool:
    path = (config.vault_root / Path(relative)).resolve(strict=False)
    return any(_is_relative_to(path, root.resolve()) for root in config.include_dirs)


def _resolve_wikilink(
    link: WikiLink,
    source_path: str,
    candidates: Mapping[str, Sequence[str]],
    titles: Mapping[str, Sequence[str]],
    docs_by_id: Mapping[str, ParsedMarkdown | Document],
) -> tuple[str | None, str]:
    target = unquote(link.target.strip()).replace("\\", "/").strip("/")
    if not target:
        return None, "empty"
    if target.casefold().endswith(".md"):
        target = target[:-3]
    source_parent = Path(source_path).parent.as_posix()
    direct = []
    if "/" in target:
        direct.extend(
            [
                _normalize_key((Path(source_parent) / target).as_posix()),
                _normalize_key(target),
            ]
        )
    else:
        direct.extend(
            [
                _normalize_key((Path(source_parent) / f"{target}.md").as_posix()),
                _normalize_key(f"{target}.md"),
            ]
        )
    for direct_path in direct:
        matches = candidates.get(direct_path, ())
        if len(matches) == 1:
            return matches[0], "resolved"
        if len(matches) > 1:
            return None, "ambiguous"
    basenames = [Path(target).name]
    title_matches: set[str] = set()
    if "/" in target:
        for path_key, ids in candidates.items():
            if path_key.endswith("/" + _normalize_key(target + ".md")):
                title_matches.update(ids)
            elif path_key == _normalize_key(target + ".md"):
                title_matches.update(ids)
    else:
        title_matches.update(titles.get(_normalize_key(target), ()))
        title_matches.update(titles.get(_normalize_key(basenames[0]), ()))
    if len(title_matches) == 1:
        return next(iter(title_matches)), "resolved"
    if len(title_matches) > 1:
        return None, "ambiguous"
    return None, "unresolved"


def _serialize_link(link: WikiLink, target_document_id: str | None, state: str) -> dict[str, Any]:
    return {
        "raw": link.raw,
        "target": link.target,
        "heading": link.heading,
        "display_text": link.display_text,
        "section_path": link.section_path,
        "line_number": link.line_number,
        "occurrence": link.occurrence,
        "target_document_id": target_document_id,
        "resolution": state,
    }


def scan_vault(
    config: VaultConfig,
    *,
    repository: MemoryRepository | None = None,
    dry_run: bool = True,
    target_tokens: int = 250,
    max_tokens: int = 350,
) -> ScanResult:
    """Index allowed Markdown files, with dry-run behavior enabled by default."""
    if target_tokens < 1 or max_tokens < target_tokens:
        raise ValueError("Chunk token budgets must be positive and ordered")
    if _is_relative_to(config.data_dir.resolve(), config.vault_root.resolve()):
        raise VaultConfigurationError(
            "Mikoni's data directory must not be inside the Obsidian Vault"
        )
    repository = repository or MemoryRepository(config.data_dir)
    if _is_relative_to(repository.database_path.resolve(), config.vault_root.resolve()):
        raise VaultConfigurationError(
            "The SQLite repository must not be inside the Obsidian Vault"
        )
    errors: list[str] = []
    files, walk_errors, complete = _walk_markdown(config)
    errors.extend(walk_errors)

    cached_docs: list[Document] = []
    if repository.database_path.is_file():
        cached_docs = repository.list_documents()
    indexed_cached = [
        doc for doc in cached_docs
        if doc.status == "indexed"
        and doc.source_type in {"obsidian", "mikoni_memory"}
        and doc.metadata.get("vault_key") == config.vault_key
        and _within_allowed(doc.relative_path, config)
    ]
    cached_by_path = {
        _normalize_key(doc.relative_path): doc for doc in indexed_cached
    }
    current_hashes: dict[str, list[Document]] = defaultdict(list)
    for doc in indexed_cached:
        if doc.content_hash:
            current_hashes[doc.content_hash].append(doc)

    parsed_by_path: dict[str, ParsedMarkdown] = {}
    ids_by_path: dict[str, str] = {}
    upserts: dict[str, dict[str, Any]] = {}
    unchanged_ids: set[str] = set()
    excluded_ids: set[str] = set()
    excluded_paths: set[str] = set()
    explicit_ids: dict[str, list[str]] = defaultdict(list)
    file_keys = {
        _normalize_key(path.relative_to(config.vault_root).as_posix())
        for path in files
    }

    for path in files:
        relative = path.relative_to(config.vault_root).as_posix()
        path_key = _normalize_key(relative)
        source_type = _document_source_type(relative)
        try:
            raw_bytes = path.read_bytes()
            raw_hash = hashlib.sha256(raw_bytes).hexdigest()
            existing = cached_by_path.get(path_key)
            doc_id = existing.document_id if existing else None
            if existing and existing.content_hash == raw_hash:
                metadata = dict(existing.metadata)
                raw_frontmatter = metadata.get("frontmatter_raw")
                frontmatter = metadata.get("frontmatter", {})
                if not isinstance(frontmatter, dict):
                    frontmatter = {}
                excluded = frontmatter.get("ai_exclude") is True or frontmatter.get("ai_index") is False
                try:
                    modified_at = datetime.fromtimestamp(
                        path.stat().st_mtime, timezone.utc
                    ).isoformat()
                except OSError:
                    modified_at = existing.source_modified_at or ""
                parsed = ParsedMarkdown(
                    relative_path=relative,
                    title=existing.title,
                    raw_text="",
                    content_hash=raw_hash,
                    source_modified_at=modified_at,
                    frontmatter_raw=raw_frontmatter,
                    frontmatter=frontmatter,
                    frontmatter_error=metadata.get("frontmatter_error"),
                    headings=tuple(metadata.get("headings", ())),
                    chunks=tuple(repository.get_chunks(existing.document_id)),
                    wikilinks=tuple(
                        WikiLink(
                            **{
                                key: link.get(key)
                                for key in (
                                    "raw", "target", "heading", "display_text",
                                    "section_path", "line_number", "occurrence",
                                )
                            }
                        )
                        for link in metadata.get("wikilinks", [])
                    ),
                    excluded_by_frontmatter=excluded,
                )
                if excluded:
                    excluded_paths.add(path_key)
                    excluded_ids.add(existing.document_id)
                else:
                    unchanged_ids.add(existing.document_id)
                    ids_by_path[path_key] = existing.document_id
                    parsed_by_path[path_key] = parsed
                    if modified_at != existing.source_modified_at:
                        upserts[existing.document_id] = {
                            "document_id": existing.document_id,
                            "source_type": existing.source_type,
                            "relative_path": existing.relative_path,
                            "title": existing.title,
                            "content_hash": existing.content_hash,
                            "source_modified_at": modified_at,
                            "indexed_at": existing.indexed_at,
                            "metadata": existing.metadata,
                            "chunks": (),
                            "content_unchanged": True,
                        }
                stable_id = frontmatter.get("id")
                if isinstance(stable_id, (str, int)) and str(stable_id).strip() and not excluded:
                    explicit_ids[_normalize_key(str(stable_id))].append(path_key)
                continue

            digest = hashlib.sha256(raw_bytes).hexdigest()
            all_hash_matches = [
                candidate
                for candidate in current_hashes.get(digest, [])
                if candidate.source_type == source_type
            ]
            missing_hash_matches = [
                candidate
                for candidate in all_hash_matches
                if _normalize_key(candidate.relative_path) not in file_keys
            ]
            if (
                doc_id is None
                and len(all_hash_matches) == 1
                and len(missing_hash_matches) == 1
            ):
                candidate = missing_hash_matches[0]
                if candidate.document_id not in ids_by_path.values():
                    doc_id = candidate.document_id
            elif (
                doc_id is None
                and missing_hash_matches
                and len(all_hash_matches) > 1
            ):
                errors.append(f"{relative}: rename match is ambiguous; new document identity used")
                complete = False
            parsed = read_markdown_file(
                path,
                config,
                document_id=doc_id,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
            )
            stable_id = parsed.frontmatter.get("id")
            if isinstance(stable_id, (str, int)) and str(stable_id).strip():
                explicit_ids[_normalize_key(str(stable_id))].append(path_key)
                if existing is None:
                    doc_id = _frontmatter_document_id(
                        config.vault_key, stable_id, source_type
                    )
                    parsed = read_markdown_file(
                        path,
                        config,
                        document_id=doc_id,
                        target_tokens=target_tokens,
                        max_tokens=max_tokens,
                    )
                elif existing.document_id != _frontmatter_document_id(
                    config.vault_key, stable_id, source_type
                ):
                    errors.append(
                        f"{relative}: frontmatter id changed; existing path identity retained"
                    )
            if parsed.frontmatter_error:
                errors.append(f"{relative}: frontmatter {parsed.frontmatter_error}")
            if parsed.excluded_by_frontmatter:
                excluded_paths.add(path_key)
                if existing:
                    excluded_ids.add(existing.document_id)
                continue
            doc_id = doc_id or _path_document_id(config.vault_key, relative)
            if parsed.chunks and any(chunk.document_id != doc_id for chunk in parsed.chunks):
                parsed = read_markdown_file(
                    path,
                    config,
                    document_id=doc_id,
                    target_tokens=target_tokens,
                    max_tokens=max_tokens,
                )
            ids_by_path[path_key] = doc_id
            parsed_by_path[path_key] = parsed
            snapshot = _document_snapshot(parsed, doc_id, config, source_type)
            upserts[doc_id] = snapshot
        except (OSError, UnicodeError, ObsidianIndexerError) as error:
            errors.append(f"{relative}: {type(error).__name__}")
            complete = False

    duplicate_stable_ids = {
        key for key, paths in explicit_ids.items() if len(set(paths)) > 1
    }
    if duplicate_stable_ids:
        complete = False
        duplicate_paths = {
            path for key in duplicate_stable_ids for path in explicit_ids[key]
        }
        for path_key in duplicate_paths:
            relative = next(
                parsed.relative_path for parsed in parsed_by_path.values()
                if _normalize_key(parsed.relative_path) == path_key
            ) if any(
                _normalize_key(parsed.relative_path) == path_key
                for parsed in parsed_by_path.values()
            ) else path_key
            errors.append(f"{relative}: duplicate frontmatter id; document not synchronized")
            document_id = ids_by_path.pop(path_key, None)
            parsed_by_path.pop(path_key, None)
            if document_id:
                upserts.pop(document_id, None)

    candidates: dict[str, list[str]] = defaultdict(list)
    titles: dict[str, list[str]] = defaultdict(list)
    docs_by_id: dict[str, ParsedMarkdown | Document] = {}
    for path_key, doc_id in ids_by_path.items():
        candidates[path_key].append(doc_id)
        parsed = parsed_by_path[path_key]
        docs_by_id[doc_id] = parsed
        candidates.setdefault(_normalize_key(parsed.relative_path), []).append(doc_id)
        titles[_normalize_key(Path(parsed.relative_path).stem)].append(doc_id)
        titles[_normalize_key(parsed.title)].append(doc_id)
        for alias in _field_list(parsed.frontmatter.get("aliases")):
            titles[_normalize_key(alias)].append(doc_id)
    for doc in indexed_cached:
        if doc.document_id in docs_by_id or doc.document_id in excluded_ids:
            continue
        docs_by_id[doc.document_id] = doc
        candidates[_normalize_key(doc.relative_path)].append(doc.document_id)
        titles[_normalize_key(Path(doc.relative_path).stem)].append(doc.document_id)
        titles[_normalize_key(doc.title)].append(doc.document_id)
        for alias in _field_list(doc.metadata.get("frontmatter", {}).get("aliases")):
            titles[_normalize_key(alias)].append(doc.document_id)
    for mapping in (candidates, titles):
        for key in list(mapping):
            mapping[key] = sorted(set(mapping[key]))

    resolved_link_groups: dict[tuple[str, str], dict[str, Any]] = {}
    references_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    resolved_count = unresolved_count = 0
    for path_key, parsed in parsed_by_path.items():
        source_id = ids_by_path[path_key]
        for wikilink in parsed.wikilinks:
            target_id, resolution = _resolve_wikilink(
                wikilink, parsed.relative_path, candidates, titles, docs_by_id
            )
            references_by_source[source_id].append(
                {
                    "raw": wikilink.raw,
                    "target": wikilink.target,
                    "heading": wikilink.heading,
                    "display_text": wikilink.display_text,
                    "section_path": wikilink.section_path,
                    "line_number": wikilink.line_number,
                    "occurrence": wikilink.occurrence,
                    "target_document_id": target_id,
                    "resolution": resolution,
                }
            )
            if target_id is None:
                unresolved_count += 1
                continue
            resolved_count += 1
            key = (source_id, target_id)
            group = resolved_link_groups.setdefault(
                key,
                {
                    "link_id": _stable_id("wikilink", f"{source_id}\0{target_id}"),
                    "source_id": source_id,
                    "target_id": target_id,
                    "metadata": {"references": []},
                },
            )
            group["metadata"]["vault_key"] = config.vault_key
            group["metadata"]["references"].append(
                {
                    "raw": wikilink.raw,
                    "target": wikilink.target,
                    "heading": wikilink.heading,
                    "display_text": wikilink.display_text,
                    "source_section": wikilink.section_path,
                    "source_line": wikilink.line_number,
                    "resolution": resolution,
                }
            )
    cached_by_id = {document.document_id: document for document in indexed_cached}
    for source_id, references in references_by_source.items():
        pending = upserts.get(source_id)
        if pending is not None:
            pending["metadata"]["wikilinks"] = references
            continue
        cached_document = cached_by_id.get(source_id)
        if cached_document is None or cached_document.metadata.get("wikilinks") == references:
            continue
        upserts[source_id] = {
            "document_id": source_id,
            "source_type": cached_document.source_type,
            "relative_path": cached_document.relative_path,
            "title": cached_document.title,
            "content_hash": cached_document.content_hash,
            "source_modified_at": cached_document.source_modified_at,
            "indexed_at": cached_document.indexed_at,
            "metadata": {
                **cached_document.metadata,
                "wikilinks": references,
            },
            "chunks": (),
            "content_unchanged": True,
        }
    resolved_links = list(resolved_link_groups.values())

    missing_ids: list[str] = []
    if complete:
        current_ids = set(ids_by_path.values())
        current_ids.update(excluded_ids)
        for doc in indexed_cached:
            if (
                doc.document_id not in current_ids
                and _normalize_key(doc.relative_path) not in file_keys
            ):
                missing_ids.append(doc.document_id)
        missing_ids.extend(excluded_ids)
        missing_ids = sorted(set(missing_ids))

    changed_ids = set(upserts)
    unchanged_count = len(unchanged_ids - changed_ids)
    if not dry_run:
        if errors and not complete:
            # Valid files may be updated, but incomplete scans never infer deletions.
            missing_ids = []
        repository.initialize()
        repository.synchronize_indexed_documents(
            documents=list(upserts.values()),
            missing_document_ids=missing_ids,
            links=resolved_links,
            replace_links=complete,
            link_scope_key=config.vault_key,
        )
    return ScanResult(
        scanned_files=len(files),
        changed_documents=len(upserts),
        unchanged_documents=unchanged_count,
        excluded_documents=len(excluded_paths),
        missing_documents=len(missing_ids) if complete else 0,
        chunks_created=sum(len(item["chunks"]) for item in upserts.values()),
        resolved_links=resolved_count,
        unresolved_links=unresolved_count,
        errors=tuple(errors),
        complete=complete,
        database_path=repository.database_path,
    )


def _document_snapshot(
    parsed: ParsedMarkdown,
    document_id: str,
    config: VaultConfig,
    source_type: str,
) -> dict[str, Any]:
    links = [
        {
            "raw": link.raw,
            "target": link.target,
            "heading": link.heading,
            "display_text": link.display_text,
            "section_path": link.section_path,
            "line_number": link.line_number,
            "occurrence": link.occurrence,
        }
        for link in parsed.wikilinks
    ]
    metadata = {
        "vault_key": config.vault_key,
        "frontmatter_raw": parsed.frontmatter_raw,
        "frontmatter": parsed.frontmatter,
        "frontmatter_error": parsed.frontmatter_error,
        "frontmatter_properties": {
            key: parsed.frontmatter[key]
            for key in FRONTMATTER_PROPERTIES
            if key in parsed.frontmatter
        },
        "aliases": _field_list(parsed.frontmatter.get("aliases")),
        "tags": _field_list(parsed.frontmatter.get("tags")),
        "headings": list(parsed.headings),
        "wikilinks": links,
        "raw_content_hash": parsed.content_hash,
    }
    return {
        "document_id": document_id,
        "source_type": source_type,
        "relative_path": parsed.relative_path,
        "title": parsed.title,
        "content_hash": parsed.content_hash,
        "source_modified_at": parsed.source_modified_at,
        "indexed_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "status": "indexed",
        "metadata": metadata,
        "chunks": list(parsed.chunks),
    }


def print_scan_summary(result: ScanResult) -> None:
    print(
        "Obsidian scan: "
        f"files={result.scanned_files}, changed={result.changed_documents}, "
        f"unchanged={result.unchanged_documents}, excluded={result.excluded_documents}, "
        f"missing={result.missing_documents}, chunks={result.chunks_created}, "
        f"links_resolved={result.resolved_links}, "
        f"links_unresolved={result.unresolved_links}, errors={len(result.errors)}, "
        f"complete={str(result.complete).lower()}"
    )
    for error in result.errors:
        print(f"Diagnostic: {error}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--scan", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse allowed Markdown without changing SQLite (default)",
    )
    parser.add_argument("--target-tokens", type=int, default=250)
    parser.add_argument("--max-tokens", type=int, default=350)
    args = parser.parse_args(argv)
    try:
        config = load_vault_config()
        if args.check_config:
            print(
                "Vault configuration valid: "
                f"allowed_directories={len(config.include_dirs)}, "
                f"data_outside_vault={str(not _is_relative_to(config.data_dir, config.vault_root)).lower()}"
            )
            return 0
        result = scan_vault(
            config,
            dry_run=not args.scan,
            target_tokens=args.target_tokens,
            max_tokens=args.max_tokens,
        )
    except (ObsidianIndexerError, DataPathError, RepositoryError, OSError, ValueError) as error:
        print(f"Obsidian indexer failed: {error}", file=sys.stderr)
        return 2
    print_scan_summary(result)
    return 1 if not result.complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
