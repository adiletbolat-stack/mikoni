# Legacy Memory Migration Plan

## 1. Legacy memory inventory

| Component | Location | Purpose | Active voice usage | Data type | Status |
|---|---|---|---|---|---|
| Short-term history | `MemoryStore.short_term_history` | last in-process exchanges | `_ask_llm`, `remember_exchange` | role/content pairs | active, process-local |
| Legacy voice facts | `mikoni_memory.py` → project `.chroma_db` | semantic fact retrieval | `format_for_prompt`, `_compress_memory` | text documents and metadata | active legacy |
| Legacy profile names | same Chroma collection metadata | speaker-name selection | `_load_player_names`, popup | speaker/type | active legacy |
| Episodic exchanges | same Chroma collection | exchange text fact | `_ask_llm` async write | text with `episodic_exchange` metadata | active legacy |
| LLM-compressed facts | same Chroma collection | extracted user facts | fact compression | `[subject]: fact` text | active legacy |
| Voice profiles | `voice_profiles.pkl` | speaker embedding lookup | `VoiceProfileManager` | binary serialized profiles | separate legacy user data |
| Knowledge SQLite | `MIKONI_DATA_DIR/mikoni_knowledge.sqlite3` | documents/facts/entities/chunks/jobs | not active in `_ask_llm` | structured tables | independent |
| Knowledge Chroma | `chroma_knowledge/mikoni_knowledge_chunks_v1` | semantic chunk search | not active in `_ask_llm` | vector chunks | independent |
| Obsidian documents | configured external Vault | read-only source documents | explicit CLI scan only | Markdown | optional |
| Memory Writer | `mikoni_memory_writer.py` | approved/proposed SQLite facts and Markdown sync | not active voice loop | structured facts | independent |
| Legacy importer | `mikoni_legacy_import.py` | staging import from old databases | CLI only | immutable staging records | legacy staging |

No `memory.json` implementation or loader was found.

## 2. Legacy data formats

### Legacy Chroma

Collection: `mikoni_long_term_memory`

Each record includes:

- deterministic ID: SHA-256 of normalized text, speaker, and type,
- document text,
- metadata,
- timestamp,
- optional `speaker`,
- optional `type`,
- optional unbounded custom metadata values normalized to strings/scalars.

Known metadata types:

- `player_profile`
- `player_fact`
- `session_fact`
- `episodic_exchange`
- generic or unknown test metadata.

The collection is not reconciled with SQLite and has no explicit deletion API in `MemoryStore`.

### Voice profile file

`voice_profiles.pkl` is a dictionary loaded with Python `pickle`. It contains voice-profile names and embeddings. This file is not a memory collection and should not be silently bulk-migrated.

### JSON

No active JSON memory store was found. README references to `memory.json` describe a removed/unused legacy copy, not an active loader.

## 3. Read/write flow

```mermaid
flowchart LR
    Q[Transcribed prompt] --> ASK[_ask_llm]
    ASK --> SEARCH[MemoryStore.format_for_prompt]
    SEARCH --> CHROMA[Legacy .chroma_db]
    CHROMA --> CONTEXT[Top-K documents]
    CONTEXT --> GROQ[Groq prompt]
    GROQ --> ANSWER[Answer]
    ANSWER --> HISTORY[Short-term history]
    ANSWER --> EPISODE[Async episodic exchange upsert]
    HISTORY --> COMPRESS[LLM compression]
    COMPRESS --> FACT[Parsed text facts]
    FACT --> CHROMA
```

The voice loop never reads SQLite knowledge facts or runs `RetrievalEngine`.

## 4. Legacy vs knowledge memory

| Criterion | Legacy memory | Knowledge memory | Gap |
|---|---|---|---|
| Source of truth | legacy Chroma documents | SQLite source for facts/documents/chunks | disconnected sources |
| Structure | document text plus metadata | typed facts, entities, documents, chunks | legacy text lacks normalized fields |
| Exact search | unavailable | FTS5 | legacy names/terms require metadata/document search |
| Semantic search | direct top-K Chroma query | vector Chroma reconciled to SQLite | legacy and knowledge collections differ |
| History | in-process message list | SQLite event schema not implemented | event history is absent |
| Versioning | deterministic upsert, no fact versions | supersedes/retracted statuses | legacy conflicts coexist |
| Duplicate handling | text/speaker/type-derived ID | writer duplicate/conflict checks | legacy no semantic merge |
| Deletion | no public legacy deletion API | status updates, chunk and vector deletion | legacy records cannot be lifecycle-managed |
| Fact updates | upsert | status, supersession, validity | legacy overwrites no history |
| Entity links | optional metadata | entities and polymorphic memory links | legacy relationships are implicit |
| Provenance | timestamp/speaker/type | source, source event, document, confidence | legacy provenance incomplete |

## 5. Directly migratable data

Likely direct candidates after read-only inventory:

- `player_profile`: entity + profile fact,
- `player_fact`: profile fact linked to a person entity,
- `session_fact`: session fact or memory event,
- text document timestamp: event/fact metadata,
- speaker name: entity canonical name and aliases,
- episodic exchange: event summary when a reversible raw-text mapping exists.

## 6. Data requiring normalization

- free-text fact extraction,
- unknown `type` values,
- custom metadata without stable schema,
- repeated or semantically overlapping records,
- records with contradictory values,
- records missing timestamps,
- records missing speaker/source,
- records containing private or obsolete details.

## 7. Data requiring manual review

- conflicting facts for one subject/relation,
- records with low or unknown confidence,
- ambiguous person names,
- unclassified session events,
- facts with no evidence source,
- duplicates with different timestamps,
- episodes containing personal or sensitive content.

## 8. Mapping and normalization

Suggested mapping:

```text
Legacy Chroma record
  -> classify metadata.type
  -> normalize text and timestamp
  -> resolve speaker entity
  -> extract subject/relation/value if safe
  -> search exact and possible duplicates
  -> proposed / duplicate / conflict / active classification
  -> stage in intermediate export
```

An intermediate export should preserve:

- source collection,
- original ID,
- original document text,
- original metadata,
- extraction confidence,
- mapping decisions,
- source timestamps,
- normalized target type,
- normalization warnings,
- no destructive edits.

## 9. Migration phases

### Phase A: Read-only analysis

Inventory legacy collection count, metadata keys, known/unknown types, timestamps, duplicates, and Chroma/SQLite overlap.

### Phase B: Export

Export metadata and documents to a temporary, encrypted or access-controlled artifact if required. Never copy production data into Git.

### Phase C: Mapping

Normalize only deterministically classified records. Mark all ambiguous records proposed or quarantined.

### Phase D: Test SQLite import

Import into a temporary SQLite database. Add mapping audit and idempotency keys.

### Phase E: Integrity verification

Verify source count, mapped count, duplicate count, conflict count, missing timestamps, and unresolved entities.

### Phase F: Retrieval comparison

Run identical test queries against legacy and test knowledge retrieval. Compare answer evidence and missed facts.

### Phase G: Shadow mode

If implemented later, run both read paths and compare candidates without sending knowledge context to the active voice prompt.

### Phase H: Gradual cutover

Enable the new read path for explicit test profiles or read-only scenarios first.

### Phase I: Legacy disablement

Disable legacy writes and reads only after approval, rollback rehearsal, and a stability window.

## 10. Identifier preservation

Preserve:

- legacy Chroma ID in import metadata,
- original collection name,
- source record key,
- original timestamp,
- deterministic mapping ID,
- canonical target ID.

Do not reuse the legacy hash as the canonical SQLite fact ID if fact identity depends on subject/relation/value.

## 11. Rollback

Before any future migration:

- copy SQLite database,
- export legacy collection metadata,
- copy the legacy Chroma directory,
- snapshot schema version,
- retain import reports,
- test rollback on temporary copies.

Rollback must stop new fact writes, preserve original legacy collection, and restore the previous read adapter.

## 12. Integrity checks

Future migration verification should report:

- legacy record count,
- exported record count,
- imported count,
- duplicate count,
- conflict count,
- quarantined count,
- missing provenance count,
- missing timestamp count,
- fact/episode/entity mapping count,
- FTS count,
- vector count,
- stale or missing vector count.

## 13. Safe cutover criteria

Legacy memory can be disabled only when:

- canonical facts are verified,
- events are retrievable,
- entity names resolve,
- provenance is complete enough,
- rollback is proven,
- retrieval comparison passes agreed tolerances,
- no unreviewed source-loss category remains,
- user approval is obtained.
