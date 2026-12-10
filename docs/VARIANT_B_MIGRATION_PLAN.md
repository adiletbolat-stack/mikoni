# Variant B Migration Plan

## 1. Objective

Variant B makes SQLite the source of truth for structured data, FTS5 the exact lexical channel, and ChromaDB the semantic channel. Hybrid Retrieval combines and ranks evidence before passing context to the LLM.

This plan does not implement the migration. It stages a reversible design grounded in the current code.

## 2. Preserve

Preserve these components as starting points:

| Component | Current role | Recommended retention |
|---|---|---|
| `MemoryRepository` | SQLite documents/facts/entities/chunks/jobs | Keep and extend |
| `chunk_fts` | FTS5 chunk index | Keep |
| FTS trigger system | synchronizes chunk/document changes | Keep and extend |
| `index_jobs` | queued derived-index operations | Keep as synchronization queue |
| `ChromaVectorStore` | isolated knowledge collection | Keep |
| `SentenceTransformerProvider` | normalized embedding interface | Keep behind a versioned provider |
| `RetrievalEngine` | hybrid retrieval pipeline | Extend, not replace |
| `RetrievalContextBuilder` | source-bearing context assembly | Reuse |
| `MemoryWriter` | duplicate/conflict/idempotency logic | Integrate into canonical fact API |
| Obsidian parser | Markdown/metadata/wikilink ingestion | Keep as optional document source |

## 3. Replace or isolate

| Component | Current issue | Migration decision |
|---|---|---|
| `MemoryStore` legacy Chroma | separate canonical data and ad hoc fact text | replace canonical state; optionally retain adapter for compatibility |
| direct voice top-K query | no SQL reconciliation or thresholds | replace with `RetrievalEngine` |
| ad hoc `[subject]: fact` extraction | loses typed structure | replace with validated MemoryDraft data |
| direct episodic exchange upserts | no event table or lifecycle | replace with SQLite episode records |
| dual collection names | no shared source identity | isolate legacy compatibility collection |
| hard-coded Groq key | secret exposure | replace with environment/key-store loading |
| distributed config | memory/retrieval/vector settings differ | centralize read-only configuration |

## 4. Proposed canonical data model

Keep existing tables and add explicit lifecycle tables where needed.

### Existing core tables

- `documents`
- `chunks`
- `entities`
- `memory_facts`
- `memory_links`
- `index_jobs`
- `memory_write_ops`

### Recommended additions

#### `memory_events`

Stores episodic exchanges and agent observations.

Suggested fields:

- `event_id`
- `event_type`
- `occurred_at`
- `received_at`
- `source_type`
- `source_ref`
- `summary`
- `raw_text_ref`
- `metadata_json`

#### `memory_entities`

The existing `entities` table can be the canonical entity table. Add relationship confidence and merge history if required.

#### `memory_versions`

Optional append-only fact/event change history.

Suggested fields:

- `version_id`
- `object_type`
- `object_id`
- `from_status`
- `to_status`
- `changed_at`
- `change_reason`
- `source_event_id`
- `metadata_json`

#### `retrieval_evidence`

Optional audit table for query runs.

Suggested fields:

- `query_id`
- `query_text`
- `candidate_id`
- `channel`
- `rank`
- `rrf_score`
- `distance`
- `included`
- `created_at`

Do not implement these changes until a migration rehearsal passes.

## 5. Proposed SQLite schema evolution

Schema v5 may:

- add `memory_events`,
- add `entity_aliases` instead of JSON-only aliases,
- add explicit fact approval/review fields,
- make memory-link targets verifiable or add separate typed relationship tables,
- add source document IDs to episodes,
- add embedding model/version metadata to index jobs or object records,
- add canonical query/evidence audit tables only if required.

Migrations must:

1. preserve v1-v4 data,
2. verify application ID,
3. add tables incrementally,
4. verify foreign keys,
5. rebuild FTS only through a transaction-safe procedure,
6. queue vector reindex jobs rather than mutate Chroma in migration,
7. set a new schema version only after post-migration verification.

No migration is recommended before fixing v1→v4 migration tests.

## 6. Canonical fact lifecycle

Define one canonical write API:

```text
draft fact
  -> validate
  -> normalize
  -> exact/overlap/conflict search
  -> proposed or active status
  -> insert SQLite transaction
  -> idempotency operation
  -> optional user approval
  -> supersede previous fact
  -> queue index jobs
  -> optional Vault Markdown sync
```

Use `MemoryWriter` logic as the draft/duplicate baseline, but expose it through a service used by the voice loop.

Status rules:

- `proposed`: needs review or possible conflict,
- `active`: approved/current,
- `superseded`: replaced,
- `retracted`: explicitly withdrawn.

Every fact should retain:

- source event or user confirmation,
- confidence,
- valid-from/valid-to,
- observation time,
- canonical document,
- scope/entity,
- supersession link.

## 7. Episodic data migration

Create a read-only inventory of legacy voice Chroma metadata. Do not migrate or modify production data until:

1. collection contents are counted,
2. metadata types are classified,
3. profile, player fact, session fact, and exchange types are identified,
4. deterministic IDs are established,
5. duplicate and conflicting records are reported,
6. an explicit replay and rollback procedure is prepared.

Suggested legacy mapping:

| Legacy metadata | Target |
|---|---|
| `player_profile` | entity plus profile fact |
| `player_fact` | profile fact linked to person entity |
| `session_fact` | session fact or event |
| `episodic_exchange` | memory event plus facts |
| unknown text | proposed or quarantined record |

No migration is executed in this audit.

## 8. FTS synchronization plan

Existing FTS implementation is close to Variant B requirements.

### Preserve

- Unicode tokenizer,
- quote-safe user terms,
- AND semantics,
- chunk/document indexed fields,
- insert/update/delete triggers,
- BM25 rank metadata.

### Extend

- add fact/entity indexes if exact-name search is required,
- support explicitly named date/identifier terms,
- ensure document title changes update FTS,
- make rebuild idempotent,
- test FTS deletion after document status changes,
- record FTS state in migration verification.

### Test cases

- exact Russian/English names,
- identifiers containing punctuation,
- quoted `OR` text,
- partial terms,
- special Unicode,
- deleted documents,
- renamed/retitled documents,
- stale FTS rows.

## 9. Chroma synchronization plan

### Separate collections

Option A: keep legacy collection read-only during migration.

Option B: create a versioned new collection, for example `mikoni_knowledge_chunks_v2`, with model and schema metadata.

Do not point the voice loop to an old collection without a reconciliation plan.

### Source reconciliation

For every SQLite chunk:

1. verify document status is indexed,
2. verify content hash,
3. embed text with a versioned provider,
4. upsert ID,
5. compare collection metadata,
6. queue retry on failure.

For every collection ID:

1. verify it exists in SQLite,
2. verify content hash,
3. delete stale or incompatible vectors.

Store embedding provider, model, metadata version, dimension, and HNSW space in collection metadata.

## 10. Voice-loop integration

Replace direct legacy `collection.query()` with a retrieval adapter.

The `_ask_llm()` sequence should become:

```text
captured/transcribed text
  -> MemoryRepository canonical fact queries
  -> FTS5 chunk search
  -> Knowledge Chroma semantic search
  -> RRF/rerank/filter
  -> token-bounded context
  -> short-term history
  -> LLM prompt
  -> answer
  -> exchange/event write
  -> fact extraction and approval
```

Keep `MemoryStore` only as a compatibility adapter until all data is migrated and tests pass.

## 11. Hybrid retrieval expansion

The existing engine already implements RRF. Extend it conservatively:

- calibrate a vector threshold outside production and persist the result,
- retain structured and FTS matches if vector fails,
- add data-type-aware filters,
- add confidence decay and validity windows,
- include source provenance in context,
- preserve channel rank and metrics,
- expose diagnostics for developer mode,
- avoid raw technical context in the standard UI.

Do not raise cosine threshold values to a truth probability.

## 12. Configuration design

Create a read-only configuration object for:

- SQLite data directory and database name,
- legacy Chroma compatibility path,
- knowledge Chroma directory,
- collection names,
- embedding model and dimension,
- RRF weights and k,
- cosine threshold,
- channel limits,
- context token budget,
- short-term history limits,
- memory compression thresholds,
- Obsidian Vault/include directories.

Replace the hard-coded Groq key with environment loading or Windows credential storage. No key should remain in source.

## 13. Migration stages

### Phase 0: security and migration repair

- remove hard-coded credential,
- rotate exposed credential,
- fix v1/v3/v4 migration,
- add read-only database inventory scripts,
- establish backup/rollback procedure.

### Phase 1: evidence and reconciliation

- inventory legacy Chroma records,
- inventory Obsidian documents,
- inventory SQLite facts/documents,
- report duplicate, stale, and conflicting records.

### Phase 2: canonical schema rehearsal

- add episode table and canonical source metadata,
- test migration on copies,
- verify FTS and vector jobs,
- ensure rollback is possible.

### Phase 3: compatibility adapter

- keep legacy collection readable,
- connect `MikoniAssistant` to a unified retrieval service,
- write new facts to SQLite,
- preserve legacy writes behind feature flags.

### Phase 4: user memory cutover

- migrate explicitly approved legacy records,
- queue vector indexing,
- verify source counts,
- switch reads,
- make legacy collection read-only.

### Phase 5: archive legacy

- retain backups,
- stop legacy writes,
- remove compatibility code only after stability window.

## 14. Rollback plan

Before each stage:

- back up SQLite database,
- export collection metadata,
- copy Chroma directory,
- save migration logs,
- record schema version,
- test rollback on a copy.

Rollback rules:

- schema migration failure: restore previous database copy,
- Chroma failure: stop worker and leave SQLite status unchanged,
- voice integration failure: switch read adapter to legacy collection,
- fact migration failure: keep records proposed/quarantined,
- Obsidian failure: disable Vault sync and preserve source Markdown.

## 15. Testing plan

### Migration tests

- v1→v4,
- v1/v2/v3/v4 on copies,
- application ID mismatch,
- missing FTS5 module,
- repeat migration,
- foreign keys,
- unchanged data and content hashes.

### Memory tests

- exact duplicate,
- possible duplicate,
- conflicts,
- supersession,
- retraction,
- idempotency,
- episode creation,
- valid-from/valid-to,
- stale fact removal.

### Retrieval tests

- exact FTS names,
- semantic vector matches,
- channel outage,
- stale vector reconciliation,
- RRF ordering,
- deduplication,
- source/time filters,
- context budget,
- provenance,
- general query no retrieval,
- legacy-to-canonical cutover.

### Integration tests

- transcribed text reaches retrieval,
- retrieved context is sent to Groq,
- answer is returned and spoken,
- exchange creates an SQLite event,
- fact extraction creates canonical facts,
- Obsidian scan and vector worker complete,
- deletion removes FTS and vector records.

### End-to-end tests

- mock audio and Groq,
- real temporary SQLite,
- real temporary Chroma,
- mocked Windows UI,
- no production data.

## 16. Priority sequence

1. Fix credential handling and migration v1→v4.
2. Add canonical episodes and connect fact extraction to SQLite.
3. Build one retrieval service adapter for `_ask_llm()`.
4. Inventory and reconcile legacy/knowledge data.
5. Calibrate and configure vector thresholds.
6. Add end-to-end voice retrieval tests.
7. Cut over reads and writes with rollback.
8. Deprecate legacy voice Chroma.
