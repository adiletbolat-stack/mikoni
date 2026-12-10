# Mikoni: Architecture Gaps

This file separates confirmed implementation gaps from assumptions. No architecture was changed while preparing this audit.

## Confirmed problems

### 1. Two disconnected memory architectures

**Evidence**

- [mikoni_memory.py](../mikoni_memory.py) uses `mikoni_long_term_memory` in project `.chroma_db`.
- [mikoni_sqlite.py](../mikoni_sqlite.py) contains knowledge documents and facts.
- [mikoni_retrieval.py](../mikoni_retrieval.py) uses knowledge SQLite and `mikoni_knowledge_chunks_v1`.
- [mikoni.py](../mikoni.py) imports only `MemoryStore`, not the retrieval engine or SQLite repository.

**Impact**

The active voice loop cannot retrieve SQLite facts, Obsidian documents, FTS5 matches, or knowledge Chroma chunks. It also cannot reconcile short-term and structured memory.

**Severity:** critical.

### 2. SQLite facts are not the active voice memory source

**Evidence**

The active fact parser and extraction code write `[subject]: fact` entries directly to legacy Chroma metadata/documents.

**Impact**

SQLite fact status, validity, supersession, approval, confidence, and source metadata are bypassed for normal voice fact extraction.

**Severity:** critical.

### 3. Legacy and knowledge vector stores use different models and paths

**Evidence**

- Legacy: `.chroma_db`, `mikoni_long_term_memory`
- Knowledge: `chroma_knowledge`, `mikoni_knowledge_chunks_v1`

Both happen to use the same model name today, but they have independent clients and reconciliation paths.

**Impact**

There can be duplicate data, inconsistent embeddings, and no unified retrieval ranking.

**Severity:** critical.

### 4. No active hybrid retrieval in the voice loop

**Evidence**

`MemoryStore.format_for_prompt()` performs direct top-K Chroma query. `_ask_llm()` never calls `RetrievalEngine`.

**Impact**

The voice assistant does not receive structured facts, FTS5 hits, conflict handling, provenance, or calibrated knowledge-vector filtering.

**Severity:** critical.

### 5. Legacy migration test defect — FIXED

**Evidence**

Python 3.12 unittest run reproduced:

`table memory_write_ops already exists`

for v1 migration.

**Impact**

Existing installations on a v1 schema may fail to reach schema v4.

**Severity:** fixed for tested migration paths; migration v1→v4 requires full suite verification.

### 6. Hard-coded Groq credential

**Evidence**

[mikoni_config.py](../mikoni_config.py) contains a `GROQ_API_KEY` assignment, while [README.md](../README.md) says that the key should be environment-provided.

**Impact**

Credential disclosure, rotation difficulty, and accidental source sharing.

**Severity:** critical security gap.

### 7. Episodic SQLite entity is not implemented

**Evidence**

`memory_links` accepts `episode` as a source/target type, but no `episodes` table or episode repository was found. Active episodes are written as text to legacy Chroma.

**Impact**

No structured events, summaries, timestamps, or episode relationships in SQLite.

**Severity:** high.

### 8. Fact extraction parser is lossy

**Evidence**

`MemoryStore._parse_extracted_facts()` accepts only `- [Context]: value` or `- [Name]: value` patterns. Subject names become speaker metadata; relation/value structure is not preserved.

**Impact**

No normalized subject/relation/value facts or durable source event in the active voice path.

**Severity:** high.

### 9. Fact conflict and supersession are missing in voice memory

**Evidence**

Voice `add_fact()` uses deterministic text/speaker/type upsert IDs. It does not supersede contradictory facts or expose validity periods.

**Impact**

Outdated and conflicting facts can coexist.

**Severity:** high.

### 10. Vector threshold not available as a default in voice memory

**Evidence**

The knowledge retrieval engine defaults to no vector threshold unless explicitly calibrated. Legacy voice memory performs an unfiltered top-K query.

**Impact**

The legacy memory path can add weakly relevant or unrelated facts to prompts.

**Severity:** high.

### 11. Missing automated active voice retrieval tests

**Evidence**

Tests cover `MikoniAssistant` TTS behavior and isolated retrieval components, but no test demonstrates `_ask_llm()` calling knowledge retrieval and receiving a formed context.

**Impact**

Integration regressions can occur without a failing test.

**Severity:** high.

### 12. Chroma synchronization is not transactional

**Evidence**

SQLite mutations and FTS triggers happen before the vector worker completes. `index_jobs` provides retry state, but there is no atomic SQLite/Chroma transaction.

**Impact**

Temporary or prolonged SQLite/Chroma drift is possible.

**Severity:** high.

### 13. Legacy importer is isolated and not canonical

**Evidence**

The legacy tables remain staging-only and are explicitly not queried by retrieval or the voice assistant.

**Impact**

Imported records require a separate promotion workflow that is not implemented in the active voice path.

**Severity:** high.

### 14. Obsidian writes are optional and not automatic

**Evidence**

There is no active GUI or watcher. Scanning and memory Markdown sync are explicit CLI/library operations.

**Impact**

The user could assume Obsidian is continuously indexed, when it is not.

**Severity:** medium.

### 15. README memory description is outdated

**Evidence**

The README describes the long-term voice facts as `.chroma_db`, which matches legacy code, but does not explain the knowledge SQLite/FTS5/Chroma system or that it is not used by the voice loop.

**Impact**

Architecture decisions may be made from stale assumptions.

**Severity:** medium.

## Partial implementations

### Memory Writer

Implemented:

- exact and possible duplicate detection,
- conflicts,
- supersession,
- idempotency,
- Vault Markdown sync.

Not connected:

- active `MikoniAssistant` fact extraction,
- SQLite-to-voice retrieval,
- approval UI.

### Hybrid Retrieval

Implemented:

- intent classification,
- structured/FTS5/vector channels,
- RRF,
- deduplication,
- reranking,
- filtering,
- context assembly,
- diagnostics.

Missing:

- active voice integration,
- automatic vector calibration,
- entity and relationship population from voice facts,
- unified SQLite fact source.

### SQLite

Implemented:

- schema,
- migration framework,
- FTS5,
- vector jobs,
- legacy staging,
- fact/entity/document relationships.

Missing:

- episode table,
- active voice connection,
- migrated canonical fact API for the voice loop.

## Assumptions requiring validation

1. The voice-memory Chroma collection may contain old JSON-migration imports or manually inserted records. Read-only inventory is recommended before migration.
2. Obsidian may or may not be configured in a real installation. No Vault was inspected.
3. The knowledge SQLite database may exist but remain unindexed. Database inspection should be read-only.
4. One embedding model name in configuration does not prove that legacy and knowledge vectors are compatible at runtime.
5. No performance baseline exists for real Windows user data.

## Dependency and configuration concerns

- `GROQ_API_KEY` is not an environment-backed setting despite the README.
- Retrieval defaults are distributed across `mikoni_retrieval.py` and `mikoni_vector_index.py`.
- Legacy memory defaults are in `mikoni_config.py`.
- Obsidian settings are environment variables.
- Knowledge Chroma and legacy Chroma are not centrally named in one configuration object.
- `PyYAML` is required for Obsidian and memory writing.
- The test environment does not always contain `chromadb`, `PyYAML`, or Groq runtime dependencies.

## Test coverage gaps

Present:

- SQLite schema and repositories,
- FTS5 search,
- Obsidian scanner and safety,
- memory writer,
- retrieval ranking and context,
- vector worker/index metadata,
- legacy importer,
- TTS/service mocks.

Missing or weak:

- full `_ask_llm()` to retrieval integration,
- SQLite-to-voice fact flow,
- legacy and knowledge Chroma cross-store reconciliation,
- automatic Obsidian scan before a voice query,
- end-to-end voice update/deletion,
- real Groq API success/failure,
- real Windows audio/device workflow,
- migration v1→v4 regression fixed and rerun,
- concurrent SQLite and Chroma consistency,
- episode lifecycle.

## Performance and scaling risks

- legacy Chroma queries are direct top-K queries with no result quality threshold,
- `MemoryStore._compress_memory()` searches all relevant legacy facts with semantically similar text,
- RRF fetches candidates across channels and reranks in memory,
- Obsidian scans full allowed directories and compares hashes,
- SQLite fact search is implemented in Python/SQL repository methods and may need indexes for larger fact sets,
- memory links use polymorphic IDs and are not constrained to valid target records,
- context construction is an approximate character/token implementation,
- a full knowledge rebuild processes 128-record batches and re-embeds all current chunks.

## Confirmed readiness for Variant B

**Ready to preserve:**

- SQLite repository and migrations,
- FTS5 virtual table/triggers,
- knowledge Chroma worker,
- retrieval engine core,
- Markdown parser and MemoryWriter safety checks,
- vector index jobs,
- tests for isolated components.

**Requires integration:**

- active voice memory,
- structured fact extraction,
- approved fact lifecycle,
- episodes,
- unified configuration,
- user-facing source context.

**Requires replacement:**

- direct legacy voice Chroma as canonical memory,
- no-reconciliation dual Chroma model,
- ad hoc fact text parser.

