# Mikoni: Current Architecture

## 1. Scope and evidence

This document describes the implementation that is present after the cleanup on branch `cleanup/rag-memory-audit`. It is based on executable Python modules, SQLite schema/migration code, test files, and configuration. It does not assume that documentation is authoritative.

**Status labels**

- **CONFIRMED** — visible in executable code or safe tests.
- **PARTIALLY IMPLEMENTED** — present but not connected to the complete voice workflow.
- **NOT IMPLEMENTED** — absent from the implementation.
- **UNKNOWN** — source evidence does not establish behavior.
- **LEGACY** — older or isolated implementation.

## 2. Executive summary

Mikoni currently has two separate memory architectures.

1. **Active voice memory** is implemented by `MemoryStore` and uses short-term in-memory messages plus a legacy project-local Chroma collection.
2. **Knowledge memory/retrieval** is implemented by SQLite, FTS5, a separate knowledge Chroma collection, Obsidian parsing, memory writing, and `RetrievalEngine`.

These two architectures are not connected by the active voice request path. [mikoni.py](../mikoni.py), [mikoni_memory.py](../mikoni_memory.py), and [mikoni_services.py](../mikoni_services.py) do not import `RetrievalEngine`, `MemoryRepository`, or `mikoni_vector_index`.

### General architecture

```mermaid
flowchart LR
    U[User] -->|audio or hotkey| UI[MikoniApp]
    UI --> A[MikoniAssistant]
    A --> AU[AudioCapture]
    A --> STT[Groq transcription]
    STT --> ASK[_ask_llm]
    ASK --> STM[Short-term history]
    ASK --> VMC[Legacy voice-memory Chroma]
    ASK --> GROQ[Groq chat]
    GROQ --> TTS[Edge TTS]
    TTS --> OUT[Speakers]
    ASK -->|successful exchange| VMW[Vector fact write]
    ASK -->|threshold| COMP[LLM fact compression]

    OBS[Obsidian Markdown] -. optional CLI scan .-> MDB[SQLite knowledge catalog]
    MDB -. triggers .-> FTS[FTS5]
    MDB -. index jobs .-> KV[Knowledge Chroma collection]
    RET[RetrievalEngine] -. independent CLI/library use .-> MDB
    RET -. optional .-> KV
    MW[MemoryWriter] --> MDB
    MW -. managed Markdown sync .-> OBS
```

## 3. Module inventory

| File | Purpose | Main functions/classes | Dependencies | Use and status |
|---|---|---|---|---|
| [mikoni.py](../mikoni.py) | Application entry point and voice workflow | `MikoniAssistant`, hotkey chains, `_ask_llm`, `_process_full_reply` | audio, config, memory, services, UI | Active |
| [mikoni_ui.py](../mikoni_ui.py) | CustomTkinter control panel, popups, hotkeys, logs | `MikoniApp`, `PopupInput`, `HotkeyListener`, `LiveLogWindow` | customtkinter, win32gui primitives | Active GUI |
| [mikoni_audio.py](../mikoni_audio.py) | Audio capture and loopback-safe buffering | `AudioCapture`, `find_device` | sounddevice, soundfile, scipy, numpy | Active |
| [mikoni_services.py](../mikoni_services.py) | Groq STT/chat, voice profiles, TTS | `GroqService`, `VoiceProfileManager`, `SpeechOutput` | groq, edge_tts, resemblyzer, numpy | Active |
| [mikoni_memory.py](../mikoni_memory.py) | Short-term history and legacy voice Chroma memory | `MemoryStore`, `_compress_memory` | chromadb, sentence-transformers | Active voice memory |
| [mikoni_config.py](../mikoni_config.py) | Prompt, model, device, memory, and vector settings | constants | standard library | Active, plus a hard-coded credential risk |
| [mikoni_sqlite.py](../mikoni_sqlite.py) | Knowledge source repository and migrations | `MemoryRepository`, table methods, FTS search | sqlite3 | Active library/CLI, currently independent of voice loop |
| [mikoni_retrieval.py](../mikoni_retrieval.py) | Intent, structured/FTS/vector retrieval, RRF, context | `RetrievalEngine`, `RetrievalContextBuilder` | SQLite, vector index | Independent retrieval pipeline |
| [mikoni_vector_index.py](../mikoni_vector_index.py) | Knowledge Chroma worker and collection management | `ChromaVectorStore`, `SentenceTransformerProvider`, `process_pending_jobs` | chromadb, sentence-transformers, SQLite | Independent indexing CLI/library |
| [mikoni_obsidian.py](../mikoni_obsidian.py) | Read-only Vault scanner and Markdown parser | `load_vault_config`, `read_markdown_file`, `scan_vault` | PyYAML, SQLite | Optional CLI tool |
| [mikoni_memory_writer.py](../mikoni_memory_writer.py) | Prepared fact writes and Vault Markdown sync | `MemoryWriter`, `MemoryDraft`, `preview_save`, `save_memory` | SQLite, Obsidian config, PyYAML | Optional/library writer |
| [mikoni_legacy_import.py](../mikoni_legacy_import.py) | Import/stage legacy database records | importer and report classes | SQLite | Legacy staging CLI |
| [mikoni_paths.py](../mikoni_paths.py) | Resolves `MIKONI_DATA_DIR` or LOCALAPPDATA | `get_data_dir` | standard library | Active for knowledge data |
| [MEMORY_STORAGE.md](../MEMORY_STORAGE.md) | Detailed storage/retrieval documentation | N/A | N/A | Documentation |

## 4. Main voice request lifecycle

```mermaid
sequenceDiagram
    participant User
    participant Hotkey as HotkeyListener
    participant Assistant as MikoniAssistant
    participant Audio
    participant Groq
    participant Memory as MemoryStore Legacy Chroma
    participant TTS

    User->>Hotkey: Press Alt+R/Y/Backslash/etc.
    Hotkey->>Assistant: Callback
    Assistant->>Audio: Capture or read buffer
    Assistant->>Groq: Transcribe audio (except direct-say/template)
    Groq-->>Assistant: Recognized text
    Assistant->>Assistant: Format prompt/modifiers
    Assistant->>Memory: format_for_prompt(query)
    Memory-->>Assistant: Legacy Chroma documents
    Assistant->>Groq: SYSTEM_PROMPT + memory context + history + user prompt
    Groq-->>Assistant: Answer
    Assistant->>Memory: remember_exchange()
    Assistant->>TTS: Speak answer
    Assistant-->>Memory: trigger fact compression
    Assistant-->>Memory: Add episodic exchange fact asynchronously
```

### Stage details

| Stage | Implementation | Input | Output |
|---|---|---|---|
| 1. User action | `HotkeyListener` callbacks in [mikoni.py](../mikoni.py) | Windows hotkey | `run_guarded` job |
| 2. Audio capture | `AudioCapture.get_audio_bytes()` | circular audio buffer | WAV `BytesIO` |
| 3. Recognition | `GroqService.transcribe()` | WAV | filtered Russian text |
| 4. Prompt formation | `_process_full_reply`, `_instant_response`, `_process_template` | heard text and UI modifiers | prompt string |
| 5. Memory context | `MemoryStore.format_for_prompt()` | query text | legacy Chroma documents formatted into prompt |
| 6. History | `snapshot_history()` | none | at most 10 messages, configured 400-character clip |
| 7. LLM call | `GroqService.chat()` | messages | answer or no answer |
| 8. Response | `_speak_answer()` | answer text | Edge TTS and log output |
| 9. Memory update | `remember_exchange()`, `trigger_compression_if_needed()`, `add_fact()` | answer/exchange | legacy Chroma upsert, possible fact compression |

**CONFIRMED:** the active voice loop does not call `RetrievalEngine` or search the knowledge SQLite/FTS5/Chroma pipeline.

**CONFIRMED:** `_ask_llm()` uses `MemoryStore.format_for_prompt()`, which performs a direct semantic query against the legacy `mikoni_long_term_memory` collection.

## 5. Short-term memory

Short-term state is process-local in `MemoryStore.short_term_history`.

- Messages are dictionaries with `role` and `content`.
- `_clip` limits each message to `MAX_HISTORY_MSG_CHARS = 400`.
- `remember_exchange()` keeps at most `MAX_HISTORY_MESSAGES = 10`.
- If a length guard leaves a partial assistant message at the head, it removes that message to preserve a user-first sequence.
- `_ask_llm()` appends history before the current user prompt.
- History is lost when the process exits.

The active memory path does not use SQLite short-term state.

## 6. Long-term memory

### Active legacy voice memory

`MemoryStore` creates a persistent Chroma collection in `<project_dir>/.chroma_db`:

- collection: `mikoni_long_term_memory`
- embedding model: `paraphrase-multilingual-MiniLM-L12-v2`
- HNSW space: cosine
- IDs: SHA-256 of normalized text, speaker, and type
- upsert documents and metadata
- direct `collection.query()` returns the top `VECTOR_MEMORY_TOP_K = 5` documents

Metadata includes timestamp and optional speaker/type fields. Profile loading reads `speaker` and `type` values from collection metadata.

### Structured knowledge memory

The knowledge repository in [mikoni_sqlite.py](../mikoni_sqlite.py) defines facts, entities, documents, chunks, links, index jobs, and import staging.

Facts support:

- types: `profile`, `project_knowledge`, `session_event`, `interaction_rule`
- statuses: `proposed`, `active`, `superseded`, `retracted`
- subject/relation/value
- scope and source
- timestamps and validity periods
- confidence
- supersession
- canonical document
- metadata JSON

**CONFIRMED:** there is no active voice-loop import of this repository.

**CONFIRMED:** SQLite is the source for knowledge/Obsidian retrieval and vector rebuild operations.

**PARTIALLY IMPLEMENTED:** facts exist in SQLite, but the main memory writer is separate and the active voice loop does not write facts to SQLite.

### Episodic memory

The active `_ask_llm()` path:

1. adds each successful exchange to short-term history,
2. asynchronously calls `MemoryStore.add_fact()` with an exchange string,
3. uses metadata `type="episodic_exchange"`,
4. writes the text directly to legacy Chroma.

There is no episodic table in the SQLite schema and no dedicated episode retrieval object. The `memory_links` type list mentions `episode`, but no `episodes` table or population code was found.

**PARTIALLY IMPLEMENTED:** exchange compression and episodic Chroma writes exist.

**NOT IMPLEMENTED:** SQLite episodic memory.

### Summarization and fact extraction

When short-term history reaches `MEMORY_COMPRESSION_THRESHOLD = 8`, or when forced:

- the first `len(history) - 4` messages are selected for compression,
- current facts are semantically retrieved from legacy Chroma,
- the LLM parses `[Name/Context]: fact` lines,
- extracted facts are written as legacy Chroma vectors,
- processed history is removed while retaining the newest entries.

There is no SQLite fact extraction call in this active code path.

## 7. SQLite architecture

### Storage location

`get_data_dir()` does not create directories:

1. `MIKONI_DATA_DIR`, if set as an absolute path.
2. `%LOCALAPPDATA%\Mikoni\data`.
3. fallback `<home>\AppData\Local\Mikoni\data`.

The knowledge database is `mikoni_knowledge.sqlite3`.

### Connection and migration behavior

`MemoryRepository` opens connections in read-only or write contexts. `initialize()`:

- rejects data paths inside an Obsidian Vault,
- inspects `PRAGMA user_version`,
- verifies application ID and schema,
- applies additive migrations,
- verifies required tables and FTS5 availability.

Current `SCHEMA_VERSION = 4`.

The migration path is 1 → 2 → 3 → 4. The test suite exposed a baseline migration defect where schema v1 to v3/v4 can attempt to create `memory_write_ops` twice.

### Table inventory

| Table | Purpose | Main fields | Relationships | Usage |
|---|---|---|---|---|
| `documents` | Indexed Markdown and memory documents | ID, source type/path, title, hash, status, metadata | parent of chunks | Obsidian scan and retrieval |
| `chunks` | Document fragments | document ID, position, section, text, hash | belongs to document | FTS, vectors, context |
| `entities` | Canonical entities | type, canonical/normalized name, aliases | no foreign-key table for links | structured retrieval filters |
| `memory_facts` | Structured facts | fact type, subject/relation/value, status, validity, confidence | self-supersedes and document link | fact retrieval/writer |
| `memory_links` | Generic graph relationships | source/target type and ID, relation | polymorphic, no FK enforcement | supersession and future graph use |
| `index_jobs` | Derived FTS/Chroma synchronization queue | object, operation, status, attempts, lease | object ID not foreign-keyed | vector worker |
| `legacy_import_batches` | Legacy importer runs | source fingerprint, summary | parent of records | staging only |
| `legacy_import_records` | Imported source snapshots | source table/PK/hash/JSON, classification | batch FK | staging only |
| `legacy_import_conflicts` | Imported value conflicts | batch/source/incoming/existing | batch and record FKs | staging review |
| `memory_write_ops` | Idempotency and Markdown sync status | idempotency key, request hash, memory ID | fact FK | memory writer |
| `chunk_fts` | FTS5 virtual table | chunk/document/text/section/title | mirrors chunk/document | lexical search |

Indexes exist for chunk document/position, entity normalized name, fact status/subject/scope, link source/target, import records, index jobs, and write synchronization.

### Sources of truth

**CONFIRMED:** for structured knowledge documents, chunks, facts, entities, links, jobs, and import staging, SQLite is the primary implementation source.

**NOT IMPLEMENTED:** the active voice memory is not backed by SQLite.

**CONFIRMED:** both Chroma indexes are derived or independent caches. The knowledge Chroma collection is explicitly rebuilt from SQLite chunks.

## 8. FTS5

The virtual table [mikoni_sqlite.py](../mikoni_sqlite.py) indexes:

- chunk text
- section path
- document title
- unindexed chunk/document IDs

The tokenizer is `unicode61`.

### Synchronization

- chunk insert: adds FTS row and queues a vector `add` job,
- chunk update: deletes/reinserts FTS row and queues a vector `update`,
- chunk delete: deletes FTS row and queues a vector `delete`,
- document title/status update: rebuilds relevant FTS rows,
- document metadata update: queues chunk vector updates.

No trigger updates an FTS fact index because facts are retrieved structurally rather than from FTS.

### Search behavior

`search_fts5()`:

- splits user input into Unicode and alphanumeric terms,
- individually quotes terms,
- applies a parameterized FTS5 expression,
- uses AND semantics,
- accepts no raw FTS syntax from user input,
- retrieves chunk, document, source, title, section, and BM25 rank.

It handles exact names, identifiers, and shared terms. It is weaker for synonyms, paraphrases, typos, and conceptual queries. Those are the intended Chroma/embedding channels.

## 9. ChromaDB and embeddings

There are two separate implementations:

### Voice-memory Chroma

- project or configured base dir plus `VECTOR_DB_DIR`
- default `.chroma_db`
- collection `mikoni_long_term_memory`
- direct sentence-transformer embedding function
- model `paraphrase-multilingual-MiniLM-L12-v2`
- cosine HNSW metadata
- documents: exchange/fact text
- metadata: timestamp, speaker, type

This store is not reconciled with SQLite.

### Knowledge Chroma

- `MIKONI_DATA_DIR/chroma_knowledge`
- collection `mikoni_knowledge_chunks_v1`
- same embedding model
- normalized embeddings
- cosine distance
- metadata includes document, source, path, title, section, content hash, metadata version, and optional project ID
- persistent Chroma SQLite plus HNSW files

The knowledge vector worker:

1. claims queued chunk jobs,
2. reads current chunk records from SQLite,
3. embeds chunk text,
4. upserts vectors,
5. deletes vectors for missing chunks,
6. completes/retries/fails jobs.

Vector search reconciles returned IDs against current SQLite chunks and verifies content hashes.

## 10. Hybrid retrieval

### Entry

`RetrievalEngine.retrieve()` accepts:

- query
- optional history
- entities
- filters
- token budget
- `force_knowledge_search`

It deterministically classifies intent using regex and entity mentions.

General queries have no channels. Profile, project, session, historical, interaction-rule, or mixed intent enables structured, FTS5, and vector channels.

### Retrieval sequence

```mermaid
flowchart TD
    Q[User query] --> H[History and entity enrichment]
    H --> I[Deterministic intent classification]
    I -->|general| G[No channels]
    I -->|memory category| S[Structured facts]
    I -->|memory category| F[FTS5 chunks]
    I -->|memory category| V[Vector chunks]
    S --> R[Channel candidate lists]
    F --> R
    V --> R
    R --> RRF[RRF weighted merge]
    RRF --> DD[Identity/text deduplication]
    DD --> RR[Deterministic reranking]
    RR --> CF[Conflict and source filters]
    CF --> CB[Token-bounded context builder]
    CB --> OUT[Context and provenance diagnostics]
```

### Channel behavior

**Structured:**

- searches active facts by terms and scope,
- for profile/interaction/session plus temporal clues, may fall back to scope-typed facts,
- returns facts and linked entity/project metadata.

**FTS5:**

- creates quote-safe terms,
- searches up to eight query terms,
- records first 1-based occurrence rank,
- accepts indexed chunks only.

**Vector:**

- searches one or more query variants,
- applies cosine threshold only if explicitly configured,
- reconciles vector IDs with SQLite,
- rejects stale IDs and content-hash mismatches.

Without `max_cosine_distance` and without calibration override, vector candidates are excluded.

### RRF and ranking

RRF is confirmed:

`weight / (k + rank)`

Defaults:

- structured = 1.5
- FTS5 = 1.0
- vector = 0.8
- k = 60

Native BM25 and cosine scales are not combined directly.

Deduplication merges:

- identical candidate IDs,
- matching subject/relation/value/scope fact identities,
- exact normalized text when metadata identities agree.

The reranker adds transparent tie-break features for intent, source, metadata, literal query coverage, channel count, recency, confidence, and validity.

### Filtering and context

- source type must be `obsidian` or `mikoni_memory`,
- project/entity/memory-type/source filters are enforced,
- expired, future, retracted, superseded, conflicting, and history-sensitive facts are handled,
- context JSON includes kind, source, content, path, section, validity, and event metadata,
- the approximate context budget is 3 characters per token,
- if no item fits, retrieval returns empty context and diagnostics.

### Independence and failure behavior

- channel failures are captured in `diagnostics.channel_errors`,
- structured/FTS candidates remain available if vector fails,
- an unavailable vector store contributes no candidates,
- FTS and structured are independent of the vector threshold,
- general intent performs no retrieval,
- the engine is a read-only library/CLI pipeline and is not invoked by the active voice loop.

## 11. Obsidian integration

### Configuration

Obsidian is configured through environment variables:

- `MIKONI_OBSIDIAN_VAULT`: existing absolute Vault path
- `MIKONI_OBSIDIAN_INCLUDE_DIRS`: semicolon-separated explicit relative directories

The database and vector index must remain outside the Vault.

### Scan behavior

The scanner:

- follows only explicit included roots,
- refuses `.obsidian`, `.trash`, `.git`, `.svn`, `.cache`, `node_modules`, and temporary Markdown names,
- ignores directory and file symlinks that escape allowed roots,
- reads only UTF-8 Markdown,
- extracts YAML frontmatter,
- honors `ai_index: false` and `ai_exclude: true`,
- chunks Markdown by heading and token budget,
- resolves wikilinks,
- compares content hashes and source modification times,
- marks deleted sources missing,
- never writes to source Markdown during indexing.

### SQLite and Chroma flow

Markdown scanning creates or updates SQLite documents and chunks. Chunk mutations queue `index_jobs`; an explicit vector worker embeds the chunks and updates the knowledge Chroma collection.

There is no watcher or scheduled automatic scan in the active application.

### Memory Writer

`MemoryWriter`:

- validates `MemoryDraft`,
- checks exact normalized subject/relation/value matches,
- detects same-subject conflicts,
- detects possible duplicates by token overlap,
- creates proposed facts for conflicts/uncertain duplicates,
- stores a supersession link for explicitly superseding facts,
- creates an idempotency operation,
- queues/attempts Markdown synchronization.

Managed Markdown is only written below `<Vault>/Mikoni/Memory`. The writer refuses symlinks, unmanaged overwrite targets, escaped paths, and managed-directory symlinks.

## 12. Configuration and dependencies

### Memory configuration

In [mikoni_config.py](../mikoni_config.py):

- `MAX_HISTORY_MESSAGES`
- `MAX_HISTORY_MSG_CHARS`
- `MEMORY_COMPRESSION_THRESHOLD`
- `MEMORY_COMPRESSION_RETAIN`
- `VECTOR_DB_DIR`
- `VECTOR_MEMORY_COLLECTION`
- `VECTOR_EMBEDDING_MODEL`
- `VECTOR_MEMORY_TOP_K`
- `FACT_EXTRACTION_PROMPT`

### Retrieval and knowledge configuration

Retrieval defaults are code constants in [mikoni_retrieval.py](../mikoni_retrieval.py), not values from `mikoni_config.py`.

Knowledge vector defaults are code constants in [mikoni_vector_index.py](../mikoni_vector_index.py).

These two configuration areas are not centrally registered.

### Obsidian configuration

Obsidian settings are environment-only.

### Dependencies

Confirmed direct usage:

- `customtkinter`: GUI
- `pywin32`: Windows window scanning
- `numpy`, `sounddevice`, `soundfile`, `scipy`: audio
- `edge-tts`: speech synthesis
- `groq`: transcription and chat
- `resemblyzer`: voice embeddings
- `chromadb`: both Chroma implementations
- `sentence-transformers`: embeddings
- `PyYAML`: Markdown frontmatter

No dependency removal was performed.

## 13. Testing and operational evidence

A Python 3.12 unittest run using temporary directories ran 130 tests, with:

- 127 pass outcomes,
- 1 skip,
- 1 missing-`chromadb` import error,
- 1 legacy migration error.

The migration error is:

`table memory_write_ops already exists`

It occurs while migrating a v1 temporary database.

The Chroma search-index suite could not import `chromadb` in the selected Python 3.12 environment.

The active GUI, microphone, Groq API, Edge TTS, and production data stores were not launched or opened for mutation.

## 14. Mermaid diagrams

### Overall architecture

```mermaid
flowchart TB
    subgraph ACTIVE[Active voice system]
        UI[CustomTkinter GUI]
        HOT[Hotkey callbacks]
        MIC[AudioCapture]
        STT[Groq transcription]
        VM[MemoryStore]
        VCH[Legacy voice Chroma]
        LLM[Groq chat]
        TTS[Edge TTS]
    end

    subgraph KNOWLEDGE[Independent knowledge system]
        OBS[Obsidian Markdown]
        SQL[SQLite source repository]
        FTS[chunk_fts FTS5]
        JOB[index_jobs]
        KCH[Knowledge Chroma]
        RET[RetrievalEngine]
        W[MemoryWriter]
    end

    UI --> HOT --> MIC --> STT --> LLM
    VM --> VCH
    VM --> LLM
    LLM --> TTS
    OBS -. scan .-> SQL
    SQL --> FTS
    SQL --> JOB --> KCH
    SQL --> RET
    KCH --> RET
    W --> SQL
    W -. managed markdown .-> OBS
```

### User request lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant H as Hotkey
    participant M as MikoniAssistant
    participant A as Audio/Groq STT
    participant MEM as Legacy MemoryStore
    participant G as Groq LLM
    participant S as SpeechOutput

    U->>H: Trigger
    H->>M: guarded callback
    M->>A: capture and transcribe
    A-->>M: heard text
    M->>MEM: semantic context query
    MEM-->>M: documents
    M->>MEM: snapshot short-term history
    M->>G: system prompt + context + history + prompt
    G-->>M: answer
    M->>MEM: remember exchange
    M->>S: synthesize
    M-->>MEM: async fact write/compression
```

### Memory architecture

```mermaid
flowchart LR
    SH[Short-term in-process history] --> CP[LLM fact compression]
    CP --> VC[Legacy .chroma_db]
    EX[Exchange answer] --> VC
    PR[Voice profile] --> VC

    SQL[SQLite knowledge catalog] --> FACT[Memory facts]
    SQL --> ENT[Entities]
    SQL --> DOC[Documents]
    SQL --> CHK[Chunks]
    SQL --> LINK[Memory links]
    DOC --> CHK
    CHK --> FTS[FTS5]
    CHK --> JOB[Index jobs]
    JOB --> KCH[Knowledge Chroma]

    OBS[Obsidian] -. optional scan .-> DOC
    MW[MemoryWriter] --> FACT
    MW -. Markdown sync .-> OBS
```

### SQLite to indexes

```mermaid
flowchart TD
    DOC[documents] --> CHUNK[chunks]
    CHUNK -->|insert/update/delete trigger| FTS[chunk_fts]
    CHUNK -->|insert/update/delete trigger| JOB[index_jobs]
    DOC -->|title/status/metadata trigger| FTS
    DOC -->|metadata/title/status trigger| JOB
    JOB --> WORKER[Vector worker]
    WORKER --> CHROMA[Knowledge Chroma]
    SQLFACT[memory_facts] --> RETR[RetrievalEngine structured channel]
    FTS --> RETR
    CHROMA --> RETR
```

### Hybrid retrieval

```mermaid
flowchart LR
    Q[Query] --> INT[Intent regex and entities]
    INT --> STRUCT[Structured fact search]
    INT --> FTS[Quoted FTS5 search]
    INT --> VECTOR[Chroma semantic search]
    STRUCT --> RRF[RRF score weight over rank]
    FTS --> RRF
    VECTOR --> RRF
    RRF --> DEDUP[Dedup candidate identity/text]
    DEDUP --> RERANK[Transparent rerank]
    RERANK --> FILTER[Source/time/conflict filters]
    FILTER --> CONTEXT[Token-bounded context]
```

### Obsidian flow

```mermaid
flowchart LR
    CFG[Vault + include directories] --> WALK[Safe Markdown walk]
    WALK --> PARSE[Frontmatter/chunks/wikilinks]
    PARSE --> SQL[SQLite documents and chunks]
    SQL --> FTS[FTS5 trigger]
    SQL --> JOB[Index job]
    JOB --> EMB[Sentence Transformers]
    EMB --> CHR[Knowledge Chroma]
    MW[MemoryWriter] --> SQL
    MW -->|allowed Mikoni/Memory only| VAULT[Obsidian Vault]
```
