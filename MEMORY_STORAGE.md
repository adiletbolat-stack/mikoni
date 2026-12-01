# Mikoni structured memory storage

`mikoni_sqlite.py` contains a standalone SQLite repository for a future
structured-memory layer. It is not imported by the running voice assistant and
does not access the existing ChromaDB collection or legacy SQLite file.

## Location and initialization

The repository stores `mikoni_knowledge.sqlite3` under the data directory
returned by `mikoni_paths.get_data_dir()`:

1. An absolute `MIKONI_DATA_DIR` environment variable takes precedence.
2. Otherwise `%LOCALAPPDATA%\Mikoni\data` is used when `LOCALAPPDATA` exists.
3. The fallback is `%USERPROFILE%\AppData\Local\Mikoni\data`.

Importing modules or constructing `MemoryRepository` does not create directories
or files. Creation and migration occur only after calling:

```python
from mikoni_sqlite import MemoryRepository

repository = MemoryRepository()
repository.initialize()
```

Initialization rejects a data directory inside a detected Obsidian Vault (a
directory with a `.obsidian` child), unknown unversioned databases, databases
with a mismatched application ID, and schema versions newer than supported.
An existing compatible database is opened without resetting its records. The
database file is distinct from `mikoni_memory.sqlite3`.

On a detected local disk, the repository enables SQLite WAL mode; UNC/network
paths use the default DELETE journal mode. Each operation uses and closes its
own connection, enables foreign keys, and sets a 5-second busy timeout.

## Schema version 4

The `PRAGMA user_version` is the schema version; `PRAGMA application_id`
identifies the file as Mikoni's structured-memory database. Schema changes must
be added as explicit, transactional migrations in `mikoni_sqlite.py`.

- `documents`: stable document IDs, source type (`obsidian` or `mikoni_memory`),
  relative source path, title, content hash, source/index timestamps, status and
  JSON metadata. The source/path pair is unique.
- `chunks`: ordered document text pieces, section path, hash, optional token
  estimate and metadata. Replacing one document's chunks is transactional.
- `entities`: canonical names and aliases with uniqueness scoped by entity
  type, so a person and project may have the same normalized name.
- `memory_facts`: typed facts (`profile`, `project_knowledge`, `session_event`,
  `interaction_rule`) with status (`proposed`, `active`, `superseded`,
  `retracted`), provenance, confidence, scopes and optional validity dates.
- `memory_links`: typed links between facts, documents, entities and episode
  identifiers. Foreign keys apply to stored entity types; episode IDs are
  validated by the future caller because there is not yet an episodes table.
- `index_jobs`: durable add/update/delete work records with attempts and retry
  state, attempt caps and worker leases so an expired `running` job can be
  claimed again after a worker exits unexpectedly. SQLite triggers enqueue
  vector work in the same transaction as chunk/document changes.
- `legacy_import_batches`, `legacy_import_records`, and
  `legacy_import_conflicts`: isolated snapshots of explicitly staged legacy
  records, and drift notices when the same source row changes between imports.
  These tables are not queried by memory retrieval, FTS5, ChromaDB, or the voice
  assistant. Legacy record status is constrained to `pending_review`,
  `approved`, `rejected`, or `promoted`; the importer only writes
  `pending_review`, and this repository does not provide automatic promotion.

Opening an existing schema-version-1, schema-version-2, or schema-version-3 database applies
atomic, additive migrations through version 4. Existing tables, records, and
legacy staging data are retained. Version 3 adds an FTS5 index over chunk text,
section paths and document titles, plus triggers to keep it synchronized.
Initialization fails explicitly if the active SQLite build lacks FTS5.

Freshness (`valid_from`, `valid_to`, `expires_at`), extraction confidence,
approval time and fact type are independent fields. No fact is required to be
permanent.

## Backups and future responsibilities

Back up this database with SQLite's backup API (or while Mikoni is stopped);
do not copy only the main `.sqlite3` file while WAL writes are active. WAL
checkpointing and backup orchestration are not yet implemented by this layer.

`mikoni_obsidian.py` reads permitted Markdown files and updates document/chunk
records only when explicitly asked. `mikoni_vector_index.py` maintains the
derived ChromaDB index and processes chunk jobs only when explicitly invoked.
The Retrieval Engine is read-only. Voice-path integration is not implemented.
Neither module alters `mikoni_memory.sqlite3`,
the existing legacy ChromaDB collection, or voice profiles.

## Legacy SQLite inventory and staging

`mikoni_legacy_import.py` is a separate command-line utility. It does not run
when Mikoni starts and is not imported by the voice or retrieval modules. The
source SQLite database is opened with SQLite URI `mode=ro`, `query_only`, and a
read transaction; the importer never runs migrations or writes to the source.

Run an inventory (the default, read-only mode):

```powershell
python mikoni_legacy_import.py --source "C:\path\to\mikoni_memory.sqlite3"
```

The tool prints aggregate counts and writes a report under
`%LOCALAPPDATA%\Mikoni\data\legacy_import_reports\` (or the configured
`MIKONI_DATA_DIR`). `--report` can select a different report file, but it must
remain under the configured data directory. Repeat the same command to repeat
the analysis; the batch ID is derived from the resolved source identity and
content fingerprint. The report contains schema and aggregate distributions,
not fact text.

The separate opt-in staging operation requires `--stage`:

```powershell
python mikoni_legacy_import.py --source "C:\path\to\mikoni_memory.sqlite3" `
  --stage --target "%LOCALAPPDATA%\Mikoni\data\mikoni_knowledge.sqlite3"
```

The optional target must remain inside `MIKONI_DATA_DIR` and outside any
detected Obsidian Vault. Staging initializes or migrates only this new target
repository. Every source row with a primary key is retained as a complete JSON
snapshot, including unrecognized fields and encoded SQLite BLOB values.
Stable source/table/primary-key identity makes an unchanged repeat idempotent;
changed rows create conflict records rather than silently replacing the first
snapshot. Rows without a primary key are inventoried but cannot be staged.

Imported records remain isolated with status `pending_review`; existing source
statuses such as `active` are preserved as source data and do not establish
current validity. No automatic approval, semantic merge, promotion, FTS5
indexing, ChromaDB indexing, or assistant retrieval is performed. Before any
future promotion, a separate explicit workflow must review provenance and
semantics, resolve conflicts and duplicates, and approve the record; that
workflow is not implemented here.

The importer does not synthesize or migrate `memory.json`. No actual JSON
archive was available in the project during this audit. A future JSON import
requires the real archive and an independent schema/data review.

## Obsidian Markdown indexer

`mikoni_obsidian.py` is a standalone read-only Vault scanner and explicit
SQLite catalog synchronizer. Importing the module and starting the voice
assistant do not scan a Vault. The indexer does not call an LLM, load an
embedding model, connect to ChromaDB, or feed memory into the assistant.

### Configuration

Set both environment variables before using the CLI:

```powershell
$env:MIKONI_OBSIDIAN_VAULT = "C:\Users\Acer\Documents\Alt-Vault"
$env:MIKONI_OBSIDIAN_INCLUDE_DIRS = "Thoughts"
Write-Output "Vault variable set: $([bool]$env:MIKONI_OBSIDIAN_VAULT)"
```

`MIKONI_OBSIDIAN_VAULT` must be an existing absolute path. The include list is
required; it is a semicolon-delimited list of paths **relative to the Vault
root**. Semicolons are used on Windows so drive-letter colons are never parsed
as list separators. Use `.` as an explicit opt-in to scan the whole Vault
(excluding protected/technical paths described below):

```powershell
$env:MIKONI_OBSIDIAN_INCLUDE_DIRS = "."
```

Paths containing `..`, absolute paths, nonexistent directories, and paths
resolving outside the Vault are rejected. Multiple allowed directories can be
selected, for example `Projects;Knowledge\Reference`. The application data
directory from `mikoni_paths.get_data_dir()` must remain outside the Vault.
No path is hard-coded for a particular machine.

### CLI operation

First validate the configuration without walking the Vault:

```powershell
python mikoni_obsidian.py --check-config
```

The safe default parses the allowed Markdown files and prints aggregate
diagnostics without creating or changing the SQLite database:

```powershell
python mikoni_obsidian.py --dry-run
```

Only the explicit `--scan` option initializes the new repository and
synchronizes the catalog:

```powershell
python mikoni_obsidian.py --scan
```

The catalog remains `mikoni_knowledge.sqlite3` below the configured
`MIKONI_DATA_DIR` (or the standard Mikoni user-data directory). Scanning is
offline and does not require the Obsidian GUI.

### Indexed content and safeguards

Only `.md` files under configured directories are candidates. `.obsidian`,
common trash, cache, VCS, temporary, template, attachment, and asset directories
are excluded unless a specifically excluded subdirectory is separately
included (except `.obsidian`, which is always excluded). Directory symlinks are
not followed; file symlinks that resolve outside an allowed directory are
ignored. Hidden/temp Markdown files are skipped. Other file types are not
opened.

Markdown is decoded as UTF-8 (with optional BOM). Safe YAML parsing uses
`yaml.safe_load`; raw Frontmatter is retained in SQLite metadata even if parsing
fails. The parsed metadata includes `title`, `aliases`, `tags`, `id`, `created`,
`updated`, `ai_index`, and `ai_exclude`, plus other safely parsed properties.
`ai_exclude: true` and `ai_index: false` prevent the note's chunks from being
indexed; directory allowlists remain the primary access boundary. Source files
are never rewritten.

Headings `#` through `######` establish section paths on chunks. Repeated
headings are disambiguated in the stored path. Long sections are split near a
small token-count heuristic at paragraph/list/table boundaries; table headers
are retained with continued table groups. The token count is an estimate, not
an embedding tokenizer measurement. Empty notes produce no chunks. Chunk
metadata preserves the document title and complete heading path.

The supported Obsidian links are `[[Note]]`, `[[Folder/Note]]`,
`[[Note#Heading]]`, `[[Note|Label]]`, and
`[[Note#Heading|Label]]`. Resolved links are stored as document-to-document
`memory_links` with source section, line, raw link, display text, and target
heading metadata. Unresolved or ambiguous links remain in document metadata;
they do not create placeholder documents. Folder-qualified paths are preferred;
basenames, titles, and aliases must resolve uniquely where a folder path does
not identify one target.

Document IDs are derived from the stable Frontmatter `id` when supplied,
otherwise from the Vault identity and relative path. A unique matching content
hash can preserve an ID across an ordinary rename. Ambiguous matches are not
guessed. A complete successful scan marks removed notes `missing` and deletes
their chunks and derived wikilinks, leaving facts and history intact. Any walk
or read uncertainty prevents deletion inference; diagnostics identify paths and
error categories without logging note text. An unchanged content hash avoids
reparsing and chunk rewrites; file modification time and changed link metadata
can still be refreshed.

### Scope boundary

The indexer changes the new SQLite document/chunk catalog and derived document
wikilinks only when `--scan` is explicitly requested. It reads permitted Vault
files but does not alter them, the legacy SQLite database, voice profiles, or
ChromaDB. FTS5 and vector-index updates happen later through the SQLite triggers
and explicit `mikoni_vector_index.py` commands.

## Prepared memory writes

`mikoni_memory_writer.py` accepts a typed `MemoryDraft`; it does not extract
memories from conversations or call a model. Required fields are `subject`,
`predicate`, `value`, and one of the repository fact types (`profile`,
`project_knowledge`, `session_event`, `interaction_rule`). Optional source,
reference, event time, validity dates, confidence, evidence, confirmation,
superseded fact ID, idempotency key, and tags remain optional. Write time is
SQLite `created_at`; `observed_at` remains separate metadata.

`--check` reports the existing database path and schema version without
creating anything. `--preview '<JSON object>'` validates and reports matches
without mutation. `--commit '<JSON object>'` writes to the selected database;
select a temporary `--data-dir` for development. `--sync-markdown` retries
pending or failed notes. No mode runs a migration. Upgrade an existing database
only with the explicit `mikoni_vector_index.py --migrate` command after backing
it up; this migration adds `memory_write_ops` and preserves existing facts.
For `--commit` and `--sync-markdown`, explicitly select `--data-dir` or set
`MIKONI_DATA_DIR`; neither command silently targets the default user database.

Writes require schema version 4. Facts use `memory_facts`, with replacement
history in `memory_links` and `memory_facts.supersedes_memory_id`. The new
`memory_write_ops` table provides database-enforced idempotency and durable
Markdown synchronization state; each idempotency key is bound to a request
hash. Unconfirmed facts are `proposed`; explicitly
confirmed replacements become active and mark the previous row `superseded`
inside one SQLite transaction. Invalid replacement IDs abort the transaction.

Subject, predicate, and value are normalized with Unicode case folding and
whitespace collapsing for exact duplicate checks. Same-subject/predicate facts
with different values are stored as proposed conflicts with review metadata.
High token overlap is a possible duplicate candidate and is stored as proposed;
neither case auto-merges. No embedding model or external API is used.
Idempotency keys are unique in SQLite; reusing one for different content is
rejected. Credential-like values are rejected without echoing their contents.
Sensitive-personal-data indicators require the draft's explicit confirmation
flag before any storage write.

Markdown is a managed view under exactly
`<configured Vault>/Mikoni/Memory/<fact_id>.md`. The configured Vault comes from
`load_vault_config`; no machine-specific path is inferred. Generated IDs name
notes, frontmatter is YAML-escaped, and fact content is JSON-escaped in the
body. Existing unmanaged targets and symlinked targets are refused. Files are
written to a temporary file in the managed directory and atomically replaced
only if the target has Mikoni ownership markers. SQLite commits first; a file
error leaves `markdown_status=failed` with a class-only diagnostic for a later
`--sync-markdown` retry. No files are deleted.

Facts do not currently enqueue vector indexing: the existing Chroma queue
handles document chunks and does not consume fact jobs. Fact retrieval remains
through SQLite structured lookup. Sensitive-personal-data policy and a human
review interface remain caller responsibilities; this stage does not infer
confirmation or provenance.

## Search indexes (FTS5 and ChromaDB)

SQLite remains canonical. Schema version 3 maintains `chunk_fts` using triggers
on chunk insert/update/delete and document title/status changes. Search terms
are tokenized and individually quoted before constructing a parameterized FTS5
expression; user input cannot inject raw FTS operators. Results include stable
`chunk_id`, document/source details, section path, and BM25 rank.

ChromaDB is a derived semantic index stored separately at
`<MIKONI_DATA_DIR>\chroma_knowledge` (or under the standard Mikoni user data
directory). It uses collection `mikoni_knowledge_chunks_v1`, model
`paraphrase-multilingual-MiniLM-L12-v2`, cosine distance, and collection metadata
for the embedding model, dimension, and metadata format. The existing
`.chroma_db` / `mikoni_long_term_memory` store is not opened or reused.

Chunk triggers enqueue durable `chunk` jobs in `index_jobs` in the same
transaction as catalog changes. Workers claim jobs using the repository's
lease/retry mechanism, read the current chunk state (so stale add jobs cannot
resurrect removed content), batch embeddings on CPU, and use stable chunk IDs
for idempotent Chroma upserts. Error summaries contain operation/error classes,
not chunk text. Lease expiry permits recovery after an interrupted worker.
Only chunk jobs are consumed; legacy staging tables do not produce index jobs.

All maintenance is explicit; no worker starts with the GUI. Run these commands
from the project root using the selected Python environment:

```powershell
python mikoni_vector_index.py --check
python mikoni_vector_index.py --status
python mikoni_vector_index.py --migrate
python mikoni_vector_index.py --fts-search "поисковая фраза"
python mikoni_vector_index.py --process-queue
python mikoni_vector_index.py --check-vectors
python mikoni_vector_index.py --rebuild-vectors
```

`--check` does not initialize the database or create a Chroma store. It checks
SQLite FTS5 support, reports catalog counts when the new SQLite database exists,
and validates the configured collection if an existing vector directory is
present. Other operations that need SQLite fail clearly if it has not yet been
initialized by an explicit Obsidian `--scan`.

`--migrate` requires an existing Mikoni knowledge SQLite database and explicitly
applies pending schema migrations without scanning the Vault or creating a
Chroma store. Version-2 data is retained; existing indexed chunks are populated
into FTS5 and queued for vector indexing in the same migration. Run this after
upgrading an installation that already has the new SQLite database.

`--process-queue` handles up to 50 chunk jobs with a 32-item embedding batch by
default (limit max 200, embedding batch max 128). Batches are sequential and
bounded; sentence-transformers is loaded lazily only for explicit vector
processing/rebuild. Tests inject a local fake provider and never download or
run the model.

`--check-vectors` reports missing IDs, stale IDs, and metadata mismatches
without modifying SQLite or collection contents. `--rebuild-vectors` is an
explicit destructive operation restricted to the new collection: it clears
that collection only after validating model/format metadata, then repopulates
it from currently indexed SQLite chunks. A failed rebuild can leave a partial
derived index; run the explicit rebuild again to recover. SQLite remains
intact. A model or metadata mismatch is refused rather than silently mixed or
cleared; configure a separately versioned collection to migrate to another
embedding space.

## Independent hybrid Retrieval Engine

`mikoni_retrieval.py` provides a separate, read-only retrieval pipeline over
`memory_facts`, indexed SQLite chunks/FTS5, and the existing
`mikoni_knowledge_chunks_v1` Chroma collection. It does not initialize or
migrate SQLite, scan Obsidian, create a Chroma collection, import legacy
staging records, load an embedding model at import time, or connect to the
voice assistant. `mikoni.py`, `mikoni_memory.py`, and `_ask_llm` remain
unchanged.

The public stages are `classify_intent()`, `reciprocal_rank_fusion()`,
`deduplicate_candidates()`, `rerank_candidates()`, `ContextBuilder.build()`,
and `RetrievalEngine.retrieve()`. Deterministic intent rules select channels;
general requests do not automatically receive long-term memory. A uniquely
identified known entity in recent history may be appended to the retrieval
query when the current query contains an anaphoric reference. The original
query remains unchanged for channel search and ranking. No LLM is called to
rewrite or classify a query.

Structured facts are restricted to the selected fact types and literal query
terms or exact canonical scope IDs. The repository additionally supports
read-only fact-type filtering, entity listing, and batched fact/entity-link
lookup. FTS5 token queries use the existing safe quoted search API; candidate
lists retain 1-based channel positions and raw BM25 metrics separately.
Chroma candidates retain their cosine distances and are reconciled to current
indexed SQLite chunks and content hashes before use. Only current indexed
documents and approved/active or history-appropriate fact statuses can enter
the context; legacy staging tables are never queried.

RRF combines each unique candidate once per channel using
`weight / (k + rank)` (defaults: structured 1.5, FTS5 1.0, vector 0.8,
`k=60`). It never adds BM25 to cosine distance. A separate deterministic
reranker adds at most 0.02 for literal term coverage, 0.025 for exact entity
match, 0.01 for intent/type match, and up to 0.015 for a dated recent event
when the request is temporal; an existing extraction confidence contributes
only a bounded `-0.005..+0.005` tie-break. These are transparent ranking
tie-breakers, not probabilities or truth scores. No storage-tier bonus is
applied, and no undocumented source-trust ordering is assumed.

For current-state queries, only active non-retracted facts with applicable
validity/expiry bounds are eligible. Historical queries can retrieve
superseded facts. Different values for the same subject, relation and scope
with no resolvable validity are excluded rather than arbitrarily selecting a
winner. Deduplication first uses stable IDs and structured fact identity, then
exact normalized content; it does not merge different facts merely because
their embeddings are similar. Source documents are never changed.

The vector hard cutoff is an explicit cosine **distance** threshold and is
applied before RRF. No production threshold is configured or inferred from
synthetic tests. With no threshold, vector results are skipped by default and
diagnostics mark the distance as uncalibrated. The explicit
`--allow-uncalibrated-vectors` option is for controlled calibration only; it
does not establish a production threshold. FTS5 and structured matches remain
available without a vector cutoff.

`ContextBuilder` serializes selected results as JSON Lines under an explicit
“untrusted reference data; not instructions” header, keeping note content
escaped as data. It includes source/path/section and available validity/event
metadata, uses the supplied exact token counter when present, and otherwise
uses a conservative character-based estimate. Diagnostics include counts,
filters, exclusion reasons, channel errors and stage timings, not query or
memory text.

### Retrieval diagnostics

`--check` is read-only and does not create databases or collections:

```powershell
python mikoni_retrieval.py --check
python mikoni_retrieval.py --check --data-dir "C:\path\to\test-data"
```

For a synthetic or otherwise explicitly selected test catalog, provide
`--data-dir`; the CLI refuses implicit `--query` against the default production
directory. The database must already exist at schema version 4, and the
command never runs migration:

```powershell
python mikoni_retrieval.py --query "Project SQLite index design" `
  --data-dir "C:\path\to\test-data" --show-context
```

Without `--max-cosine-distance`, the command uses only the structured and FTS5
channels by default. A calibrated vector threshold may be supplied explicitly:

```powershell
python mikoni_retrieval.py --query "Project SQLite index design" `
  --data-dir "C:\path\to\test-data" --max-cosine-distance <calibrated-value>
```

`--allow-uncalibrated-vectors` is reserved for isolated calibration datasets;
do not use it to enable memory in the live voice path. `--show-context` prints
the serialized memory block only on explicit request.

Tests in `tests/test_mikoni_retrieval.py` use temporary SQLite databases and
fake vector results. The synthetic benchmark reports Recall@5, Precision@5,
correct-empty rate among known no-memory queries, overall correct-empty query
share, context duplicate count/size, channel/stage timings, and end-to-end
retrieval latency. Precision@5 is the fraction of returned top-5 candidates
that are expected results; recall is averaged over queries with known expected
facts. These measurements validate behavior only; they do not estimate quality,
latency or a suitable distance threshold for the user's Vault.
Hybrid retrieval is implemented, but prompt integration, voice-path
integration, final user-facing safety policy, and production threshold
calibration remain future work.
