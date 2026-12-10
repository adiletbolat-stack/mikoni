# ChromaDB Test Report

## Environment

- OS: Windows
- Python: 3.12
- Virtual environment: repository `.venv`
- ChromaDB: 1.3.7
- pytest: 8.3.5
- Sentence Transformers: 6.3.0
- PyYAML: 6.0.4
- NumPy: 2.5.5

ChromaDB 1.3.7 was selected after checking its Python 3.12 wheel availability and compatibility with the existing `EphemeralClient`, `PersistentClient`, collection, upsert, query, metadata, and reset APIs. It does not require the older `chroma-hnswlib` source build used by ChromaDB 0.5.23.

## Dependency changes

Direct dependencies in `requirements.txt` are pinned for a reproducible test environment:

- `chromadb==1.3.7`
- `pytest==8.3.5`
- `sentence-transformers==6.3.0`
- `PyYAML==6.0.4`
- `numpy==2.5.5`

The `.venv` is separate from the global and Python 3.11 environments. No system Python or global package was changed.

## Test isolation

Vector tests use:

- `TemporaryDirectory` SQLite and vector locations,
- `chromadb.EphemeralClient` for in-memory collection tests,
- temporary `PersistentClient` directories for persistence tests,
- mock/deterministic embeddings,
- isolated repository roots,
- no production `.chroma_db`,
- no user collections,
- no production embedding cache access.

The persistence subprocess writes only beneath its temporary test data directory and is deleted by test cleanup.

## Covered scenarios

The suite covers:

- FTS and vector collection setup,
- missing collection behavior,
- collection metadata validation,
- model mismatch rejection,
- document upsert and stable IDs,
- update and delete operations,
- idempotent reindexing,
- stale vector removal,
- semantic search,
- document metadata,
- distance reporting,
- empty queries,
- empty collections,
- inconsistent embedding dimensions,
- worker retry/error handling,
- persistent reopen behavior,
- reconciliation without modification,
- SQLite/vector rebuild consistency.

## Results

In `.venv` Python 3.12:

- `pytest`: 157 passed, 1 skipped.
- `unittest`: 158 tests run, 0 failures, 1 skipped.
- vector and persistence tests passed with ChromaDB 1.3.7.
- the only skip is an existing test-environment skip.

No external LLM or paid embedding API was required for these tests. Mock embeddings exercise project interfaces deterministically.

## Remaining limitations

- Real sentence-transformer model downloads and model-quality behavior were not tested against production embeddings.
- No production Chroma collection was opened or modified.
- Windows UI, microphone, and Groq integration were not started.
