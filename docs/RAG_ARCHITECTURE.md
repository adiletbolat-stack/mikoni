# RAG Architecture and Operations

## Isolation boundary

The demonstration Vault is `data/rag_demo/vault` by default. Its database and Chroma vector directory live under a separate demo data directory (`<configured-data-parent>/rag_demo` by default). `MIKONI_RAG_DEMO_VAULT` and `MIKONI_RAG_DEMO_DATA` can override these with absolute paths. Indexing explicitly initializes only the demo repository. It does not initialize, migrate, erase, or rebuild the voice-memory database or its collection.

## Data and query flow

```text
30 Markdown notes
  -> existing Obsidian parser and metadata extraction
  -> logical chunks and SQLite/FTS5 catalog
  -> existing CPU embedding provider
  -> dedicated Chroma collection
  -> lexical + vector hybrid retrieval and rank fusion
  -> threshold filtering and bounded context
  -> Groq generation with source labels
  -> CustomTkinter answer and source excerpts
```

The demo opts into knowledge search for every user question while preserving the existing default intent behavior for voice memory. Vector distance uses the existing cosine-distance semantics: smaller is closer. `--calibrate` evaluates labeled positive/negative query-document pairs, stores the selected threshold beside the demo database, and records precision/recall/F1 plus model/schema metadata. Retrieval refuses to run without a compatible calibration artifact.

## Commands

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_rag_demo_dataset.ps1
python .\mikoni_rag_demo.py --check
python .\mikoni_rag_demo.py --index
python .\mikoni_rag_demo.py --calibrate
python .\mikoni_rag_demo.py --retrieve "How does SSH protect a remote session?"
python .\mikoni_rag_eval.py --k 5
python -m pytest -q
```

`--index` is repeatable: it scans the Vault and processes the existing change queue; unchanged notes do not need re-embedding. For a full clean rebuild, use a new demo data path. Do not point the demo path at the production data directory.

## Evaluation

`mikoni_rag_eval.py` reports Recall@K, Precision@K, and MRR@K for 18 labeled queries. Each example records its expected relative path and a representative target fact. The current report is a small regression check, not a statistically representative benchmark. Threshold calibration and evaluation use the same synthetic labeled set and therefore are not independent; report that limitation with any scores.

## Security and privacy

- Store `GROQ_API_KEY` in the environment, not in source code.
- The question and retrieved excerpts are sent to Groq when generation is requested.
- The system prompt treats retrieved text as untrusted data. This is a mitigation for prompt injection, not a security boundary.
- The UI runs retrieval and generation in a background thread and reports errors without blocking the voice UI.
- No LLM request is made when retrieval returns no usable context.
