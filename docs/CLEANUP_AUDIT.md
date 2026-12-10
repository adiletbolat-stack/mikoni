# Cleanup Audit

## Executive summary

The repository was audited on branch `cleanup/rag-memory-audit`. The worktree was clean before cleanup. The demo knowledge-assistant surface is isolated from the voice workflow and is safe to remove. Obsidian, SQLite, hybrid retrieval, vector indexing, memory writing, and evaluation-related core code are reusable architecture components and must be preserved.

## Repository overview

- Main entry point: `mikoni.py`
- Voice workflow: `mikoni_audio.py`, `mikoni_services.py`, `mikoni_memory.py`, `mikoni_ui.py`
- Persistent memory: SQLite repository and Chroma vector index
- Document sources: `mikoni_obsidian.py` and `mikoni_memory_writer.py`
- Retrieval: `mikoni_retrieval.py` and `mikoni_vector_index.py`
- Demo-only knowledge UI: `mikoni_rag_demo.py`, `mikoni_rag_eval.py`, demo Vault, demo scripts, and demo documentation

## Current architecture

The voice assistant directly initializes memory, audio, Groq, speech, voice profiles, and CustomTkinter UI. Obsidian is not required by `mikoni.py`, but it supports separate CLI indexing and memory-to-Markdown synchronization. SQLite and Chroma are already the reusable storage/search foundation.

## Obsolete and duplicate components

| Component | Classification | Reason |
|---|---|---|
| Demo Vault and generator | Remove | 30-note educational corpus only; no production or voice-workflow dependency |
| RAG demo module/UI | Remove | Demo-specific service and main-window button; duplicates no reusable business behavior |
| RAG demo evaluator | Remove | Entire evaluator depends on the demo module and demo data; no generic evaluation entry point |
| RAG demo documentation | Remove | Describes the completed base-practice demo only |
| Obsidian indexer | Keep, but simplify later | Reusable Markdown/SQLite ingestion, wikilinks, frontmatter, and data safety logic |
| Memory writer Markdown sync | Keep, but simplify later | Uses Obsidian Vault as a configurable external editor/export target |
| SQLite/FTS5 repository | Keep | Production memory catalog and future architecture foundation |
| Hybrid retrieval | Keep | Reusable lexical/vector/context pipeline |
| Vector index | Keep | Reusable embedding and Chroma implementation |
| Legacy importer | Replace later | Migration/import utility, but still has explicit CLI and tests |

## Obsidian integration analysis

Obsidian is a data-sensitive source/editor integration, not a demo-only module:

- `mikoni_obsidian.py` parses Markdown, frontmatter, wikilinks, headings, and manages SQLite documents/chunks.
- `mikoni_memory_writer.py` writes managed fact Markdown under `Mikoni/Memory` in a configured Vault.
- Both modules have dedicated tests.
- No Obsidian controls are present in the main GUI.
- The integration has explicit file-system safety checks and must not be removed or used to scan a user Vault during cleanup.

Decision: keep. Future replacement should separate generic Markdown parsing/storage from Obsidian-specific Vault configuration and link handling.

## Demo-only components

Removed components:

- `data/rag_demo/vault`
- `tools/build_rag_demo_dataset.ps1`
- `mikoni_rag_demo.py`
- `mikoni_rag_eval.py`
- `tests/test_mikoni_rag_demo.py`
- Demo project, architecture, test-report, and video-script documentation
- Knowledge Assistant button and Toplevel window
- Dynamic RAG service methods and locks in `mikoni.py`

## UI cleanup analysis

The Knowledge Assistant window displayed raw excerpts, source metadata, and cosine distance. It was not used by the voice workflow and exposed demo/debug details in the normal control panel, so it was removed. The live log window and source/citation logic in future architecture may remain independent features, but no raw retrieval panel is now present in the main UI.

## Other potential targets

- Legacy JSON memory: no active `memory.json` loader was found.
- Duplicated LLM clients: Groq access is centralized in `mikoni_services.py`.
- Duplicated retrieval implementations: no confirmed second engine was found.
- Experimental vector collections: retained collection identifiers are documented and data-sensitive.
- Temporary logs/caches: bytecode caches generated during validation were cleaned.

## Proposed keep list

- Voice entry point and hotkey workflow
- Memory read/write and fact extraction
- SQLite schema, FTS5 catalog, migrations
- Obsidian Markdown parsing and CLI indexing
- Memory writer and managed Markdown synchronization
- Sentence Transformers and Chroma vector index
- Hybrid retrieval and context construction
- Retrieval tests

## Test plan

- Compile all retained entry-point and architecture modules.
- Run retrieval unit tests.
- Run the remaining unittest suites where dependencies are available.
- Run static reference checks for removed demo names.
- Do not run or modify a user Vault or production database.

## Unresolved questions

- `test_schema_v1_migrates_to_v3_without_losing_existing_data` has a baseline migration failure (`memory_write_ops already exists`) that is not caused by this cleanup.
- PyYAML, pytest, ChromaDB, and aiohttp were unavailable in the validation interpreter.
- There may be a correctly provisioned Python 3.12 environment not exposed through `py` or selected in the workspace shell.
