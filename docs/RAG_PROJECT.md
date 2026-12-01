# Mikoni Knowledge Assistant — Local Hybrid RAG

## Project idea

The project adds a text-first knowledge assistant to Mikoni. A user asks a question about cybersecurity or networking, Mikoni searches a local curated Markdown collection, then sends the retrieved context to the existing Groq provider for a grounded answer with citations.

## Problem statement and objectives

General-purpose language models can produce unsupported answers and do not automatically know which local course notes a student has. This project demonstrates how retrieval can provide a bounded, inspectable evidence set before generation.

Objectives:

- Ingest a small, structured Markdown dataset with source metadata and logical sections.
- Reuse Mikoni's existing local SQLite/FTS5 catalog, chunking, embedding provider, Chroma collection, and hybrid retrieval implementation.
- Keep the demo database and vector collection separate from voice memory and production data.
- Pass the actual retrieved context to Groq, require source identifiers in answers, and show citations and excerpts in the UI.
- Evaluate retrieval against a labeled query set and document limitations.

## RAG concept and retrieval pipeline

Retrieval-Augmented Generation (RAG) first finds relevant passages, then gives those passages to a language model as context. The answer can therefore be reviewed against local sources. RAG reduces unsupported responses but does not guarantee correctness: retrieval can miss relevant notes, and a model may still misread evidence.

Pipeline:

1. A Markdown note is parsed, frontmatter is retained as metadata, and headings define logical sections.
2. Mikoni chunks each note and stores document/chunk records and full-text terms in a local SQLite database.
3. The existing Sentence Transformers provider embeds chunks; Chroma stores vectors and supports similarity search.
4. At question time the engine searches lexical and vector channels, applies calibrated cosine-distance filtering, merges/ranks candidates, and builds a token-bounded context.
5. The RAG service includes only candidates that made it into the constructed context, labels them `[S1]`, `[S2]`, and sends both context and source list to Groq.
6. The UI renders the response, source path, section, excerpts, channel evidence, and cosine distance. An empty context short-circuits generation.

## Architecture and technical stack

- Application/UI: existing Python and CustomTkinter window with an added text-question Toplevel.
- Document processing: existing Obsidian Markdown parser, frontmatter extraction, and heading-aware chunking.
- Local catalog and lexical search: SQLite with FTS5 using the existing repository and schema migration system.
- Embeddings/vector search: existing Sentence Transformers embedding provider and Chroma vector store.
- Ranking: existing hybrid retrieval engine and reciprocal-rank fusion, with an explicit demo threshold calibrated from labeled query/document pairs.
- Generation: Groq Python client and the model configured by Mikoni.
- Evaluation: labeled queries with Recall@K, Precision@K, and MRR@K metrics.

## Dataset concept

The dataset contains 30 concise, original Markdown teaching notes across networking, monitoring, cybersecurity, and cryptography. Every note has YAML frontmatter (`id`, title, category, tags, references, review date), three explanatory sections, and an explicit source note. References point to standards or authoritative material for further reading; the note prose is an educational summary, not a quotation. The collection is built reproducibly by `tools/build_rag_demo_dataset.ps1` under `data/rag_demo/vault`.

## Requirements and use

Use the project's Python dependencies, a writable local data directory, and internet access only for Groq generation or initial model acquisition. Set `GROQ_API_KEY` in the process environment. Build and index the corpus with the commands in the README. Indexing and retrieval themselves run locally after dependencies and the embedding model are available.

## Limitations

- The corpus is small, hand-authored, English-language, and intentionally scoped to a teaching demonstration.
- The evaluation set is synthetic and has one expected document per query. Its scores measure this corpus and these queries, not general quality.
- A threshold optimized on the same labeled pairs may overfit. A larger, independently labeled validation set is needed for meaningful deployment thresholds.
- Embedding model quality, chunk boundaries, query classification, and retrieval filters affect results. A missing result does not prove the corpus lacks a fact.
- Groq generation depends on network service availability, key validity, model availability, and provider policies. Retrieved context is sent to the provider; do not use this demo with confidential documents without reviewing data handling requirements.
- Citations identify passages supplied to the model; they are not independent verification of the generated prose.

## Expected result

The user can inspect the local corpus and index, ask a question through Mikoni's existing GUI, receive a context-grounded answer with source identifiers, and inspect the actual retrieved excerpts used for generation. Evaluation output makes retrieval quality measurable and repeatable for the current demo set.
