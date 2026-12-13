# Advanced RAG Baseline Kickoff

## Objective and scope

Establish a reproducible, isolated baseline for Mikoni's existing knowledge
retrieval implementation before considering retrieval changes. This stage
describes the code that exists today and measures it on a fixed benchmark. It
does not integrate knowledge retrieval into the voice loop, migrate legacy
memory, or modify any production memory store.

## Current architecture

Mikoni has two separate memory paths:

- **Active voice memory:** [`mikoni.py`](../mikoni.py) asks
  [`MemoryStore`](../mikoni_memory.py) for prompt context. That store uses
  short-term process memory and the legacy Chroma collection
  `mikoni_long_term_memory` in `.chroma_db`.
- **Knowledge retrieval:** [`mikoni_sqlite.py`](../mikoni_sqlite.py) holds
  schema-v4 documents, chunks, facts, entities, links, and indexing jobs.
  SQLite FTS5 indexes chunk text, section, and title. The optional knowledge
  vector index in [`mikoni_vector_index.py`](../mikoni_vector_index.py) uses
  collection `mikoni_knowledge_chunks_v1` and the
  `paraphrase-multilingual-MiniLM-L12-v2` embedding model.
  [`mikoni_retrieval.py`](../mikoni_retrieval.py) independently classifies
  queries, searches the structured, FTS5, and vector channels, combines
  candidates with weighted reciprocal-rank fusion, deduplicates, applies
  deterministic reranking and filters, then builds bounded context.
- [`mikoni_obsidian.py`](../mikoni_obsidian.py) parses and indexes configured
  Markdown vaults through explicit tooling.
  [`mikoni_memory_writer.py`](../mikoni_memory_writer.py) supports explicit
  prepared writes and optional Markdown synchronization.

The knowledge pipeline is **not called by the active voice request path**.
Obsidian scanning and memory writing are not automatic in the voice loop.
Legacy Chroma and knowledge Chroma/SQLite are separate stores.

## Current limitations relevant to this baseline

- The existing repository had no reusable Advanced RAG corpus or relevance
  judgments. A small five-case synthetic quality fixture in
  `tests/test_mikoni_retrieval.py` is not a persisted benchmark.
- Knowledge-vector retrieval is disabled by default unless a cosine-distance
  threshold is configured or uncalibrated vectors are explicitly allowed.
- The structured channel searches SQLite facts; this benchmark contains
  documents/chunks, not user facts.
- FTS5 uses quote-safe lexical terms and is less suited to synonyms and
  paraphrases than semantic retrieval.
- No retrieval improvements or ranking changes are included in this stage.

## Evaluation methodology

The benchmark evaluates the unchanged `RetrievalEngine` over a temporary
schema-v4 SQLite database and an in-memory Chroma client. Every document and
query is loaded from the fixed files under
[`benchmarks/advanced_rag_baseline/`](../benchmarks/advanced_rag_baseline/).
The embedding model is loaded in Hugging Face offline mode from the local
cache at pinned revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. No production database,
persistent Chroma collection, Obsidian vault, or voice-loop code is opened or
changed.

To exercise all implemented retrieval channels, this isolated run explicitly
sets `allow_uncalibrated_vectors=True`; it does not set a distance threshold.
This changes no ranking code or ranker weights. It is an evaluation-only
choice, not a production recommendation, and results do not describe the
default vector-disabled configuration or establish a safe production
threshold.

### Dataset and query set

- `corpus.json`: 33 original synthetic reference documents spanning
  cryptography, networking, security, monitoring, and operations.
- `queries.json`: 22 fixed queries with explicit document-ID judgments:
  8 exact-match, 8 semantic/paraphrase, 4 multi-document, and 2 intentionally
  unanswerable queries.
- Every judgment ID is validated against the corpus before evaluation.
- The corpus is synthetic and isolated; it does not contain production or
  personal data. It is a controlled benchmark, not a sample of real-world
  user queries.

### Metrics

The cutoff is `k=5`.

- **Recall@5:** for each answerable query, relevant documents retrieved in
  the top five divided by the number of judged relevant documents; averaged
  across answerable queries only.
- **Precision@5:** relevant documents retrieved in the top five divided by
  five; averaged across all queries. Unanswerable queries remain in this
  denominator and have zero relevant hits.
- **MRR@5:** reciprocal rank of the first relevant result; averaged across
  answerable queries, with a miss contributing zero.
- For unanswerable queries, per-query Recall@5 and MRR@5 are `null` because
  their denominators are undefined. Their Precision@5 is zero.

## Baseline results

Measured on the synthetic corpus with the configuration and metric definitions
above:

| Metric | Baseline |
|---|---:|
| Recall@5 | 0.925 |
| Precision@5 | 0.200 |
| MRR@5 | 0.829 |

Two independent runs produced identical metrics and identical per-query
rankings. These figures are only a reproducibility baseline for this synthetic
dataset; they are not claims about production or real-world performance.
Per-query values and full ranked IDs are in
[`baseline_results.json`](../benchmarks/advanced_rag_baseline/baseline_results.json).

## Known limitations and threats to validity

- The corpus is small, synthetic, English-only, and limited to selected
  technical topics. Its relevance labels are authored for this dataset.
- Queries contain a `Project` prefix so the existing deterministic intent
  classifier enters its knowledge-search path. This is a harness condition,
  not representative of the full voice workload.
- The benchmark explicitly enables uncalibrated vector candidates to exercise
  all channels; no cosine threshold is measured or endorsed.
- The model snapshot and dependency versions are recorded in the
  machine-readable report. The pinned snapshot must already be cached for the
  offline run.
- Precision@5 includes two unanswerable cases; recall and MRR exclude them as
  undefined. Alternative conventions would change aggregate values.
- This stage does not measure latency, answer generation, end-to-end voice
  behavior, or quality on user data.

## Safety boundary

The evaluator creates all SQLite and Chroma state in temporary/ephemeral
locations. It only writes the generated result JSON inside the benchmark
directory. It does not initialize or mutate the production SQLite database,
production Chroma collections, an Obsidian vault, or the voice loop.

## Next stage

First agree that this fixed corpus and metric convention are suitable for
follow-up experiments. Then evaluate candidate retrieval changes against the
same query set and judgments, preserving the baseline result. Do not select
optimizations based on these synthetic numbers alone; validate any promising
change on a separately approved, privacy-safe representative dataset.
