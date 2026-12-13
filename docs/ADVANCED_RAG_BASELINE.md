# Advanced RAG Baseline Results

## Reproduction

From the repository root, with the project dependencies installed and the
embedding model already present in the local Hugging Face cache, run:

```powershell
.\.venv\Scripts\python.exe benchmarks\advanced_rag_baseline\evaluate.py --output benchmarks\advanced_rag_baseline\experiments\baseline_reproduction.json
```

The evaluator forces Hugging Face offline mode, uses the local model cache,
creates a temporary SQLite database and an ephemeral Chroma client, and
requires an explicit output file inside the experiments directory. The saved
[`baseline_results.json`](../benchmarks/advanced_rag_baseline/baseline_results.json)
is the immutable Stage 1 reference and cannot be selected as an output path.

The fixed inputs are:

- Corpus: [`benchmarks/advanced_rag_baseline/corpus.json`](../benchmarks/advanced_rag_baseline/corpus.json)
- Relevance judgments: [`benchmarks/advanced_rag_baseline/queries.json`](../benchmarks/advanced_rag_baseline/queries.json)

The judgments file is versioned independently from generated results; do not
change it between baseline and follow-up experiments without defining a new
benchmark version.

The evaluator pins model revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42` and fails rather than downloading
if that snapshot is not cached. To prepare a fresh machine, explicitly
pre-cache that revision while network access is allowed:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42')"
```

## Environment

| Component | Version / setting |
|---|---|
| OS | Windows 11, build 10.0.26300 |
| Python | 3.12.4 |
| SQLite schema | Mikoni knowledge schema v4 |
| SQLite runtime | 3.45.3 |
| ChromaDB | 1.3.7 |
| huggingface-hub | 2.6.0 |
| NumPy | 2.5.5 |
| sentence-transformers | 6.3.0 |
| PyTorch | 2.15.0 (CPU) |
| Transformers | 5.27.0 |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` |
| Model revision | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` |
| Model execution | CPU, local cache, Hugging Face offline mode |
| Vector index | Ephemeral Chroma, cosine space |
| Vector threshold | None; evaluation-only `allow_uncalibrated_vectors=True` |
| Ranking | Existing retrieval implementation and default ranker configuration |

Project dependency pins are recorded in [`requirements.txt`](../requirements.txt).
The evaluator records environment versions and configuration in the JSON
report as well.

## Dataset and methodology

The synthetic corpus has 33 documents and 22 fixed queries: 8 exact-match,
8 semantic/paraphrase, 4 multi-document, and 2 no-relevant-document cases.
Documents are inserted into a newly initialized temporary SQLite repository,
embedded with the configured model, and indexed in an in-memory Chroma
collection. The retriever runs unchanged; only the isolated benchmark opts in
to uncalibrated vectors so it can exercise the vector channel alongside FTS5.

No persistent production path is passed to the repository, vector config, or
Chroma client. The evaluator's temporary directory is removed at completion.
The model was loaded from the local cache; no live voice loop, production
SQLite database, production Chroma collection, or Obsidian vault was used.

Metric conventions:

- Precision@5 uses a fixed denominator of five and averages all 22 queries.
- Recall@5 is averaged over 20 answerable queries; multi-document queries use
  the full number of judged relevant documents as their denominator.
- MRR@5 is averaged over the same 20 answerable queries; a miss contributes
  zero.
- No-relevant queries have per-query Recall@5/MRR@5 set to JSON `null`;
  Precision@5 is zero and they remain included in aggregate Precision@5.

## Aggregate results

| Metric | Value |
|---|---:|
| Recall@5 | 0.925 |
| Precision@5 | 0.200 |
| MRR@5 | 0.8291666667 |
| Queries | 22 |
| Answerable queries | 20 |
| Queries with no judged relevant documents | 2 |

## Per-query results

“Relevant retrieved” lists only judged-relevant document IDs that appeared in
the first five. The JSON file also records the full ordered top-five result,
channel candidate counts, and per-query metrics.

| Query ID | Kind | Relevant retrieved (rank) | Recall@5 | Precision@5 | RR@5 |
|---|---|---|---:|---:|---:|
| `exact-tls-certificate` | exact | `doc-tls-certificate` (1) | 1.000 | 0.200 | 1.000 |
| `exact-dhcp-dora` | exact | `doc-dhcp` (1) | 1.000 | 0.200 | 1.000 |
| `exact-syslog-severity` | exact | `doc-syslog` (1) | 1.000 | 0.200 | 1.000 |
| `exact-cve-identifier` | exact | `doc-cve` (1) | 1.000 | 0.200 | 1.000 |
| `exact-arp` | exact | `doc-arp` (1) | 1.000 | 0.200 | 1.000 |
| `exact-cvss` | exact | `doc-cvss` (1) | 1.000 | 0.200 | 1.000 |
| `exact-ssh` | exact | `doc-ssh` (1) | 1.000 | 0.200 | 1.000 |
| `exact-routing` | exact | `doc-routing` (1) | 1.000 | 0.200 | 1.000 |
| `semantic-certificate-trust` | semantic | `doc-tls-certificate` (4) | 1.000 | 0.200 | 0.250 |
| `semantic-tcp-reliability` | semantic | `doc-tcp` (3) | 1.000 | 0.200 | 0.333 |
| `semantic-password-defense` | semantic | `doc-password-storage` (1) | 1.000 | 0.200 | 1.000 |
| `semantic-dns-expiry` | semantic | — | 0.000 | 0.000 | 0.000 |
| `semantic-wireless-password` | semantic | `doc-wpa3` (2) | 1.000 | 0.200 | 0.500 |
| `semantic-flow-telemetry` | semantic | `doc-netflow` (1) | 1.000 | 0.200 | 1.000 |
| `semantic-signature-purpose` | semantic | `doc-digital-signature` (1) | 1.000 | 0.200 | 1.000 |
| `semantic-incident-containment` | semantic | `doc-incident-response` (2) | 1.000 | 0.200 | 0.500 |
| `multi-tls-security` | multi-document | `doc-tls-certificate` (1), `doc-tls-handshake` (2) | 1.000 | 0.400 | 1.000 |
| `multi-auth-ssh` | multi-document | `doc-ssh` (1), `doc-mfa` (5) | 1.000 | 0.400 | 1.000 |
| `multi-vulnerability-priority` | multi-document | `doc-cvss` (1), `doc-cve` (2) | 1.000 | 0.400 | 1.000 |
| `multi-network-diagnostics` | multi-document | `doc-icmp` (1) | 0.500 | 0.200 | 1.000 |
| `unanswerable-astrology` | no relevant documents | — | n/a | 0.000 | n/a |
| `unanswerable-cooking` | no relevant documents | — | n/a | 0.000 | n/a |

## Test and reproducibility results

- Benchmark, retrieval, and vector regression tests:
  `pytest -q tests\test_advanced_rag_baseline.py tests\test_mikoni_retrieval.py tests\test_mikoni_search_indexes.py`
  — **66 passed**.
- Full repository test suite: `pytest -q` — **160 passed, 1 skipped**.
- The evaluator was run twice against the same corpus and judgments. Aggregate
  metrics and all 22 ordered top-five results were identical.
- `git diff --check` passed.

## Interpretation and limitations

These are synthetic benchmark measurements only, not real-world or production
performance claims. The run does not establish a safe vector threshold, test
the default vector-disabled configuration, or measure voice-loop integration.
The benchmark's English technical topics and authored judgments may favor
retrieval patterns represented in its small corpus. Keep its input files fixed
for comparable follow-up experiments and evaluate proposed changes separately.
