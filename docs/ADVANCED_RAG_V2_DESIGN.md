# Advanced RAG Benchmark v2 — Design and Baseline

**Stage:** 3 — benchmark design and validation  
**Evaluation date:** 2026-12-12  
**Status:** Fixed synthetic benchmark; baseline measured; no retrieval optimization performed.

## 1. Why v1 was insufficient

Benchmark v1 contains 33 documents, 22 queries, and 24 judged relevant
query/document pairs. The evaluator calculates per-query Precision@5 as
`relevant hits / 5` and averages it across **all** queries. The two
unanswerable queries remain in that denominator, so the fixed total is
`22 × 5 = 110` slots. Its theoretical maximum is therefore:

```text
24 / 110 = 0.2181818
```

The original target of 0.26 would require at least 29 relevant hits and was
mathematically impossible without changing v1's judgments or metric. This
count and denominator were independently recomputed from v1's JSON inputs and
`calculate_metrics()` implementation. V1 files remain unchanged.

## 2. v2 objectives and corpus

V2 establishes a separately versioned, reproducible baseline for future
same-split experiments. It is synthetic and locally authored; it contains no
user memory, production records, or externally sourced data.

The fictional Cedarline Transit Systems corpus covers two isolated projects:

- **Atlas / development:** 55 documents and 24 queries.
- **Meridian / held-out evaluation:** 57 documents and 24 queries.

The corpus has 112 documents total, including 100 evidence documents and 12
explicit hard negatives (six in each split). The queries use eight balanced
categories; each category has six queries total and three per split:

| Category | Total | Development | Held-out |
|---|---:|---:|---:|
| Exact match | 6 | 3 | 3 |
| Semantic match | 6 | 3 | 3 |
| Paraphrase | 6 | 3 | 3 |
| Technical terminology | 6 | 3 | 3 |
| Multi-document | 6 | 3 | 3 |
| Specific detail | 6 | 3 | 3 |
| Ambiguous | 6 | 3 | 3 |
| Unanswerable | 6 | 3 | 3 |
| **Total** | **48** | **24** | **24** |

The deterministic authoring source is
[`build_dataset.py`](../benchmarks/advanced_rag_v2/build_dataset.py).
The generated fixed inputs are
[`corpus.json`](../benchmarks/advanced_rag_v2/corpus.json) and
[`queries.json`](../benchmarks/advanced_rag_v2/queries.json). Running the
builder with `--check` verifies the checked-in JSON without changing it.

## 3. Relevance policy

Judgments are authored in the dataset source before retrieval. They are not
derived from the retriever or its rankings.

- A positive label must contain evidence that materially answers the query.
  Each query includes a written rationale, and its evidence document IDs are
  explicitly listed.
- Multi-document labels cover complementary evidence needed to answer the
  question; sharing a keyword alone is not sufficient.
- Each query also lists at least one plausible hard negative. Hard negatives
  share terminology or context but do not answer the query.
- Ambiguous queries deliberately omit a disambiguating subsystem. Documents
  supporting each plausible interpretation are labeled relevant, and the
  rationale records the ambiguity.
- Unanswerable queries ask for facts absent from the corpus. They have no
  relevant document IDs and name plausible negatives.
- All relevant documents for an answerable query belong to its topic and split.
  Every evidence document has a relevance label; all hard-negative references
  resolve to hard-negative documents.

There are 100 judged relevant pairs: 49 development and 51 held-out. No query
has more than three labels, so the fixed-denominator ceiling formula is exact.

## 4. Split and leakage controls

Splits were assigned in the authoring data before retrieval: Atlas topics are
development-only and Meridian topics are held-out-only. Query topic IDs are
unique, and no document topic crosses splits. Each evaluator run indexes only
documents belonging to the selected split; it does not place the other split's
documents in SQLite or Chroma for that run.

All queries carry a short `Project context:` routing marker because the
existing retrieval intent classifier otherwise routes some natural technical
questions to the general-answer path, which performs no knowledge retrieval.
The evaluator rejects any query that does not reach FTS5. The marker is a
harness condition, not a claim that the full voice workload has been
represented.

The split is not a sample of independent real organizations: both project
groups share the same fictional company and broad operational vocabulary.
Categories and query phrasing are balanced, while specific systems, topics,
documents, and judgments are split-exclusive. This reduces direct topic
leakage but does not prove generalization to real user traffic.

## 5. Metrics and theoretical ceilings

The cutoff remains `k=5`; metric definitions are identical for development
and held-out evaluation.

- **Precision@5 (primary):** relevant top-five hits divided by five, averaged
  over every scored query. Queries returning fewer than five candidates retain
  the fixed denominator of five.
- **Recall@5 (guardrail/coverage diagnostic):** relevant top-five hits divided
  by all judged relevant documents for each answerable query, averaged over
  answerable queries.
- **MRR@5 (ranking diagnostic):** reciprocal rank of the first relevant
  result, averaged over answerable queries. An answerable miss contributes
  zero.
- **Unanswerable queries:** included in Precision@5 with zero relevant hits;
  per-query Recall@5 and MRR@5 are `null`. They are excluded from aggregate
  Recall@5 and MRR@5 because those denominators are undefined.
- **Multi-document queries:** each labeled source contributes to Recall@5's
  denominator. Precision still has five slots, not a query-specific
  denominator.

| Scope | Relevant pairs | Scored queries × 5 | Precision@5 ceiling |
|---|---:|---:|---:|
| Full v2 set | 100 | 48 × 5 = 240 | **0.416667** |
| Development | 49 | 24 × 5 = 120 | **0.408333** |
| Held-out evaluation | 51 | 24 × 5 = 120 | **0.425000** |

Both split ceilings exceed 0.40. However, the held-out baseline is already
0.341667, so its ceiling permits at most a **24.39% relative** Precision@5
increase (`0.425 / 0.341667 - 1`). A 30% relative increase over this v2
held-out baseline would require 0.444167 and is still mathematically
unattainable on this fixed held-out set. This is disclosed rather than
addressed by changing labels after measurement. Before Stage 4, either define
a feasible acceptance target for v2 or preregister a separately versioned
evaluation set with more headroom.

## 6. Baseline configuration and environment

The baseline configuration is
[`configs/baseline.json`](../benchmarks/advanced_rag_v2/configs/baseline.json):

- Existing RRF weights: structured 1.5, FTS5 1.0, vector 0.8; RRF `k=60`.
- Existing reranking coverage weight: 0.02.
- No cosine distance threshold and no query expansion.
- `allow_uncalibrated_vectors=true` is set **only by this isolated evaluation**
  so the vector channel is measured. The production default remains vector
  retrieval disabled without a calibrated threshold or explicit opt-in.
- No ranking algorithm or production retrieval configuration was changed.

| Component | Baseline environment |
|---|---|
| OS | Windows 11, build 10.0.26300 |
| Python | 3.12.4 |
| SQLite | 3.45.3 |
| ChromaDB | 1.3.7, ephemeral client |
| sentence-transformers | 6.3.0 |
| PyTorch | 2.15.0, CPU execution |
| Transformers | 5.27.0 |
| huggingface-hub | 2.6.0 |
| NumPy | 2.5.5 |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` |
| Model revision | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` |

The model is loaded from the local cache with Hugging Face offline mode and
`local_files_only=True`. Missing cached model files cause an explicit failure;
the evaluator does not download them.

## 7. Baseline measurements

The final baseline uses the same fixed input hashes in all held-out runs:

- Corpus SHA-256: `b2da458343752ca423551bc18177c190c56eec77ce342ad099a54f2bf511518d`
- Judgments SHA-256: `025d7cc2c8d6b145ff9b3a9968f5ac4cc4d122a7c6f85ee829123170348a1371`

| Split | P@5 | R@5 | MRR@5 | Retrieved relevant pairs | Ceiling |
|---|---:|---:|---:|---:|---:|
| Development | **0.308333** | **0.753968** | **0.904762** | 37 / 49 | 0.408333 |
| Held-out evaluation | **0.341667** | **0.801587** | **0.904762** | 41 / 51 | 0.425000 |

The held-out run was executed three times. All three runs had identical metrics
and identical rankings for all 24 queries. Mean held-out wall time was about
36.8 seconds per process (range 35.3–38.5 seconds); mean retrieval time was
4.94 seconds total, or 206 ms per query. Runtime values vary by run and are
recorded in each result.

Category-level metrics are macro averages using the definitions above:

| Split | Category | P@5 | R@5 | MRR@5 |
|---|---|---:|---:|---:|
| Development | Ambiguous | 0.133333 | 0.333333 | 0.333333 |
| Development | Exact match | 0.400000 | 0.833333 | 1.000000 |
| Development | Multi-document | 0.466667 | 0.777778 | 1.000000 |
| Development | Paraphrase | 0.400000 | 1.000000 | 1.000000 |
| Development | Semantic match | 0.200000 | 0.444444 | 1.000000 |
| Development | Specific detail | 0.400000 | 0.888889 | 1.000000 |
| Development | Technical terminology | 0.466667 | 1.000000 | 1.000000 |
| Development | Unanswerable | 0.000000 | — | — |
| Held-out | Ambiguous | 0.200000 | 0.388889 | 0.500000 |
| Held-out | Exact match | 0.466667 | 1.000000 | 1.000000 |
| Held-out | Multi-document | 0.466667 | 0.777778 | 1.000000 |
| Held-out | Paraphrase | 0.400000 | 0.833333 | 1.000000 |
| Held-out | Semantic match | 0.333333 | 0.722222 | 1.000000 |
| Held-out | Specific detail | 0.466667 | 1.000000 | 1.000000 |
| Held-out | Technical terminology | 0.400000 | 0.888889 | 0.833333 |
| Held-out | Unanswerable | 0.000000 | — | — |

Full top-five rankings, per-query metrics, channel counts, and runtime are in
[`baseline_development.json`](../benchmarks/advanced_rag_v2/results/baseline_development.json)
and the three held-out reports:
[`run 1`](../benchmarks/advanced_rag_v2/results/baseline_heldout_run1.json),
[`run 2`](../benchmarks/advanced_rag_v2/results/baseline_heldout_run2.json),
and
[`run 3`](../benchmarks/advanced_rag_v2/results/baseline_heldout_run3.json).
The repeated-run check is automated by `verify_repeat_consistency()` and the
v2 benchmark tests.

## 8. Reproducibility and safe execution

From the repository root, validate that the fixed JSON matches its authoring
source:

```powershell
.\.venv\Scripts\python.exe benchmarks\advanced_rag_v2\build_dataset.py --check
```

Reproduce the held-out baseline to a new result path:

```powershell
.\.venv\Scripts\python.exe benchmarks\advanced_rag_v2\evaluate.py --split heldout_evaluation --config benchmarks\advanced_rag_v2\configs\baseline.json --output benchmarks\advanced_rag_v2\results\heldout_reproduction.json
```

The output path must be a new `.json` file inside
`benchmarks/advanced_rag_v2/`; the evaluator refuses to overwrite an existing
result. Select another unused filename for each repeated run. Development
evaluation is the same command with `--split development`.

Every run creates its SQLite database inside a `TemporaryDirectory` under the
system temporary directory and uses `chromadb.EphemeralClient`. The evaluator
rejects storage roots inside the repository. Temporary directories are
automatically removed. It does not initialize or open a production database,
use a persistent Chroma client/collection, access an Obsidian Vault, or invoke
the voice loop.

The v1 corpus, queries, baseline, evaluator, and experiment JSON files were
fingerprinted before work and remain unchanged; a regression test checks their
combined SHA-256 manifest. The test suite also checks production retrieval
defaults and the result-path guard.

## 9. Stage 2 candidate preparation (not an experiment)

The Stage 2 best-effort configuration is recorded in
[`configs/stage4_candidate.json`](../benchmarks/advanced_rag_v2/configs/stage4_candidate.json):
cosine distance threshold `0.60`, bounded deterministic query expansion
enabled, default RRF weights, and the default reranking weight. The existing
`RetrievalConfig` already supports both options; no shared retrieval source
change was needed. Unit tests confirm the configuration is accepted and the
Stage 2 phrase rules remain unchanged.

To avoid biasing v2 toward those exact Stage 2 phrase triggers, none of the
fixed v2 query texts invokes either expansion rule. The candidate configuration
was **not run** on development or held-out data in Stage 3. In Stage 4, tune
only on development, freeze the selected configuration, then evaluate once
against the same held-out queries and judgments.

## 10. Pilot runs and limitations

Two preliminary evaluator passes exposed a harness issue and a benchmark-design
bias before the final baseline was fixed:

- The first pilot lacked a project-routing marker, so some queries were
  classified as general questions and did not invoke knowledge retrieval.
  Those results are retained under
  [`results/preliminary_unscoped/`](../benchmarks/advanced_rag_v2/results/preliminary_unscoped/).
- A second pilot used two query phrasings matching the Stage 2 expansion rules.
  To keep the benchmark configuration-neutral, the final phrasings were
  rewritten without changing the split or relevance labels. Those results are
  retained under
  [`results/preliminary_expansion_overlap/`](../benchmarks/advanced_rag_v2/results/preliminary_expansion_overlap/).

Neither pilot is a baseline or an optimization result; both have distinct input
hashes and are excluded from the tables above. The final fixed dataset is the
one referenced by the hashes in Section 7. The held-out split was inspected
during harness validation, but no retrieval weights, thresholds, or expansion
settings were tuned against it. No Stage 4 candidate run was performed.

Other limitations: the data is synthetic, English-only, authored by one
process, and compact; relevance labels may not capture real analysts'
preferences. Precision includes three unanswerable queries per split, while
Recall/MRR do not. Retrieval metrics do not measure generated answer
correctness, latency under production load, voice behavior, or user
satisfaction. The current baseline shows substantial room to improve recall,
but the 30% relative Precision@5 target cannot be reached on the present
held-out ceiling; resolve that acceptance-target issue before Stage 4.

## 11. Stage 3 final audit

The repository was independently audited on 2026-12-13. A read-only JSON
inspection confirmed 112 unique document IDs, 48 unique query IDs, 55/57
documents and 24/24 queries in development/held-out, 49/51 relevance pairs,
and three unanswerable queries in each split. All judged document references
exist in the query's split, topic IDs do not cross splits, all eight categories
have three queries per split, answerable queries have relevance labels, and
unanswerable queries have none. Every query contains the explicit routing
prefix, and none matches either deterministic Stage 2 expansion rule.

The input hashes independently recomputed from the fixed files match the
hashes recorded above. The three saved held-out runs have identical metrics
and ordered rankings for all 24 queries. The v1 preservation regression
manifest was recomputed over its 20 source, baseline, and experiment files and
matched the recorded SHA-256 value
`e9d86d791f7d73265689c33e9027c1d0bffc083c50f09b324a3cc077e1def0fb`.
These benchmark files are untracked in the current Git checkout, so Git history
does not provide an independent pre-Stage-3 snapshot; the manifest is the
available preservation check.

The evaluator code was inspected for offline model loading, per-run temporary
SQLite storage outside the repository, ephemeral Chroma, and exclusive
creation of new result files. The Stage 4 candidate file was inspected but
not run. No production databases, persistent Chroma collections, Vault files,
or voice-loop paths were used by this audit.

**Initial execution limitation (superseded by Stage 3.1 below):** in the
restricted shell, the venv launchers reported that their configured Python
path was missing. Follow-up with the permitted user-profile execution context
showed that Python 3.12.4 was present and working; the restricted shell could
not access that installation. Executable checks were subsequently completed
in Stage 3.1.

## 12. Stage 3.1 environment recovery follow-up

The earlier failure was caused by the restricted shell not being able to see
the user's Python installation, not by an absent interpreter. In the approved
user-profile execution context, `C:\Users\Acer\AppData\Local\Programs\Python\Python312\python.exe`
reported Python 3.12.4 and both the original `.venv` launcher and a newly
created venv ran successfully. No Python installation was needed. `.venv-rag`
does still record its creation target under the old project path
`C:\Users\Acer\miloni\.venv-rag` and was not used.

The existing `.venv\Lib\site-packages` contains the pinned benchmark stack
(including ChromaDB 1.3.7, sentence-transformers 6.3.0, PyTorch 2.15.0,
Transformers 5.27.0, huggingface-hub 2.6.0, NumPy 2.5.5, and pytest 8.3.5),
and the exact embedding snapshot revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42` is present in the local Hugging Face
cache. Its `pip check` reports no broken requirements. A fresh full dependency
installation in a second environment ran out of disk space (`Errno 28`; less
than 350 MB remained). The incomplete venv and the downloaded installer were
removed after inspection. `.venv-stage3-verify` was then created on Python
3.12.4 and configured to reuse the already installed, exact dependency stack
through a local `.pth` file. Its imports and `pip check` pass. This avoids
duplicating the approximately 1.6 GB existing environment; the verification
environment is therefore a separate interpreter but shares package files with
`.venv`.

Saved baseline measurements were independently rechecked from the authoritative
JSON files:

| Split | Precision@5 | Recall@5 | MRR@5 | Queries | Ceiling |
|---|---:|---:|---:|---:|---:|
| Development | 0.308333 | 0.753968 | 0.904762 | 24 | 0.408333 |
| Held-out evaluation | 0.341667 | 0.801587 | 0.904762 | 24 | 0.425000 |

The fixed-denominator ceiling is `sum(min(5, relevant labels per query)) /
(5 * query count)`; every query has at most five relevance labels, so the
split numerators are 49 and 51. A 30% relative gain over held-out Precision@5
requires `0.341667 * 1.30 = 0.444167`. The maximum possible gain is
`0.425 / 0.341667 - 1 = 24.3902%`. The assignment target is mathematically
unattainable on this held-out set without changing the benchmark or metric.

Stage 3.1 executable verification completed with the space-constrained package
reuse described above. The exact test and baseline verification results are
recorded in the Stage 3.1 section of `ADVANCED_RAG_REPORT.md`.
