# Advanced RAG v2 — Stage 3.2 Retrieval Error Analysis

## Scope and reproducibility

This analysis uses the fixed v2 **development** split only. The fixed corpus
and judgment files passed `build_dataset.py --check`; their SHA-256 values are
recorded in the diagnostic JSON. The evaluator was run before analysis to a
new, exclusive result path. The analysis tool then rebuilt the same isolated
SQLite and ephemeral Chroma indexes and asserted exact equality with that
baseline's aggregate metrics and every ordered top-five ranking.

The analysis uses the baseline configuration, the pinned local embedding
snapshot, `RetrievalEngine.retrieve`, final candidate ranks, per-candidate
channel ranks and channel metrics, and the engine's stage diagnostics. It
stores no document text. SQLite is created under a temporary directory and
Chroma uses an ephemeral client. The fixed corpus, judgments, saved baseline,
and production databases were not modified. The full fixed judgment file is
parsed to validate its schema and split integrity; held-out queries are not
used for per-query error analysis.

Reproduction:

```powershell
.\.venv-stage3-verify\Scripts\python.exe -B benchmarks\advanced_rag_v2\analyze_errors.py
```

The script refuses to overwrite either an existing diagnostic output or a
pre-existing baseline result. The machine-readable output is
[`development_retrieval_errors_stage3_2.json`](../benchmarks/advanced_rag_v2/diagnostics/development_retrieval_errors_stage3_2.json).

## Baseline results

| Measure | Development baseline |
|---|---:|
| Queries / answerable / unanswerable | 24 / 21 / 3 |
| Relevant pairs | 49 |
| Precision@5 | 0.308333 |
| Recall@5 (macro over answerable queries) | 0.753968 |
| MRR@5 (answerable queries) | 0.904762 |
| Relevant documents retrieved in top five | 37 / 49 |
| Precision@5 theoretical ceiling | 0.408333 |

The ranking and metric checks reproduced the saved baseline exactly. This is
an engineering reproducibility check on a small synthetic dataset, not an
estimate of performance on production queries.

## Error counts and query groups

For answerable queries, **complete** means every judged relevant document is
in the final top five; **partial** means at least one but not all is present;
**failed** means none is present.

| Outcome | Development queries |
|---|---:|
| Complete | 13 / 21 |
| Partial | 6 / 21 |
| Failed | 2 / 21 |
| Unanswerable | 3 / 24 |

At the relevant-document level, 37 documents were retrieved in the top five,
11 were present in the final candidate list but ranked below five, and one was
absent from the final list. Thus the dominant observed error is ordering or
top-five displacement, not failure to retrieve a candidate at all.

| Category | P@5 | R@5 | MRR@5 | Relevance hits / pairs |
|---|---:|---:|---:|---:|
| Ambiguous | 0.133333 | 0.333333 | 0.333333 | 2 / 6 |
| Exact match | 0.400000 | 0.833333 | 1.000000 | 6 / 7 |
| Multi-document | 0.466667 | 0.777778 | 1.000000 | 7 / 9 |
| Paraphrase | 0.400000 | 1.000000 | 1.000000 | 6 / 6 |
| Semantic match | 0.200000 | 0.444444 | 1.000000 | 3 / 7 |
| Specific detail | 0.400000 | 0.888889 | 1.000000 | 6 / 7 |
| Technical terminology | 0.466667 | 1.000000 | 1.000000 | 7 / 7 |
| Unanswerable | 0.000000 | n/a | n/a | 0 / 0 |

Both complete failures are in `ambiguous`. `semantic_match` has the lowest
category recall after it, and its missed relevant documents are mostly
vector-only candidates at ranks below five. The `multi_document` group is
complete for two of three queries; one query retrieved one of its three
relevant documents in the top five. The exact per-query lists and ranks are in
the JSON artifact.

The 12 missed relevant documents had 16 channel-provenance entries: six had
FTS5 provenance and ten had vector provenance, with some documents present in
both channels. Eleven were already in the final ranked candidates at ranks 6
through 23; the remaining document was not returned by either channel. These
counts identify where candidates came from, but do not establish that a
particular channel or component caused an error.

For the three unanswerable queries, all returned non-empty top-five lists and
none returned a document explicitly labeled as that query's hard negative.
That is candidate-presence evidence only. The benchmark has no abstention
decision rule, and unjudged candidate presence cannot be called a false
positive rate or an answerability error.

## Latency and context evidence

The saved development baseline reports per-query elapsed retrieval time. Its
observed median is approximately 122 ms and its nearest-rank 95th percentile
is approximately 151 ms. This is one synthetic run on one local environment;
it does not separate warm-up effects or model/index startup, and it is not a
production latency SLO. The evaluator does not persist actual context-token
counts, so token efficiency cannot be calculated from this baseline.

## Stage 4 experiment proposals (not run)

These proposals are not benchmark results and were not executed in Stage 3.2.

1. Reproduce the baseline first and freeze its ranking and aggregate metrics
   as the control.
2. On development only, compare one retrieval-stage change at a time against
   the diagnosed misses. Prioritize rank movement for already-present
   candidates, then investigate the single missing candidate. Record
   candidate recall by channel, final rank changes, and per-query outcomes.
3. Evaluate any opt-in reranking, candidate-depth, or lexical/semantic fusion
   change as an isolated ablation. Do not combine settings until their
   individual effects are understood. Keep the current defaults unchanged.
4. Before treating unanswerable-query behavior as a metric, define a
   retrieval abstention or answerability threshold and label its outcomes.
5. Approve a primary acceptance metric and guardrails before tuning. Freeze
   the selected development configuration before one final held-out run.

No Stage 4 run, parameter search, held-out per-query inspection, or production
change was performed.
