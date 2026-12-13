# Mikoni Advanced RAG Optimization Report

**Stage:** 2 — retrieval optimization
**Evaluation date:** 2026-12-12
**Decision:** Best-effort improvement measured; the stated Precision@5 acceptance
target is mathematically unattainable on the immutable v1 benchmark.

This report supplements, rather than replaces, the original
[kickoff report](ADVANCED_RAG_KICKOFF.md) and
[baseline report](ADVANCED_RAG_BASELINE.md).

## A. Project and assignment context

The objective was to improve retrieval quality on the established 33-document,
22-query benchmark, using the same relevance judgments and metric definitions.
The requested primary metric was Precision@5, with a 30% relative improvement
from 0.20 to at least 0.26; Recall@5 had a non-inferiority guardrail of 0.90,
and MRR@5 was a diagnostic.

The original corpus, judgments, and baseline-results file were treated as
immutable. The evaluator writes each reproduction or experiment to a separate
JSON file in `benchmarks/advanced_rag_baseline/experiments/`.

## B. System architecture

The inspected retrieval path is:

```text
query
  -> deterministic intent classification and optional history/entity enrichment
  -> structured SQLite facts
  -> FTS5 chunk search
  -> Chroma vector search (when a threshold is set or explicitly uncalibrated)
  -> weighted RRF (k=60)
  -> identity/text/fact deduplication
  -> deterministic lexical/metadata reranking
  -> conflict/source filters
  -> token-bounded context
```

In the measured corpus, the structured channel had no facts to return; the
effective channels were FTS5 and vector search. FTS5 searches quote-safe terms
from chunk text, section, and title. Chroma uses cosine distance and the pinned
`paraphrase-multilingual-MiniLM-L12-v2` snapshot. The default RRF weights are
structured 1.5, FTS5 1.0, vector 0.8; the default reranking literal-overlap
bonus is 0.02.

This knowledge pipeline remains separate from the active voice path. The voice
assistant continues to use its legacy `MemoryStore`/Chroma path; no voice-loop
integration or production memory migration was performed.

## C. Metric selection

- **Precision@5 (primary):** relevant retrieved documents per five slots,
  averaged over all 22 queries. It estimates how much irrelevant material can
  enter retrieved context.
- **Recall@5 (guardrail):** fraction of judged-relevant documents found for
  each answerable query, averaged over 20 answerable queries. It prevents
  improving precision by suppressing useful coverage.
- **MRR@5 (diagnostic):** reciprocal rank of the first relevant result,
  averaged over answerable queries. It detects relevant results moving closer
  to the top even when the number of hits stays fixed.

These are retrieval metrics only. They do not measure generated answer
correctness, voice-loop utility, latency, or real user satisfaction. The
0.90 Recall@5 guardrail is specific to this experiment, not a universal RAG
quality standard.

## D. Baseline configuration

- Dataset: `corpus.json` (33 synthetic documents), `queries.json` (22 fixed
  queries: 8 exact, 8 semantic, 4 multi-document, 2 unanswerable).
- Model: `paraphrase-multilingual-MiniLM-L12-v2`, revision
  `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`.
- Environment: Python 3.12.4, Windows 11 build 10.0.26300, ChromaDB 1.3.7,
  sentence-transformers 6.3.0, NumPy 2.5.5, PyTorch 2.15.0+cpu,
  Transformers 5.27.0, huggingface-hub 2.6.0, SQLite 3.45.3.
- Indexing/retrieval state: temporary schema-v4 SQLite and ephemeral Chroma;
  no production path is opened.
- Configuration: default RRF weights and reranking coverage weight; no
  distance threshold; evaluator explicitly permits uncalibrated vector
  candidates; query expansion disabled.
- Query intent: benchmark queries carry a `Project` prefix to exercise the
  existing knowledge-search path.
- Metrics: unchanged from Stage 1. Precision@5 uses denominator five on all
  queries; Recall@5 and MRR@5 average answerable queries only; misses count as
  zero; unanswerable Recall@5/MRR@5 are `null`.

Reproducing the baseline to a separate result file yielded the same aggregate
metrics and all 22 ordered top-five rankings as the saved baseline:

| Metric | Baseline |
|---|---:|
| Precision@5 | 0.200000 |
| Recall@5 | 0.925000 |
| MRR@5 | 0.829167 |

Baseline reproduction:
[`experiment_00_baseline_reproduction.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_00_baseline_reproduction.json).

## E. Optimization objective and feasibility

The requested target was:

- Baseline Precision@5: **0.20**
- Target Precision@5: **at least 0.26**
- Required relative improvement: **30%**
- Recall@5 guardrail: **at least 0.90**

Before optimization, the fixed relevance judgments were counted. They contain
24 relevant query/document pairs total. Under the unchanged metric, the
denominator is `22 queries × 5 = 110` slots, so even perfect retrieval has a
maximum Precision@5 of:

```text
24 / 110 = 0.2181818
```

Reaching 0.26 requires at least 29 relevant hits. The corpus contains only 24
judged-relevant pairs. Therefore **the primary acceptance target cannot be
achieved on v1 by any ranking or filtering configuration** while preserving
the benchmark and metric definitions. The evaluator was verified to compute
the existing definitions correctly; no evaluator or metric correction was
made.

The v1 experiment proceeds as a best-effort quality investigation. It does not
claim or imply that the 30% criterion passed.

## F. Experiment log

All experiments were run on 2026-12-12 with the same corpus, judgments,
embedding snapshot, and metric code. Unless noted, weights were the defaults,
distance threshold was absent, reranking weight was 0.02, and query expansion
was disabled.

Each experiment JSON records its complete retrieval configuration. Reproduce a
run by passing its non-default values through the corresponding evaluator
flags (`--rrf-weight-*`, `--max-cosine-distance`,
`--rerank-coverage-weight`, and `--enable-query-expansion`) and choosing a new
output path under `benchmarks/advanced_rag_baseline/experiments/`.

**Artifact-safety finding:** the inherited evaluator defaulted to writing
`baseline_results.json`, which risks replacing the immutable Stage 1 result
when run without an explicit output path. Every run in this report supplied a
separate `--output`; the saved baseline was not overwritten. This risk is
documented before changing the CLI to require `--output` under the experiments
directory. The path guard rejects the baseline result file, and the baseline
reproduction command in the baseline report now uses a separate output file.

### Experiment 0 — baseline reproduction

- **Problem:** confirm the persisted Stage 1 numbers and rankings before tuning.
- **Technique/configuration:** unmodified baseline settings.
- **Result:** P@5 0.200000, R@5 0.925000, MRR@5 0.829167; all 22 rankings and
  aggregate metrics matched the saved baseline.
- **Decision:** valid control; proceed.
- **Artifact:** `experiment_00_baseline_reproduction.json`.

### Experiment 1 — weighted RRF

**Hypothesis:** changing lexical/vector contribution may improve exact or
semantic query ordering. Structured weight remained 1.5 because the benchmark
has no structured facts.

| Variant | FTS5 weight | Vector weight | P@5 | R@5 | MRR@5 | Query-level observation | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| Baseline | 1.0 | 0.8 | 0.200000 | 0.925000 | 0.829167 | — | Control |
| Lexical-heavy | 1.5 | 0.8 | 0.200000 | 0.925000 | 0.829167 | Five top-five lists changed; relevant ranks and hits did not | Reject |
| Vector-heavy | 0.8 | 1.2 | 0.200000 | 0.925000 | 0.829167 | Six lists changed; relevant ranks and hits did not | Reject |

Artifacts: [`experiment_01_rrf_lexical.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_01_rrf_lexical.json)
and [`experiment_01_rrf_semantic.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_01_rrf_semantic.json).

**Conclusion:** neither weight balance changed any metric or relevant result
position. No RRF default was changed.

### Experiment 2 — candidate filtering by cosine distance

**Hypothesis:** a distance cutoff may remove weak vector-only distractors and
allow a complementary FTS/vector candidate to enter the top five. Baseline
diagnostics showed relevant distances from 0.1684 to 0.6427 and
query-nonrelevant distances from 0.3147 to 1.0683, with substantial overlap.
The diagnostic sample is in
[`experiment_00_diagnostics.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_00_diagnostics.json).

The .65 cutoff was chosen to include all relevant distances observed in that
sample. It changed rankings but no metric. A .60 cutoff was then evaluated;
it traded some vector candidates for fewer distractors and recovered the
NetFlow document for `multi-network-diagnostics`.

| Variant | Distance cutoff | P@5 | R@5 | MRR@5 | Query-level observation | Decision |
|---|---:|---:|---:|---:|---|---|
| Baseline | none | 0.200000 | 0.925000 | 0.829167 | — | Control |
| Cutoff | 0.65 | 0.200000 | 0.925000 | 0.829167 | No relevant-hit change | Reject |
| Cutoff | 0.60 | 0.209091 | 0.950000 | 0.826667 | One query improved relevant-hit count; none deteriorated; 21 unchanged; 16 top-five lists changed | Keep only as experiment input |

The .60 result is an absolute P@5 change of +0.009091, or +4.55% relative.
It meets the recall guardrail but slightly lowers MRR because the
`semantic-certificate-trust` result moves from rank 4 to rank 5. The cutoff is
in-sample and is not recommended as a production threshold.

Candidate-distance distributions were also used for a small offline screening
replay before the two full evaluator runs. Those replay projections are not
counted as measured results; only the full .65 and .60 evaluator runs below
are used in the comparison table.

Artifacts: [`experiment_02_distance_filter.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_02_distance_filter.json),
[`experiment_02_distance_filter_060.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_02_distance_filter_060.json),
[`experiment_02_distance_filter_repeat_1.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_02_distance_filter_repeat_1.json),
and [`experiment_02_distance_filter_repeat_2.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_02_distance_filter_repeat_2.json).

### Experiment 3 — reranking coverage weight

- **Problem:** relevant semantic candidates sometimes ranked below unrelated
  candidates despite lexical overlap.
- **Hypothesis:** increasing the existing deterministic literal-overlap bonus
  from 0.02 to 0.04 could improve their order.
- **Configuration:** RRF defaults, no distance cutoff, expansion disabled;
  rerank coverage weight 0.04.
- **Result:** P@5 0.200000, R@5 0.925000, MRR@5 0.820833. Five top-five lists
  changed; no relevant-hit count improved, and one answerable query's
  reciprocal rank deteriorated.
- **Decision:** reject. The configured default remains 0.02.
- **Artifact:** [`experiment_03_rerank_coverage_004.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_03_rerank_coverage_004.json).

The ranker now accepts an explicit coverage-weight parameter for controlled
experiments; the default value and behavior are unchanged.

### Experiment 4 — bounded deterministic query expansion

- **Problem:** `semantic-dns-expiry` did not retrieve its judged document in
  the top five. Inspection showed `doc-dns-caching` was vector rank 1 (distance
  0.6340) but had no FTS match, leaving it below the fused top five.
- **Hypothesis:** controlled domain synonyms could produce an FTS match while
  retaining the original query and vector lookup.
- **Technique:** opt-in phrase rules expand resolver/name-lookup language to
  DNS/domain-name-resolution/cache/TTL terms, and browser/website identity or
  trust language to TLS-certificate/hostname-validation terms. No LLM or
  external API is involved. Expansion is disabled by default.
- **Configuration:** default RRF weights, no threshold, default reranker,
  expansion enabled.
- **Result:** P@5 0.209091, R@5 0.975000, MRR@5 0.845833. The DNS result moved
  from absent to rank 4; the certificate result moved from rank 4 to rank 3.
  Two top-five lists changed; one query gained a relevant hit and none lost
  one.
- **Decision:** useful as a controlled experiment, but keep opt-in only. The
  phrase rules are narrowly aligned with this small synthetic benchmark and
  need independent-query validation before default enablement.
- **Artifact:** [`experiment_04_query_expansion.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_04_query_expansion.json).

### Experiment 5 — combine the two individually useful settings

- **Problem:** neither filtering nor expansion alone covered all 24 judged
  relevant pairs.
- **Hypothesis:** the .60 candidate cutoff and bounded expansion address
  separate weaknesses, so combining them may recover all relevant items.
- **Configuration:** distance cutoff 0.60, query expansion enabled, default
  RRF weights, default reranker weight 0.02.
- **Result:** P@5 0.218182, R@5 1.000000, MRR@5 0.841667. This retrieves all
  24 judged pairs and reaches the v1 P@5 ceiling. Two queries improved P@5
  (semantic DNS and multi-network diagnostics), none deteriorated, and 20
  were unchanged. Sixteen top-five lists changed.
- **Decision:** best measured v1 configuration, but not production-ready and
  not a pass of the 30% target. Keep the settings in reproducible experiment
  files only.
- **Artifacts:** [`experiment_05_filter_expansion.json`](../benchmarks/advanced_rag_baseline/experiments/experiment_05_filter_expansion.json)
  and two repeated runs with the `_repeat_1` and `_repeat_2` suffixes.

## G. Results comparison

Relative P@5 improvement is calculated against the original 0.20 baseline.

| Version | Technique | Precision@5 | Relative Precision Improvement | Recall@5 | MRR@5 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | Existing defaults | 0.200000 | 0.00% | 0.925000 | 0.829167 | Reference |
| Exp. 1a | FTS5 RRF weight 1.5 | 0.200000 | 0.00% | 0.925000 | 0.829167 | Reject |
| Exp. 1b | Vector RRF weight 1.2; FTS5 0.8 | 0.200000 | 0.00% | 0.925000 | 0.829167 | Reject |
| Exp. 2a | Cosine cutoff 0.65 | 0.200000 | 0.00% | 0.925000 | 0.829167 | Reject |
| Exp. 2b | Cosine cutoff 0.60 | 0.209091 | 4.55% | 0.950000 | 0.826667 | In-sample gain |
| Exp. 3 | Coverage weight 0.04 | 0.200000 | 0.00% | 0.925000 | 0.820833 | Reject |
| Exp. 4 | Bounded query expansion | 0.209091 | 4.55% | 0.975000 | 0.845833 | Opt-in only |
| Exp. 5 | Cutoff 0.60 + expansion | 0.218182 | 9.09% | 1.000000 | 0.841667 | Best v1 result; not production default |

## H. Final evaluation

The 30% Precision@5 criterion was **not achieved**. The best v1 result improved
P@5 by 9.09% relative (absolute +0.018182), from 0.20 to 0.218182. Recall@5
rose from 0.925 to 1.0, exceeding the experimental guardrail. MRR@5 rose from
0.829167 to 0.841667 (+1.51% relative).

The selected combined run and two repeats produced identical metrics and
rankings. A paired query bootstrap with 10,000 resamples and seed `20261212`
gave a 95% percentile interval of **[0.000000, 0.045455]** for the absolute
P@5 change. It includes zero. Three deterministic executions establish
reproducibility on this corpus, not statistical significance or generalization
to real traffic.

The fixed v1 ceiling, 0.218182, is below the requested 0.26. No valid
configuration can pass that target without adding judged relevant pairs or
changing the evaluation setup. Neither was done.

Verification:

- Focused benchmark/retrieval tests: **46 passed**.
- Full repository test suite: **167 passed, 1 skipped**.
- The final combined configuration matched across three runs; the default
  control reproduced the archived baseline's metrics and all 22 top-five
  rankings.
- All 16 saved experiment JSON reports parsed successfully.
- `git diff --check` passed; a separate trailing-whitespace scan was clean.
- Current SHA-256 fingerprints of the Stage 1 inputs/results:
  - `corpus.json`: `F6450AF308C57BC0B08096D8A3BF374611DE633E3EEC74A116C2FDB112EAF681`
  - `queries.json`: `CA39BE3425BD9644724FFAF174E5F2C911536364166ED5508882FBE01E192369`
  - `baseline_results.json`: `1289972CE9003F1BBF14AC24DE129063578D23CC35227733FD5926AFF6D0E7D4`

## I. Limitations

- The benchmark is small, synthetic, English-only, and authored around selected
  technical topics; it does not represent real Mikoni queries.
- Two no-relevant queries remain in Precision@5's fixed denominator, and their
  lack of labels further limits the maximum possible value.
- The final expansion phrases and .60 cutoff were selected using the same
  benchmark later used to measure them. The gains are vulnerable to
  benchmark-specific overfitting.
- The paired bootstrap is underpowered with 22 synthetic queries, and its
  interval includes no improvement.
- The structured channel returned no facts in this corpus. No structured-fact
  quality conclusion can be drawn.
- The cutoff is not calibrated for production. The default vector threshold,
  RRF weights, reranker weight, and query-expansion-off behavior remain
  unchanged.
- No latency, generated answers, user data, voice-loop path, or production
  store was evaluated.

## J. Conclusion and next steps

RRF reweighting did not affect relevant ranks. Stronger lexical reranking
slightly harmed MRR. Distance filtering and bounded query expansion improved
coverage on two specific misses; together they retrieved every judged pair,
but v1's fixed relevance support caps Precision@5 below the required target.
The best settings remain experimental and opt-in; no production defaults or
voice-loop behavior were changed.

For a future assignment attempt, retain v1 unchanged and create a separately
versioned, independently judged benchmark with enough relevant query/document
pairs that its maximum Precision@5 exceeds the acceptance target. Establish
that version's baseline before tuning, include a held-out query set, and test
the expansion rules on queries not used to author them. Do not compare a new
version's scores to v1 as if the evaluation conditions were identical.

## K. Stage 3.1 environment recovery and final verification

The initial failure was a sandbox visibility issue: the restricted shell
could not see the user's Python installation. In the permitted user-profile
execution context, the expected interpreter at
`C:\Users\Acer\AppData\Local\Programs\Python\Python312\python.exe` was
already present and reported Python 3.12.4. The downloaded official Python
3.12.4 x64 installer had a valid Python Software Foundation signature, but
was not run because the interpreter was already installed. The installer
file was removed afterward. `.venv-rag` still points at the old
`C:\Users\Acer\miloni` workspace and was not used.

A full duplicate dependency install into the second venv failed with
`Errno 28: No space left on device` when less than 350 MB remained. The
incomplete environment was removed after verifying its exact path was inside
the workspace. The existing `.venv` contains the pinned requirements, passes
`pip check`, and matches the original benchmark environment versions. A new
`.venv-stage3-verify` interpreter was created with Python 3.12.4; its local
`.pth` file shares the already-installed package directory to avoid another
approximately 1.6 GB copy. PyWin32's nested `.pth` bootstrap was enabled with
`site.addsitedir`. All dependency imports and `pip check` pass. The verification
interpreter is separate, while its package files remain shared with `.venv`.

Executable checks completed:

- Python 3.12.4; all 25 repository Python source files compiled in memory with
  no syntax errors.
- `benchmarks/advanced_rag_v2/build_dataset.py --check`: passed; fixed data
  matches the deterministic authoring source.
- Focused v2 tests: **21 passed**.
- v1 baseline tests: **7 passed**.
- Retrieval and search-index tests: **66 passed**.
- Full project suite: **188 passed, 1 skipped**.
- JSON validation: all **36** benchmark JSON artifacts parsed successfully.
- The v1 preservation SHA-256 manifest regression test passed as part of both
  focused and full test runs.
- `git diff --check`: passed.

One new held-out baseline was saved to
`benchmarks/advanced_rag_v2/results/baseline_heldout_stage3_1_verification.json`.
The three prior held-out runs plus this run pass
`verify_repeat_consistency`: aggregate metrics and every ordered top-five
ranking match. Corpus and query SHA-256 values match the fixed baseline inputs;
the retrieval configuration, model ID/revision, and environment versions also
match the prior reports (Python 3.12.4, ChromaDB 1.3.7,
sentence-transformers 6.3.0, PyTorch 2.15.0 CPU, Transformers 5.27.0,
huggingface-hub 2.6.0, NumPy 2.5.5, SQLite 3.45.3). The run used the offline
cached snapshot `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`.

The saved authoritative v2 results were independently recalculated and agree
with the reports: development P@5 0.308333, R@5 0.753968, MRR@5 0.904762
(24 queries); held-out P@5 0.341667, R@5 0.801587, MRR@5 0.904762 (24
queries). The split Precision@5 ceilings are 0.408333 and 0.425000. A 30%
relative improvement over the held-out baseline requires P@5 0.444167, while
the maximum mathematically possible relative improvement is 24.3902%. The
assignment target cannot be reached on the fixed held-out benchmark.

The earlier read-only audit verified all three saved held-out runs have the
same ordered rankings and metrics, checked the final dataset hashes and v1
preservation manifest, and passed `git diff --check`. No Stage 4 candidate was
run or tuned. The fixed 30% relative Precision@5 target remains mathematically
unattainable on held-out v2; it requires 0.444167, above the 0.425 ceiling.

## L. Stage 3.2 retrieval-error analysis and metric reassessment

Stage 3.2 established a fresh pre-refactor development baseline at
`benchmarks/advanced_rag_v2/results/baseline_development_stage3_2_pre.json`.
It reproduces the saved development metrics: P@5 0.308333, R@5 0.753968, and
MRR@5 0.904762 over 24 queries, including 21 answerable queries, 49 relevant
pairs, and three unanswerable queries. `build_dataset.py --check` passed
before analysis.

The new standalone `benchmarks/advanced_rag_v2/analyze_errors.py` runs only
development queries through the existing `RetrievalEngine` in a temporary
SQLite repository and ephemeral Chroma client. It records per-query final
ranks, channel ranks and metrics, candidate counts, and retrieval-stage
diagnostics without storing retrieved document text. It refuses to overwrite
results. Its fresh run matched every ordered top-five ranking and the core
aggregate metrics in the pre-refactor baseline. The diagnostic JSON is at
`benchmarks/advanced_rag_v2/diagnostics/development_retrieval_errors_stage3_2.json`.

Development outcomes: 13/21 answerable queries were complete, 6 partial, and
2 failed. Among 12 missed relevant documents, 11 appeared below rank five and
one was absent from the final candidate list. `ambiguous` was weakest at
R@5 0.333333; `semantic_match` followed at 0.444444. All three unanswerable
queries returned candidates, but no abstention rule exists, so this is not
reported as an unanswerable false-positive rate.

The held-out Precision@5 target remains mathematically unreachable: 30%
relative improvement requires 0.444167, while the ceiling is 0.425000, a
maximum relative gain of 24.39%. Recall@5 and MRR@5 also lack 30% relative
headroom on held-out v2. The metric reassessment recommends, subject to user
or instructor approval, considering 30% relative reduction in answerable
MissRate@5 as a revised objective, with P@5 as a precision guardrail. This
would require R@5 0.861111 on held-out and is only a proposal; no target or
metric definition was changed. Until approval, the existing P@5 target remains
the official one.

The cleanup audit found no high-confidence production-code deletion/refactor
that was safe without broader static-analysis or call-graph evidence. Only
the isolated diagnostic tool was added; ranking, query expansion defaults,
datasets, labels, saved results, v1 behavior, persistence, and app integrations
were preserved. Proposed Stage 4 ablations are documented but **were not
run**. See `docs/ADVANCED_RAG_ERROR_ANALYSIS.md`,
`docs/ADVANCED_RAG_METRIC_REASSESSMENT.md`, and
`docs/CODEBASE_CLEANUP_AUDIT.md` for methods and the full audit.

Post-change behavior was checked with a second new result at
`benchmarks/advanced_rag_v2/results/baseline_development_stage3_2_post.json`.
Its P@5, R@5, MRR@5, retrieved-relevant count, relevance-pair count, and every
ordered top-five list match the pre-change development result. The full test
suite passed (**188 passed, 1 skipped**); dataset authoring check passed; 26
Python sources compiled in memory; all 39 benchmark JSON files parsed; and
`git diff --check` passed. The development-only analysis adds no held-out
query-level tuning or production retrieval changes.

## Stage 4 development experiments and selection (2026-12-13)

Repository inspection, environment preflight, baseline reproduction, and candidate-pool analysis are complete. The user approved the development-only metric, quality guardrails, latency tolerances, paired bootstrap procedure, and bounded experiment grid in `docs/ADVANCED_RAG_STAGE4_PROTOCOL.md`. This does not establish instructor acceptance of the revised academic criterion. The development grid and selected-candidate repeat are complete; the research candidate is frozen. Held-out evaluation remains unauthorized and was not run.

The baseline preflight is saved separately at `benchmarks/advanced_rag_v2/results/baseline_development_stage4_preflight.json`; it reproduces P@5 0.308333, R@5 0.753968, MRR@5 0.904762 and every ordered development Top-5 list from Stage 3.2. The diagnostic at `benchmarks/advanced_rag_v2/diagnostics/stage4_preapproval_candidate_pool.json` confirms that 48 of 49 relevant pairs are in the current candidate pool and 37 are in the baseline Top-5. Eleven of twelve baseline missed pairs are therefore present below the cutoff; one more appears only at the diagnostic full channel depth 55. At a hypothetical perfect oracle over the current baseline ranking prefix, depth 10 is the smallest tested depth whose ceiling reaches the proposed 30% MissRate reduction point target and preserves baseline P@5. This is theoretical headroom, not an achieved improvement.

The approved primary metric is answerable-query macro MissRate@5 (`1 - Recall@5`) with a 30% relative reduction target. P@5 and MRR@5 must each meet baseline. Median and P95 latency limits are +10% and +20%; these are provisional research tolerances, not production SLOs. The best observed result, R10 without identifier bonus, reached P@5 0.316667, R@5 0.777778, MRR@5 0.914286, MissRate@5 0.222222, a 9.68% error reduction. This preserves quality guardrails but misses the 30% objective. Its relative error-reduction bootstrap 95% interval is 0%–27.91%. The selected quality metrics and rankings reproduced, while latency P95 remains inconclusive after paired repeats.

Python 3.12.4 was found installed and executed in its authorized context. The existing `.venv-stage3-verify` was reused without package changes. The local embedding snapshot remained pinned and offline; Cross-Encoder was not cached or downloaded. Dataset hashes were unchanged. Final verification passed: **199 tests passed, 1 skipped**; Stage 4 focused tests **11 passed**; v1 fingerprint test **1 passed, 20 deselected**; dataset authoring check, `pip check`, all 64 benchmark JSON parses, frozen hash checks, and `git diff --check` passed. Held-out independence remains limited by historical query edits and harness validation; any later authorized run must be reported as a fixed secondary evaluation, not an untouched independent test. Disk readings differed (Python reported 14,739,636,224 bytes free; a PowerShell check reported about 1.78 GiB), so no model acquisition was attempted.


The user approved the proposed development-only objective and clarified the latency tolerances (median increase ≤10%, P95 increase ≤20%), paired bootstrap (10,000 samples, seed `20261213`), and bounded experiment grid; instructor acceptance remains unknown. Python 3.12.4 was verified to exist and execute in its authorized context. The existing `.venv-stage3-verify` ran the final full project suite (**199 passed, 1 skipped in 30.75s**) and focused Stage 4 suite (**11 passed**). No Python installation or dependency changes were needed. Development optimization is complete under the fixed grid in `docs/ADVANCED_RAG_STAGE4_PROTOCOL.md`; at this Stage 4.0 checkpoint held-out remained unauthorized and model acquisition required a separate later authorization.

## Stage 4.1 multilingual Cross-Encoder development evaluation (2026-12-13)

The user separately authorized local acquisition and development-only evaluation of `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` at pinned revision `1427fd652930e4ba29e8149678df786c240d8825`; held-out evaluation remains explicitly unauthorized. The verified model is an XLM-RoBERTa sequence classifier with 12 layers, hidden size 384, about 117.6M parameters, Apache-2.0 license, and mMARCO multilingual training including Russian. Only the safetensors weights plus tokenizer/config files were acquired (~493 MB); no ONNX, alternate weights, training artifacts, remote code, or dependency changes. Python 3.12.4, PyTorch 2.15 CPU, Transformers 5.27, Sentence Transformers 6.3, Hub 2.6 and safetensors 0.8 were reused. Offline model load and synthetic inference succeeded.

| Configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative reduction | Median / P95 ms | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---|
| Original baseline | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 163.23 / 262.00 | Reference |
| Frozen lightweight R10 | 0.316667 | 0.777778 | 0.914286 | 0.222222 | 9.68% | 180.40 / 290.28 | Quality target missed; latency pass in paired run |
| Cross-Encoder Top-10 | 0.350000 | 0.865079 | 1.000000 | 0.134921 | 45.16% | 868.47 / 1460.84 | P/MRR pass; median/P95 latency fail |
| Cross-Encoder Top-20 | 0.391667 | 0.960317 | 1.000000 | 0.039683 | 83.87% | 1638.75 / 2973.20 | P/MRR pass; median/P95 latency fail |
| Corrected depth-only 10 | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 118.76 / 179.74 | MRR/median pass; P95 inconclusive |
| Corrected depth-only 20 | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 124.25 / 216.63 | MRR/median/P95 inconclusive |

Top-10's paired relative MissRate reduction CI was 0%–77.42%, so it did not establish positive improvement beyond sampling uncertainty or the 30% criterion. Top-20's CI was 52.63%–100%, supporting at least 30% on this development sample. Top-10/20 latency increased +423.73%/+785.08% median and +484.89%/+853.66% P95; paired interval lower bounds exceeded the +10%/+20% tolerances. Model inference alone took 671/1197 ms median/P95 at depth 10 and 1463/2734 ms at depth 20. Cold initialization took 15.99 seconds; process working set peaked around 2.04 GB. Top-20 improved recall on six queries and degraded none, raised multi-document completeness to 90.48%, and had zero unanswerable hard-negative hits. Top-10 improved three queries, degraded none, but introduced one unanswerable hard-negative hit.

No configuration satisfies all quality, latency, and reproducibility requirements. The 30% development engineering target was achieved by the neural quality leader, but Cross-Encoder Top-20 is not selected or recommended for production because latency fails by a wide margin. The existing frozen lightweight config remains intact. No optional hybrid was run because blending the same Cross-Encoder scores does not remove its measured inference cost. Instructor acceptance remains unknown.

The Stage 4.1 grid and corrected depth-control result summaries, complete query-level records, latency samples, hashes, and limitations are documented in `docs/ADVANCED_RAG_CROSS_ENCODER_EXPERIMENT.md`. The first runner invocation was rejected by automatic review because it materialized both splits through the general loader before filtering. The runner was corrected to materialize only development records; the authorized run then proceeded. The first depth-control rows skipped the baseline reranker; they remain preserved as historical artifacts and were excluded from interpretation after a corrected depth-only rerun. No held-out evaluation, Benchmark v3, production integration, data change, or dependency change occurred.

## Stage 6 — extended metrics and acceptance audit

Stage 6 rechecked saved A–D rankings against the unchanged v2 labels. It clarifies that the historical `multi_document_completeness` implementation used the subset `|G(q)|>1`. All 21 answerable queries per split satisfy that rule, so the previously reported 61.90%→90.48% development and 57.14%→85.71% secondary values are Complete Evidence Rate@5 over all answerable queries. The explicitly tagged `multi_document` category contains only three queries per split and is reported separately.

For the predefined primary D vs A, Complete Evidence Rate rises from 13/21 to 19/21 on development (+28.57 percentage points, +46.15% relative), and from 12/21 to 18/21 on the fixed secondary split (+28.57 points, +50%). Paired bootstrap relative 95% intervals are 12.50%–111.11% and 6.67%–137.50%. Every leave-one-query-out estimate remains above 30%, but the bootstrap intervals include effects below 30%; this retrospective completeness analysis does not establish the threshold beyond uncertainty. The existing MissRate results remain the predefined objective: D's point reductions are 83.87% and 72%, with the secondary historical interval 18.18%–100%. Original Precision@5 ceiling conclusions remain unchanged.

Stage 6 also audited three-query explicit-category completeness, partial evidence, hard-negative exposure, and unanswerable behavior. No abstention mechanism exists, so retrievals for unanswerables are not labeled false accepted answers. The detailed definitions, pair transitions, uncertainty, and academic status are in [`ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md`](ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md) and [`ADVANCED_RAG_ACCEPTANCE_AUDIT.md`](ADVANCED_RAG_ACCEPTANCE_AUDIT.md).

Historical latency classifications remain unchanged. The displayed A/B development ratios (+10.52% median and +10.79% P95) are unpaired aggregate comparisons; the retained paired summary reports −8.68%/−36.20% with upper interval bounds +6.09%/+14.44%. Raw timing vectors are unavailable, so they cannot be independently reconstructed. A new optional timing run was blocked because the verified venv launcher references a missing Python 3.12.4 interpreter; Stage 6 prohibits system Python and dependency changes. See [`ADVANCED_RAG_LATENCY_VALIDATION.md`](ADVANCED_RAG_LATENCY_VALIDATION.md).

The original assignment's Precision target remains impossible on the fixed labels, while the revised MissRate target is an approved engineering criterion only; instructor acceptance is still unknown. Stage 6's additional completeness findings are exploratory and do not revise the original success criterion or production recommendation. No retrieval optimization or production integration was performed.

Stage 6 verification completed with Python 3.12.4 in `.venv-stage3-verify`: **224 passed, 1 skipped** for the full test suite and **13 passed** for the Stage 6 tests. Python syntax compilation, `build_dataset.py --check`, `pip check`, 67-file JSON parsing, dataset/configuration hash checks, and `git diff --check` passed. Python was restored only in the previously authorized per-user AppData path, without changing PATH or shared dependencies. The optional new latency run was not made: preflight found 689,516 KiB available memory versus the prior comparable run's 2,042,167,296-byte process peak. Historical latency classifications remain as documented; no new raw observations were collected.

## Stage 5 — fixed secondary evaluation and final conclusion

Stage 5 authorization allowed a final evaluation on the existing fixed secondary split, with no tuning, configuration selection, data modification, or production integration. The split is not described as untouched or independent because of its documented query-text edits and harness exposure. The runner materialized only the secondary records and used temporary SQLite and ephemeral Chroma storage.

The four historical secondary baseline artifacts agreed on every ordered Top-5 ranking. Reproduction yielded P@5/R@5/MRR@5/MissRate@5 = 0.341667/0.801587/0.904762/0.198413. The original 30% Precision target is 0.444167, while the fixed-label ceiling is 0.425, so that criterion is impossible on this split. The revised MissRate target is 0.138889 or lower (Recall at least 0.861111); instructor acceptance of the revised criterion remains unconfirmed.

| Configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative reduction | Median/P95 ms | Quality target | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---|---|
| A Original baseline | 0.341667 | 0.801587 | 0.904762 | 0.198413 | 0% | 103.62*/125.00* | Reference | Reference |
| B Frozen lightweight R10 | 0.350000 | 0.825397 | 0.904762 | 0.174603 | 12% | 104.56/136.95 | No | Median pass; P95 inconclusive |
| C Cross-Encoder Top-10 | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72% | 494.70/626.08 | Yes, point estimate | Latency median/P95 fail |
| D Cross-Encoder Top-20 (primary) | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72% | 847.43/1015.03 | Yes, point estimate | Latency median/P95 fail |

*A's latency is reconstructed from the B-paired aggregate deltas; each candidate was compared with its own baseline timing rounds. The raw vectors are not available. Stage 4.1's displayed baseline/lightweight latencies likewise came from different measurement subsets; its retained paired summary classifies B as passing both latency gates (median change −8.68%, P95 −36.20%; CI upper bounds +6.09% and +14.44%). The clarification is recorded in `docs/ADVANCED_RAG_CROSS_ENCODER_EXPERIMENT.md`.

The primary D comparison's paired relative MissRate reduction interval is 18.18%–100%. It supports positive improvement beyond zero, but does not statistically establish the 30% target. C's secondary interval is 35.29%–100%. Both C and D improve point P@5/MRR guardrails, but MRR effect intervals include zero. Their latency increases are +388.66%/+393.00% (C median/P95) and +706.08%/+714.38% (D); both fail decisively. D matched C's secondary quality while using more inference time. The original candidate pool already contained 50/51 relevant pairs and complete evidence for 20/21 answerable queries; neural reranking improved their ordering. No configuration is ready for immediate production integration. This quality–latency trade-off is a useful research result, not grounds to call the study a failure.

Full Stage 5 methods, confidence intervals, resource measurements, methodological limitations, future architecture proposals, exact hashes, and verification status are in [`docs/ADVANCED_RAG_FINAL_EVALUATION.md`](ADVANCED_RAG_FINAL_EVALUATION.md). A concise academic summary is in [`docs/ADVANCED_RAG_RESEARCH_SUMMARY.md`](ADVANCED_RAG_RESEARCH_SUMMARY.md). Machine-readable results are preserved at `benchmarks/advanced_rag_v2/results/stage5_secondary_20261213T131136638449Z_summary.json`. Stage 5 created frozen C/D configs and new results only; datasets, historical results, dependencies, production settings, and live data stores were not changed.
