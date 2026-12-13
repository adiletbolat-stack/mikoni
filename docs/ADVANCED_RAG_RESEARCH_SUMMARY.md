# Mikoni Advanced RAG — Research Summary

## Background and problem

Mikoni's hybrid knowledge retrieval combines SQLite-backed structured facts, FTS5 text search, Chroma vector search, reciprocal-rank fusion, and a deterministic reranker. The research examined why relevant evidence could remain outside the first five results and whether bounded ranking changes could improve retrieval without an excessive latency cost.

The original Precision@5 objective was constrained by the small fixed judgment set. In the original v1 benchmark, 24 relevant pairs across 22 queries yield a maximum Precision@5 of 24/(22×5) = 0.21818, below the requested 0.26. On the v2 fixed secondary set, baseline Precision 0.341667 implies a 30% target of 0.444167, above its fixed-label ceiling of 0.425. The alternative engineering measure was answerable-query `MissRate@5 = 1 − Recall@5`, with a 30% relative reduction target. Instructor acceptance of that revised assignment criterion remains unconfirmed.

## System and evaluation

The benchmark uses a synthetic technical corpus, fixed relevance judgments, and development/secondary splits. Each run uses isolated temporary SQLite and ephemeral Chroma stores. The original hybrid baseline remains the reference. Development-only candidate-pool and oracle analysis found 11 of 12 missed relevant development pairs in the baseline's candidate list, suggesting ranking was the principal observed bottleneck.

Stage 4 tested bounded deterministic reranking and a pinned multilingual Cross-Encoder. Stage 5 then evaluated only the predeclared frozen configurations on the unchanged fixed secondary split: original baseline A, lightweight R10 B, Cross-Encoder Top-10 C, and Cross-Encoder Top-20 D. D was the predefined primary comparison. Paired bootstrap used 10,000 query resamples with seed `20261213`; latency used five alternating paired rounds and fixed +10% median/+20% P95 limits.

## Results

| Split / configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative MissRate reduction |
|---|---:|---:|---:|---:|---:|
| Development A baseline | 0.308333 | 0.753968 | 0.904762 | 0.246032 | — |
| Development B lightweight | 0.316667 | 0.777778 | 0.914286 | 0.222222 | 9.68% |
| Development C Top-10 | 0.350000 | 0.865079 | 1.000000 | 0.134921 | 45.16% |
| Development D Top-20 | 0.391667 | 0.960317 | 1.000000 | 0.039683 | 83.87% |
| Secondary A baseline | 0.341667 | 0.801587 | 0.904762 | 0.198413 | — |
| Secondary B lightweight | 0.350000 | 0.825397 | 0.904762 | 0.174603 | 12.00% |
| Secondary C Top-10 | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72.00% |
| Secondary D Top-20 (primary) | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72.00% |

On the secondary split, C/D improved MissRate on 6/7 answerable queries respectively; D had one degraded query. Their relative-reduction 95% intervals were C 35.29%–100% and D 18.18%–100%. Thus D shows a positive effect beyond zero, while its interval does not establish the 30% target. C's interval clears 30%, but it remains a secondary comparison. MRR intervals include zero. The Cross-Encoder raised multi-document completeness from 57.14% to 85.71% and reduced answerable-query failure from 4.76% to zero.

The secondary improvement transferred at the point-estimate level, but quality came at substantial CPU cost. Median/P95 latency increased by +388.66%/+393.00% for C and +706.08%/+714.38% for D, far outside guardrails. Top-20 produced no measured quality gain over Top-10 in this split. Lightweight B met the median latency gate, while its P95 status was inconclusive and its 12% MissRate reduction missed target. No configuration is appropriate for immediate production integration.

## Limitations and conclusion

The fixed secondary split has prior query-text changes and harness exposure; it is not a pristine independent test set. This small synthetic benchmark, with only 24 secondary queries and three unanswerable queries, limits generalization. CPU latency is environment-specific. The research demonstrates that a multilingual Cross-Encoder can improve ranking quality on both evaluated splits, and that its current CPU cost makes that quality unattractive under the approved latency limits. Selective reranking, smaller models, optimized runtimes, quantization, acceleration, asynchronous retrieval, two-tier modes, reduced candidate depth, and caching are future research directions only.

Full metrics, confidence intervals, hashes, latency analysis, configuration identities, limitations, future proposals, and verification results are in [`ADVANCED_RAG_FINAL_EVALUATION.md`](ADVANCED_RAG_FINAL_EVALUATION.md). Machine-readable results are in [`stage5_secondary_20261213T131136638449Z_summary.json`](../benchmarks/advanced_rag_v2/results/stage5_secondary_20261213T131136638449Z_summary.json).

## Stage 6 — evidence completeness and acceptance

The historical “multi-document completeness” figure is actually complete evidence retrieval over all answerable queries: all 21 answerable queries in each split have more than one judged relevant document. For D versus A, Complete Evidence Rate@5 increases 13/21→19/21 on development (+46.15%) and 12/21→18/21 on the fixed secondary split (+50%). Paired bootstrap intervals are +12.50%–+111.11% and +6.67%–+137.50%, so both point changes exceed 30% but the intervals do not establish a 30% lower bound. A separate explicit `multi_document` category has only three queries per split and is too small for a stable estimate. These are exploratory completeness findings, not a replacement for the predefined MissRate objective.

The original Precision target remains mathematically impossible on the v1 and fixed v2 secondary labels. Revised MissRate reductions for D remain 83.87% development and 72% secondary; only the development historical interval has a lower bound above 30%. Instructor acceptance of the revised engineering target is unknown. Historical latency summaries support the recorded B/C/D classifications, but raw paired timing vectors are unavailable. Python 3.12.4 was restored to the previously authorized per-user path, and the full suite passed (224 passed, 1 skipped). A new timing run was withheld after preflight found 689,516 KiB free memory versus a 2,042,167,296-byte peak in the prior comparable Stage 5 workload. No research optimization or production integration was undertaken.

See [`ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md`](ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md), [`ADVANCED_RAG_ACCEPTANCE_AUDIT.md`](ADVANCED_RAG_ACCEPTANCE_AUDIT.md), and [`ADVANCED_RAG_LATENCY_VALIDATION.md`](ADVANCED_RAG_LATENCY_VALIDATION.md) for the complete audit and limitations.
