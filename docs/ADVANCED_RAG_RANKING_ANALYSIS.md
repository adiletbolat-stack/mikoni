# Advanced RAG Stage 4 Ranking and Candidate-Pool Analysis

## Scope

This is a development-only pre-approval diagnostic. It fixes the candidate lists first and then uses development judgments to calculate ideal-oracle upper bounds. It does not score an experimental ranking algorithm, does not alter labels, and does not use held-out query-level results. Oracle values must not be presented as achieved retrieval quality.

Artifact: `benchmarks/advanced_rag_v2/diagnostics/stage4_preapproval_candidate_pool.json`. The analysis used the current baseline result at `benchmarks/advanced_rag_v2/results/baseline_development_stage4_preflight.json`, whose metrics and rankings reproduce the Stage 3.2 development baseline exactly.

## Baseline candidate pool

Across 24 development queries, the unchanged engine returned a mean of 33.25 unique fused candidates (FTS5 mean 14.42; vector mean 30.00; mean FTS5/vector overlap 11.17). The raw channel union matched the returned candidate list for every query. The 49 judged relevant query-document pairs include 48 relevant items in the current candidate pool and 37 in the actual final Top-5. Thus 11 of the 12 baseline misses are rankable from the unchanged result's candidates; one relevant pair is absent at current limits. Raising both lexical and vector channel limits to 55 exposed that final relevant item. No pair remained unavailable at that diagnostic depth.

## Oracle by unchanged baseline ranking prefix

The first table takes the first D candidates from the already-produced baseline list. It measures the maximum possible Top-5 result if labels were used by a perfect oracle; no scorer or reranking latency is included.

| Input depth D | Relevant pairs available | Candidate recall | Oracle P@5 | Oracle R@5 | Oracle MissRate@5 | Max relative MissRate reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 37/49 | 0.753968 | 0.308333 | 0.753968 | 0.246032 | 0.00% |
| 10 | 41/49 | 0.833333 | 0.341667 | 0.833333 | 0.166667 | 32.26% |
| 15 | 45/49 | 0.920635 | 0.375000 | 0.920635 | 0.079365 | 67.74% |
| 20 | 45/49 | 0.920635 | 0.375000 | 0.920635 | 0.079365 | 67.74% |
| 30 | 48/49 | 0.984127 | 0.400000 | 0.984127 | 0.015873 | 93.55% |
| 55 | 48/49 | 0.984127 | 0.400000 | 0.984127 | 0.015873 | 93.55% |

Depth 10 is the smallest tested prefix whose perfect-oracle upper bound clears the proposed 30% error-reduction point target while preserving baseline P@5. This is only theoretical headroom, not evidence a practical ranker can meet either metric. The unchanged baseline engine currently returns a larger mean pool (33.25), so D=10 is a ranker input cap rather than a candidate-generation setting.

## Per-channel candidate-depth diagnostic

This separate diagnostic reruns development retrieval with both lexical and vector limits set to each listed depth. Actual quality for these changed retrieval configurations was deliberately not scored before metric approval. The following are oracle upper bounds only.

| Per-channel limit | Mean fused pool | Relevant pairs available | Candidate recall | Oracle P@5 | Oracle R@5 | Max relative MissRate reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 8.54 | 43/49 | 0.873016 | 0.358333 | 0.873016 | 48.39% |
| 10 | 16.13 | 46/49 | 0.936508 | 0.383333 | 0.936508 | 74.19% |
| 15 | 21.83 | 48/49 | 0.984127 | 0.400000 | 0.984127 | 93.55% |
| 20 | 25.96 | 48/49 | 0.984127 | 0.400000 | 0.984127 | 93.55% |
| 30 | 33.25 | 48/49 | 0.984127 | 0.400000 | 0.984127 | 93.55% |
| 55 | 55.00 | 49/49 | 1.000000 | 0.408333 | 1.000000 | 100.00%* |

*At full candidate coverage, the oracle MissRate is zero, so the relative reduction formula has a nonzero baseline denominator and equals 100%. If the baseline miss denominator were zero, relative reduction would instead be undefined.

## Interpretation and bottlenecks

- Ranking is a substantial observed development bottleneck: 11 baseline misses occur below Top-5 in the accessible unchanged candidate list.
- Candidate generation also contributes: one relevant pair is absent at current limits, though it appears when both channels are expanded to 55.
- At tested per-channel depth 15, 48 of 49 relevant pairs are available and the oracle could reach the proposed point target while keeping P@5 above baseline. A real ranker can fall well short of this bound.
- Full-depth oracle results use judgments to select the best possible five documents and therefore substantially overstate achievable quality.
- Oracle timings are not reranker timings. Preflight baseline timing rounds were noisy; no performance claim about an experimental ranking method is possible yet.

The held-out split was not used for this analysis. Its independence is limited by prior query edits and harness inspection described in `docs/ADVANCED_RAG_STAGE4_PROTOCOL.md`.

## Stage 4 development experiment findings

The approved candidate-depth-only controls reduced quality: depth 10 produced P@5 0.300000/R@5 0.722222 and depth 20 P@5 0.300000/R@5 0.730159. Increasing vector RRF weight to 1.2 at depth 20 produced P@5 0.291667/R@5 0.714286. The depth-10 RRF k=20 variant also failed the P@5 and MRR guardrails. Candidate generation stayed unchanged for the best observed result; plain depth controls did not explain its gain.

The deterministic top-10 reranker without the technical-identifier bonus had P@5 0.316667, R@5 0.777778, MRR@5 0.914286, MissRate@5 0.222222, and 9.68% relative MissRate reduction. It moved one more relevant item into Top-5 than baseline (38/49 versus 37/49), from an ambiguous answerable query. It preserves both quality guardrails but misses the approved 30% point target. The paired bootstrap 95% interval for relative error reduction was 0.00%–27.91%; it did not show a positive lower bound and its upper bound remained below 30%.

The full deterministic reranker and its title/heading ablation had the same P/R/Miss metrics but MRR@5 0.890476, below baseline. Removing the identifier feature retained the P/R improvement and raised MRR to 0.914286, so the identifier bonus was excluded. R10's additional feature-scoring cost on final repeat was median 1.75 ms, P95 3.39 ms. End-to-end latency classification was inconclusive because paired P95's 95% interval crossed the +20% limit; quality repeatability does not establish latency stability.

Query expansion alone reproduced baseline metrics. Cosine filtering and the combined Stage 2 config lowered P@5 to 0.300000 and increased MissRate. No Stage 2 candidate reduced MissRate while satisfying the P@5 guardrail, so the bounded combined experiment was skipped. The complete matrix, confidence intervals, output paths, and decisions are in `docs/ADVANCED_RAG_STAGE4_EXPERIMENTS.md` and the unique result JSONs.
