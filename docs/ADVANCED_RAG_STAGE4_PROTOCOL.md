# Advanced RAG Stage 4 Protocol (pre-approval)

## Status and scope

The user approved this engineering protocol on 2026-12-13. Instructor acceptance of a revised assignment criterion remains pending. The primary metric, quality guardrails, paired bootstrap procedure, latency tolerances, and bounded development grid below are fixed before optimization runs. All candidate selection is restricted to development data. A held-out run requires a separate explicit authorization checkpoint.

The Stage 4 work remains isolated from production databases, the active Voice Loop, and retrieval defaults. The existing embedding model and revision are retained. No external API or model download was used.

## Research hypothesis

Stage 3.2 found 11 of 12 missed relevant development pairs below the final Top-5, suggesting a ranking bottleneck. Stage 4 preflight now confirms that these 11 items are present in the unchanged engine's returned candidate list. A lightweight second-stage ranker might improve Top-5 retrieval, but oracle results are upper bounds only and do not establish that a practical scorer can realize them.

## Metric proposal

The original assignment's historical target is a 30% relative Precision@5 improvement. It remains in the record. On v2 held-out, baseline P@5 is 0.341667, so the target is 0.444167 while the theoretical ceiling is 0.425000; the target cannot be attained on this fixed split. Stage 3.2 likewise showed the v1 Precision ceiling matched its historical best result.

Proposed alternative primary measure, pending approval: answerable-query macro Retrieval MissRate@5, defined under the existing evaluator policy as `1 - Recall@5`. Proposed target: at least 30% relative MissRate reduction from the split-specific authoritative baseline. Define relative reduction as `(baseline_miss_rate - candidate_miss_rate) / baseline_miss_rate`; if baseline miss is zero, the relative reduction is undefined and must be reported as null. This is not a 30% relative increase in Recall, nor an alteration of historical metric definitions. Assignment acceptance requires instructor confirmation.

Using exact values from the baseline metrics (not rounded display values):

| Split | Baseline Recall@5 | Baseline MissRate@5 | MissRate at 30% reduction | Equivalent Recall@5 |
|---|---:|---:|---:|---:|
| Development | 0.753968253968254 | 0.246031746031746 | 0.172222222222222 | 0.827777777777778 |
| Held-out | 0.801587301587302 | 0.198412698412698 | 0.138888888888889 | 0.861111111111111 |

The held-out figures are baseline arithmetic only. Held-out query-level errors were not used for candidate-pool analysis or optimization.

## Approved quality guardrails

- Precision@5 must be at least the authoritative baseline for each split.
- MRR@5 must be at least baseline. This guardrail protects first-result quality in a voice assistant where users may act on the first returned item.
- Report fully successful answerable-query rate, multi-document completeness, answerable-query failure rate, and unanswerable-query behavior. The current system has no abstention rule; returned documents for an unanswerable query are not called false positives.
- Keep existing scoring definitions and labels fixed. Do not tune against held-out results.

## Proposed performance protocol

The preflight ran on Windows 11, Intel64 Family 6 Model 158, Python 3.12.4, CPU PyTorch 2.15.0+cpu with four threads, Sentence Transformers 6.3.0, ChromaDB 1.3.7, and the local `paraphrase-multilingual-MiniLM-L12-v2` snapshot at revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. There were 24 development queries. The warm measurement excluded model initialization and index construction. The baseline warm aggregate across 5 rounds (120 query observations) had median 165.22 ms and P95 336.14 ms; round P95 ranged from 188.87 to 388.08 ms. These observations are noisy and do not support an absolute application latency SLO.

Approved gate: measure baseline and candidate under comparable conditions, in alternating execution order, with identical query order, warm model/index, hardware, and concurrency. Report median and P95 warm latency, absolute/relative deltas, paired confidence intervals where feasible, variability, and additional reranking cost. Measure cold model initialization and index setup separately. The limits are median increase ≤10% and P95 increase ≤20%. These are research tolerances, not production SLOs. Classify a latency metric as pass only when its paired 95% interval upper bound is within the limit; classify fail when its lower bound is above the limit; otherwise classify it inconclusive. A statistically insignificant difference does not prove equivalence. Oracle preflight timings are not optimization timings.

The raw preflight JSON also records a provisional descriptive ceiling based on the maximum of the five observed baseline round P95s (388.08 ms). The approved relative tolerances above supersede that descriptive value.

## Approved statistical plan

Use paired query-level bootstrap resampling, preserving baseline/candidate pairing, with 10,000 resamples and fixed seed `20261213`. Report point estimates and 95% intervals for absolute Precision, Recall, MissRate, and relative MissRate reduction; report per-query improved/degraded/unchanged counts. Distinguish observed point improvement, evidence of positive change, and evidence that reduction reaches 30%. A confidence interval excluding zero does not establish that the effect is at least 30%. With a zero baseline MissRate, relative reduction is undefined. Development intervals are exploratory because development data also drives selection. The small synthetic benchmark and correlated topics limit generalization.

## Pre-registered bounded development grid

All rows below use the fixed development split, same baseline model revision, unchanged labels, and unique new output paths. Candidate selection will use exact metrics and the rules below; no query-specific or label-based scoring feature is allowed.

| ID | Hypothesis/configuration | Predefined settings |
|---|---|---|
| C0 | Control | Existing baseline config, channel limits FTS5=40/vector=30, RRF weights structured=1.5/FTS5=1.0/vector=0.8, k=60, no cosine cutoff, expansion off |
| D10 | Depth-only control | FTS5/vector limits=10; baseline weights, k=60, cutoff and expansion unchanged |
| D20 | Depth-only control | FTS5/vector limits=20; baseline weights, k=60, cutoff and expansion unchanged |
| F10K20 | Fusion sensitivity | FTS5/vector=10; baseline weights; RRF k=20 |
| F20V12 | Fusion sensitivity | FTS5/vector=20; structured=1.5/FTS5=1.0/vector=1.2, k=60 |
| R10 | Deterministic reranker | Baseline candidate generation; score only top 10 fused candidates with predeclared title, heading, body-token coverage and exact technical-identifier features |
| R20 | Deterministic reranker | Same fixed scorer, top 20 fused candidates; included due oracle headroom at depth 20 |
| R10-no-title-heading | Ablation | R10 scorer with title/heading features zeroed |
| R10-no-identifier | Ablation | R10 scorer with exact technical-identifier feature zeroed |
| QE | Stage 2 candidate | Existing `stage4_candidate.json` with only query expansion enabled; cutoff off |
| CF | Stage 2 candidate | Existing `stage4_candidate.json` settings with only cosine filter 0.6 enabled; expansion off |
| QE+CF | Stage 2 candidate | Exact existing `stage4_candidate.json` |
| COMBO | Conditional combination | At most one combination: best reranker by approved selection rule plus the better of QE/CF/QE+CF, only if both components individually pass P@5 and MRR@5 guardrails and improve MissRate point estimate. Otherwise skip and record reason. |

The original baseline remains the control. The Stage 2 candidates are evaluated separately before the conditional combination. No channel depth 55 experiment is in the grid. No unrestricted coefficient/weight search is permitted. The reranker coefficients and deterministic tie-break are fixed in the new experimental module before R10/R20 runs.

## Candidate selection and experiment rules

Run inexpensive deterministic ranking changes first, one isolated hypothesis at a time, on development only. Preserve each configuration, output, runtime, failures, and regressions under new filenames. Do not overwrite baseline artifacts. A candidate is quality-eligible only if P@5 and MRR@5 meet or exceed baseline. Among eligible candidates, prefer those whose observed MissRate reduction reaches 30%; then prefer acceptable latency, lower latency among comparable quality, and simpler implementation. Report statistical evidence separately; development intervals are exploratory. If none meets the target, report the best trade-offs without relaxing criteria. Freeze the selected development configuration and its hash before any held-out evaluation. Do not use Cross-Encoder weights; a model acquisition proposal and separate authorization are required.

## Dataset and independence audit

The v2 data hashes recorded at preflight are corpus `b2da458343752ca423551bc18177c190c56eec77ce342ad099a54f2bf511518d` and query/judgment file `025d7cc2c8d6b145ff9b3a9968f5ac4cc4d122a7c6f85ee829123170348a1371`. The design history records that a preliminary unscoped pilot was followed by project-routing prefixes on every query (all 24 held-out query texts changed; labels did not), and an expansion-overlap pilot was followed by phrase changes to one development and one held-out query (labels did not). The report also says held-out data was inspected during harness validation. Therefore this split is not an untouched independent test set. A later run may be disclosed as an exploratory held-out check only; it cannot establish strict independent generalization. Any additional independent dataset requires explicit user approval before creation or evaluation.

## Authorization checkpoints

1. **Approved:** user authorized the primary metric, quality guardrails, latency tolerances, and development-only experiment grid. This does not imply instructor acceptance.
2. **Separate later checkpoint:** after approved development experiments and configuration freeze, present results, hashes, limitations, and independence audit, then request explicit authorization before any held-out evaluation.
3. No production integration is in scope for Stage 4.
