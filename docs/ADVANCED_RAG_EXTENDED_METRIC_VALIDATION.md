# Stage 6 — Extended Metric Validation

## Scope and sources

This is an offline reanalysis of the frozen development rankings and the fixed secondary rankings. It does not rerun retrieval, tune a configuration, or evaluate generated answers. Authoritative rankings were loaded from the Stage 3.2/4 development results for A–D and `stage5_secondary_20261213T131136638449Z_summary.json` for the fixed secondary split. The benchmark and configuration identities are recorded in `benchmarks/advanced_rag_v2/diagnostics/stage6/`.

Each split has 24 queries: 21 answerable and 3 unanswerable. There are 49 development and 51 secondary relevant query-document pairs. All answerable queries have between two and five judged relevant documents; none has more than K=5. Thus Complete Evidence Rate@5 has theoretical ceiling 1.0 on both splits. All 21 answerable queries meet the relevance-count rule `|G(q)| > 1`, while only three queries per split carry the explicit `multi_document` category.

## Metric definitions and implementation audit

Let `G(q)` be the judged relevant document set and `T5(q)` the unique retrieved Top-5 set.

| Metric | Formula and unit | Denominator and treatment | Bounds |
|---|---|---|---|
| Precision@5 | Mean `|G∩T5|/5` over queries | All 24 queries; unanswerables contribute zero | 0–1 |
| Macro Recall@5 | Mean `|G∩T5|/|G|` | 21 answerable queries | 0–1 |
| Micro Recall@5 | Total relevant hits / total relevant pairs | 49 dev or 51 secondary pairs | 0–1 |
| MRR@5 | Mean reciprocal rank of first relevant hit; zero if none | 21 answerable queries | 0–1 |
| MissRate@5 | `1 − macro Recall@5` | 21 answerable queries; not the no-hit rate | 0–1, lower is better |
| Complete Evidence Rate@5 | `1[ G(q) ⊆ T5(q) ]` averaged | 21 answerable queries; a query with more than five relevant docs would remain in the denominator and could not succeed | 0–1 |
| Multi-document Complete Evidence Rate@5 | Same complete-evidence indicator | Answerable subset with `|G(q)|>1`; 21 here | 0–1 |
| Explicit-category completeness | Same indicator | `category=multi_document`; 3 here | 0–1 |
| Answerable Success Rate@5 | `1[ |G∩T5|>0 ]` averaged | 21 answerable queries | 0–1 |
| Partial Evidence Rate@5 | `1[0<|G∩T5|<|G|]` averaged | 21 answerable queries | 0–1 |
| Answerable Failure Rate@5 | `1 − Success Rate@5` | Derived from the same 21 queries | 0–1 |

The evaluator uses the first five unique ranked IDs. Duplicate Top-5 IDs and duplicate relevance annotations are invalid. Empty retrieval has zero hits. Unanswerables are excluded from recall, MRR, completeness, success, and partial-evidence denominators but remain in Precision@5's fixed five-slot denominator. No query has more than five relevant labels, so there is no unattainable-completeness query in these splits.

The old `multi_document_completeness` label was imprecise: the implementation selects queries by **more than one relevant judgment**, not by the explicit `multi_document` category. Because every answerable query here has multiple relevant judgments, the historical 61.90%→90.48% development and 57.14%→85.71% secondary values are Complete Evidence Rate@5 over all answerable queries. The metric name is corrected here; historical files remain unchanged. Explicit-category results are shown separately and must not be generalized from their three-query samples.

## Extended metrics

### Table A — Development

| Metric | A baseline | B lightweight R10 | C CE Top-10 | D CE Top-20 | D vs A |
|---|---:|---:|---:|---:|---:|
| Precision@5 | 0.3083 | 0.3167 | 0.3500 | 0.3917 | +0.0833 (+27.03%) |
| Macro Recall@5 | 0.7540 | 0.7778 | 0.8651 | 0.9603 | +0.2063 (+27.37%) |
| Micro Recall@5 | 0.7551 | 0.7755 | 0.8571 | 0.9592 | +0.2041 |
| MRR@5 | 0.9048 | 0.9143 | 1.0000 | 1.0000 | +0.0952 |
| MissRate@5 | 0.2460 | 0.2222 | 0.1349 | 0.0397 | −0.2063 (83.87% reduction) |
| Complete Evidence Rate@5 (21 answerable) | 13/21 = 61.90% | 13/21 = 61.90% | 15/21 = 71.43% | 19/21 = 90.48% | +28.57 pp; +46.15% relative |
| Multi-document Recall@5 (`|G|>1`, n=21) | 0.7540 | 0.7778 | 0.8651 | 0.9603 | +0.2063 (+27.37%) |
| Explicit `multi_document` completeness (n=3) | 2/3 = 66.67% | 2/3 = 66.67% | 2/3 = 66.67% | 3/3 = 100% | +33.33 pp; +50% relative |
| Answerable success | 19/21 = 90.48% | 20/21 = 95.24% | 21/21 = 100% | 21/21 = 100% | +9.52 pp |
| Partial evidence | 6/21 = 28.57% | 7/21 = 33.33% | 6/21 = 28.57% | 2/21 = 9.52% | −19.05 pp |
| Missed relevant pairs / mean missing docs per answerable query | 12 / 0.571 | 11 / 0.524 | 7 / 0.333 | 2 / 0.095 | 10 fewer pairs |

### Table B — Fixed secondary split

| Metric | A baseline | B lightweight R10 | C CE Top-10 | D CE Top-20 | D vs A |
|---|---:|---:|---:|---:|---:|
| Precision@5 | 0.3417 | 0.3500 | 0.4000 | 0.4000 | +0.0583 (+17.07%) |
| Macro Recall@5 | 0.8016 | 0.8254 | 0.9444 | 0.9444 | +0.1429 (+17.82%) |
| Micro Recall@5 | 0.8039 | 0.8235 | 0.9412 | 0.9412 | +0.1373 |
| MRR@5 | 0.9048 | 0.9048 | 0.9762 | 0.9762 | +0.0714 |
| MissRate@5 | 0.1984 | 0.1746 | 0.0556 | 0.0556 | −0.1429 (72% reduction) |
| Complete Evidence Rate@5 (21 answerable) | 12/21 = 57.14% | 13/21 = 61.90% | 18/21 = 85.71% | 18/21 = 85.71% | +28.57 pp; +50% relative |
| Multi-document Recall@5 (`|G|>1`, n=21) | 0.8016 | 0.8254 | 0.9444 | 0.9444 | +0.1429 (+17.82%) |
| Explicit `multi_document` completeness (n=3) | 1/3 = 33.33% | 1/3 = 33.33% | 2/3 = 66.67% | 3/3 = 100% | +66.67 pp; +200% relative |
| Answerable success | 20/21 = 95.24% | 20/21 = 95.24% | 21/21 = 100% | 21/21 = 100% | +4.76 pp |
| Partial evidence | 8/21 = 38.10% | 7/21 = 33.33% | 3/21 = 14.29% | 3/21 = 14.29% | −23.81 pp |
| Missed relevant pairs / mean missing docs per answerable query | 10 / 0.476 | 9 / 0.429 | 3 / 0.143 | 3 / 0.143 | 7 fewer pairs |

For each configuration, complete, partial, and answerable-failure counts sum to 21. Unanswerable queries all return documents; Stage 6 does not interpret those documents as accepted answers. On development, C retrieved an annotated hard negative for 1/3 unanswerable queries; A, B, and D had 0/3. All A–D had 0/3 such exposures on secondary. Across all 24 queries with hard-negative labels, Top-5 exposure was dev A/B/C/D 10/24, 10/24, 8/24, 7/24; secondary 3/24, 3/24, 3/24, 4/24. Unjudged documents are not counted as hard negatives.

## Statistical evidence for the predefined primary comparison D vs A

The protocol uses 10,000 paired eligible-query bootstrap samples, seed `20261213`, percentile intervals. The interval describes sampling variability over these fixed queries; it does not establish a 30% threshold when its lower relative bound is below 30%. Complete Evidence and relevance-count Multi-document Complete Evidence are numerically identical on this benchmark, not independent confirmations.

### Table C — Paired evidence

| Split | Metric | Eligible queries | Observed change | Paired transitions (same→same, fail→success, success→fail, fail→fail) | 95% CI for absolute change | 95% CI for relative change | Exploratory exact McNemar |
|---|---|---:|---:|---|---:|---:|---:|
| Development | Complete Evidence / relevance-count multi-doc complete | 21 | +28.57 pp; +46.15% | 13, 6, 0, 2 | +9.52 to +47.62 pp | +12.50% to +111.11% | p=0.0313 |
| Secondary | Complete Evidence / relevance-count multi-doc complete | 21 | +28.57 pp; +50.00% | 11, 7, 1, 2 | +4.76 to +52.38 pp | +6.67% to +137.50% | p=0.0703 |
| Development | Explicit category completeness | 3 | +33.33 pp; +50.00% | 2, 1, 0, 0 | 0 to +100 pp | 0% to +200% | p=1.000 |
| Secondary | Explicit category completeness | 3 | +66.67 pp; +200.00% | 1, 2, 0, 0 | 0 to +100 pp | 0% to +200% | p=0.500 |
| Development | Multi-document Recall | 21 | +20.63 pp; +27.37% | paired continuous | +7.14 to +36.51 pp | +7.96% to +59.46% | N/A |
| Secondary | Multi-document Recall | 21 | +14.29 pp; +17.82% | paired continuous | +2.38 to +27.78 pp | +2.56% to +40.91% | N/A |

The explicit-category bootstrap had zero-baseline samples: 360/10,000 (3.60%) on development and 2,994/10,000 (29.94%) on secondary. Relative effects in those samples are undefined and omitted from the relative percentile interval, not replaced with zero. The interval is still extremely broad because only three queries qualify.

Leave-one-query-out relative effects for the primary Complete Evidence comparison remained above 30% for every omission: development range +38.46% to +50.00%; secondary +41.67% to +63.64%. This is a sensitivity diagnostic, not an independent confidence interval. Query topics may be correlated, and the fixed secondary set has prior exposure, so neither split supplies pristine independent replication.

## Acceptance interpretation and practical value

Complete retrieval of judged evidence is valuable for Mikoni because a question about a historical decision or a personal fact may require combining multiple notes before generation. It measures retrieval coverage, not whether an LLM uses the evidence correctly or produces a complete, faithful answer. This proxy is distinct from answer correctness and context-token efficiency, neither of which was measured here.

The original v1 P@5 goal (0.20 to 0.26) was impossible: 24 relevant pairs over 110 slots cap P@5 at 0.21818. On v2 secondary, the requested 30% P@5 target is 0.44417, above the 0.425 fixed-label ceiling. Development's ceiling is 0.40833 and its target 0.40083 was possible, but D reached 0.39167 (27.03% P@5 increase). D's Recall increase was 27.37% on development and 17.82% secondary, neither 30%. The revised MissRate goal was achieved as a point estimate by D on both splits (83.87% and 72% reductions); development's historical interval supports at least 30%, while secondary D's historical 18.18%–100% interval supports positive improvement but not a 30% lower bound.

The additional Complete Evidence result reaches 30% as a point estimate on both splits, and all one-query omissions remain above 30%; its paired bootstrap intervals nevertheless extend below 30%. The result is therefore an observed retrospective ≥30% increase with uncertainty, not evidence that the population effect is at least 30%. Explicit-category estimates are particularly fragile at n=3. The Stage 6 analysis examines multiple metrics after results were visible; it is exploratory and does not replace the original D MissRate comparison or revise the academic success rule.

There are only 21 answerable queries per split, sparse failures, synthetic technical queries, correlated topics, model-selection on development, and an imperfectly independent secondary split. Reranking results do not establish production user experience, answer quality, hallucination reduction, business value, or latency. No production configuration satisfies the prior quality/latency combination, and Stage 6 does not change that recommendation.

## Reproducibility and files

The analysis implementation is `benchmarks/advanced_rag_v2/validate_extended_metrics.py`; small synthetic unit fixtures are in `tests/test_advanced_rag_stage6_metrics.py`. Machine-readable summaries are in `benchmarks/advanced_rag_v2/diagnostics/stage6/`. Bootstrap RNG is an explicitly specified 32-bit xorshift stream so the seed and results can be reproduced across runtimes. Historical rankings and judgments remain the source of truth.

