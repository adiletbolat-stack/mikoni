# Advanced RAG v2 — Stage 3.2 Metric Reassessment

## Current definitions

The v2 evaluator reports Precision@5 using five slots for every query,
including unanswerable queries, and reports macro Recall@5 and MRR@5 over
answerable queries only. The definitions are explicit and consistent with the
fixed benchmark. They should remain unchanged when comparing to archived
results.

| Split | P@5 baseline | P@5 ceiling | Maximum relative P@5 gain | R@5 baseline | Maximum relative R@5 gain | MRR@5 baseline | Maximum relative MRR gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 0.308333 | 0.408333 | 32.43% | 0.753968 | 32.63% | 0.904762 | 10.53% |
| Held-out evaluation | 0.341667 | 0.425000 | 24.39% | 0.801587 | 24.75% | 0.904762 | 10.53% |

The held-out P@5 ceiling follows from 51 judged relevant pairs over 24 x 5
slots; the development ceiling follows from 49 pairs. P@5 moves in increments
of 1/120 on either split. A 30% relative P@5 increase on held-out requires
0.444167, above the 0.425 ceiling. A 30% relative Recall@5 increase requires
1.042063, also above its maximum of 1. MRR@5 has only 10.53% relative
headroom. The original 30% held-out P@5 acceptance target is therefore
mathematically impossible on this fixed benchmark.

Development data has 32.43% relative P@5 headroom, so the target is not
impossible on development alone. It would require nearly every available
relevant slot and would not resolve held-out acceptance.

## Candidate primary metric for a revised assignment

**Recommendation for approval:** if the assignment owner accepts a changed
acceptance definition, use relative reduction in answerable-query MissRate@5
as a provisional primary objective, with P@5 reported as a precision guardrail
and MRR@5 reported as a ranking diagnostic. Define MissRate@5 as
`1 - macro Recall@5` using the existing answerable-query denominator. This
keeps the underlying Recall@5 definition intact while expressing improvement
as fewer missed relevant items.

On the fixed aggregate baselines, a 30% relative reduction in MissRate@5 would
require development Recall@5 of at least 0.827778 and held-out Recall@5 of at
least 0.861111. Both lie below 1, so the threshold is mathematically feasible.
This is a feasibility statement only; it does not imply that the target will
be achieved or accepted. The user or instructor must approve this replacement
before it becomes the Stage 4 acceptance criterion. Until then, the official
target remains the original P@5 objective, marked infeasible for held-out v2.

The recommendation reflects the development error evidence: 11 of 12 missed
relevant documents were already returned below rank five, while the existing
MRR is already close to its ceiling. Improving relevant-item coverage and
measuring the reduction in misses is more aligned with those errors than
optimizing MRR alone. Precision remains necessary because it penalizes
irrelevant items in the fixed five-slot result.

## Other metrics considered

- **Answerable-query failure rate:** development has 2 fully failed queries
  among 21 answerable queries (9.52%). It is easy to interpret but discards
  partial misses, so it should remain a guardrail or diagnostic.
- **Complete-query rate:** development completes 13 of 21 answerable queries
  (61.90%). This is useful for multi-document use cases, but a held-out
  query-level baseline has not been inspected for this reassessment. Its
  acceptance value would need explicit approval and a pre-registered rule.
- **Unanswerable false-positive / abstention rate:** not currently measurable.
  The three development unanswerable queries all return candidates, but the
  benchmark has no decision threshold or accepted-context rule. Define and
  label abstention behavior before using this metric.
- **nDCG@5:** binary relevance labels provide no graded gain information, so
  nDCG adds limited information beyond Recall@5 and MRR@5 here. It may be
  reconsidered if graded labels are authored independently.
- **Latency:** the evaluator captures a single-run per-query time but does not
  define a production load, warm/cold protocol, or latency SLO. Treat it as
  descriptive until that protocol exists.
- **Context-token efficiency:** not captured in saved baseline results and
  therefore not measurable without adding a separately versioned diagnostic.

No metric definitions, relevance labels, datasets, or acceptance targets were
changed in Stage 3.2. Stage 4 should remain paused until the owner confirms the
primary metric and guardrails.
