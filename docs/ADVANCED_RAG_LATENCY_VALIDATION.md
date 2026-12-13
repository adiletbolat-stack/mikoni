# Stage 6 — Latency Reproducibility Audit

## Historical evidence

The Stage 4.1/5 reports contain latency point summaries and paired confidence-interval summaries, but the individual per-query, per-round timing vectors needed to independently recompute the paired bootstrap are not present in the retained machine-readable result summaries. Stage 5 states this limitation explicitly. The older aggregate medians and P95s must not be used to reconstruct synthetic raw observations.

The frozen historical guardrails remain median warm latency increase ≤10% and P95 increase ≤20%. Historical Stage 5 classification was B median pass/P95 inconclusive, C and D fail both latency limits. This audit does not alter those decisions.

## Table F — Historical latency summary

| Configuration | Secondary median / P95 (ms) | Paired median / P95 effect | Paired 95% CI evidence | Historical classification |
|---|---:|---|---|---|
| A original baseline | 103.62 / 125.00* | Reference | N/A | Reference |
| B lightweight R10 | 104.56 / 136.95 | +0.91% / +9.56% | Median −4.52% to +5.05%; P95 −6.07% to +79.32% | Median pass; P95 inconclusive |
| C Cross-Encoder Top-10 | 494.70 / 626.08 | +388.66% / +393.00% | Median +368.47% to +400.00%; P95 +309.67% to +465.43% | Fail both |
| D Cross-Encoder Top-20 | 847.43 / 1015.03 | +706.08% / +714.38% | Median +680.48% to +745.46%; P95 +635.16% to +851.29% | Fail both |

`*` The displayed A secondary numbers are derived from the B paired baseline summary and are not a separate raw baseline run. Each candidate used its own contemporaneous baseline rounds. These figures are historical summaries, not Stage 6 measurements.

## Lightweight R10 discrepancy

The development aggregate display shows A 163.23/262.00 ms and B 180.40/290.28 ms, whose unpaired ratios are +10.52% median and +10.79% P95. They are summaries from different measurement subsets. The retained paired protocol compares same-query observations in five alternating warm rounds. Its recorded B paired effects are median −8.68% and P95 −36.20%; the interval upper bounds are +6.09% median and +14.44% P95, inside the original +10%/+20% guardrails. Thus the displayed ratio and paired classification use different estimators/samples; they cannot be reconciled by rounding. This was a reporting clarity issue, not a reason to change thresholds.

The report now makes the paired/unpaired distinction explicit. Because raw timing vectors were not retained, the old paired result cannot be independently reconstructed from per-query observations.

## Optional reproducibility rerun

A timing-only development rerun would be justified to preserve raw observations and audit the historic estimator. The `.venv-stage3-verify` launcher initially failed because its base Python 3.12.4 path was missing. Python 3.12.4 was restored to the previously authorized per-user AppData path (without adding PATH entries or changing shared dependencies); the pinned model snapshot is present and has the expected revision. The resource preflight then found only **689,516 KiB available physical memory** on an 8-logical-CPU machine, while the prior Stage 5 process reached a **2,042,167,296-byte** working-set peak during the same model/index workload. Available memory was below the previously observed run peak, so the optional repeated model run was stopped before model loading to avoid exhausting host memory. Free disk was 8,603,918,336 bytes, and the required packages were already present. This is a resource blocker, not a Python or dependency blocker.

Consequently Stage 6 has no new raw latency observations and no new guardrail classification. No latency file is fabricated. If a future rerun is performed after resource headroom is restored, its protocol should be fixed before measurement: keep A–D unchanged; use the 24 development queries; perform one full warm-up pass per configuration followed by five paired rounds per candidate; alternate A/candidate order by round; preserve each query/config/round/order and per-stage timing; and bootstrap paired rounds and query IDs hierarchically so repeated timings are not treated as independent queries. Keep median/P95 thresholds unchanged. These are proposed settings only; no execution is claimed.

## Conclusion

Previous guardrail classifications can be reported from preserved paired summaries, but not independently recomputed from raw data. The Lightweight R10 discrepancy is explained by unpaired aggregate displays versus the paired estimator. Cross-Encoder C/D historical failures are large and their paired interval lower bounds are far beyond the limits. The Stage 5 production recommendation remains unchanged: no evaluated configuration is ready for immediate production integration. The additional timing run is useful for reproducibility but is not needed to reverse the current recommendation.

