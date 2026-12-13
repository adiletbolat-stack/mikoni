# Advanced RAG Stage 4 Experiment Log

## Status

The user approved the development-only protocol and bounded grid on 2026-12-13. Python 3.12.4 runs in its authorized execution context; the existing environment was reused without interpreter, dependency, or system-wide changes. The bounded development grid completed. The best observed quality candidate is frozen for research repeatability, but the 30% primary target was not met and final P95 performance is inconclusive. No held-out run has occurred.

## Pre-approval diagnostics (not optimization experiments)

| Activity | Scope and method | Result | Interpretation |
|---|---|---|---|
| Development baseline reproduction | Existing baseline config and 24 development queries; unique output artifact | P@5 0.308333, R@5 0.753968, MRR@5 0.904762; exactly matches Stage 3.2 metrics and rankings | Verification only; no new retrieval behavior |
| Candidate-pool/oracle analysis | Fixed baseline candidate lists, then label-based ideal-oracle ranking; channel-depth limits 5/10/15/20/30/55 | See `docs/ADVANCED_RAG_RANKING_ANALYSIS.md` and `benchmarks/advanced_rag_v2/diagnostics/stage4_preapproval_candidate_pool.json` | Upper bounds only; no experimental scorer was evaluated |
| Baseline latency preflight | 5 warm development rounds (24 queries each), local CPU/model | Aggregate median 165.22 ms, P95 336.14 ms; round P95 188.87–388.08 ms | No robust absolute SLO; paired candidate latency not measured |

## Pre-registered optimization grid

Before any optimization run, the approved grid was recorded in `docs/ADVANCED_RAG_STAGE4_PROTOCOL.md`: C0 control; D10/D20 candidate-depth controls; F10K20 and F20V12 fusion sensitivities; R10/R20 deterministic reranking; two R10 feature ablations; query-expansion-only, cosine-filter-only, and exact `stage4_candidate.json`; and at most one conditional combination. No depth-55 setting, broad search, held-out data, or Cross-Encoder was included. The deterministic scorer and coefficients were fixed in code and tests before R10. The primary grid created a new result JSON per configuration plus summary `stage4_20261213T112441001756Z_grid_summary.json`.

## Verification note

The existing `.venv-stage3-verify` used Python 3.12.4 and pip 24.0 without package installation. Final verification: full suite **199 passed, 1 skipped in 30.75s**; focused Stage 4 suite **11 passed**; v1 fingerprint test **1 passed, 20 deselected**; dataset authoring check passed; `pip check` found no broken requirements; all 64 benchmark JSON files parsed; frozen hashes matched; and `git diff --check` passed. Dataset hashes remain unchanged. The runner used the pinned local embedding snapshot, CPU PyTorch with four threads, temporary SQLite, and ephemeral Chroma. No Cross-Encoder was cached or downloaded. Held-out was not used. Every experiment result path is new and exclusive.

## Optimization run inventory

Primary grid: `stage4_20261213T112441001756Z_*` (12 configurations and summary). Repeated reranker timing grid: `stage4_20261213T113451315479Z_*` (C0 plus four reranker variants and summary). Final selected-candidate confirmation: `stage4_20261213T114015485292Z_*` (C0, selected candidate, and summary). All are development artifacts; no held-out result exists.

| Experiment | P@5 | R@5 | MRR@5 | MissRate@5 | Relative error reduction | Median / P95 ms | Added rerank median / P95 ms | Guardrails and decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| C0 control | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0.00% | 111.07 / 159.98 | 0 / 0 | Baseline reproduced exactly |
| D10 depth-only | 0.300000 | 0.722222 | 0.873016 | 0.277778 | -12.90% | 98.59 / 149.55 | 0 / 0 | P/MRR fail; latency pass; reject |
| D20 depth-only | 0.300000 | 0.730159 | 0.904762 | 0.269841 | -9.68% | 110.46 / 161.07 | 0 / 0 | P fail; MRR pass; latency inconclusive; reject |
| F10K20 | 0.300000 | 0.738095 | 0.837302 | 0.261905 | -6.45% | 99.23 / 126.93 | 0 / 0 | P/MRR fail; latency pass; reject |
| F20V12 | 0.291667 | 0.714286 | 0.904762 | 0.285714 | -16.13% | 111.59 / 148.03 | 0 / 0 | P fail; MRR pass; latency inconclusive; reject |
| R10 deterministic | 0.316667 | 0.777778 | 0.890476 | 0.222222 | 9.68% | 111.31 / 135.64 | 1.17 / 2.48 | MRR fail; reject |
| R20 deterministic | 0.308333 | 0.753968 | 0.880952 | 0.246032 | 0.00% | 113.10 / 152.73 | 2.47 / 3.59 | MRR fail; reject |
| R10 no title/heading | 0.316667 | 0.777778 | 0.890476 | 0.222222 | 9.68% | 113.40 / 164.70 | 1.53 / 2.92 | MRR fail; reject |
| R10 no identifier | 0.316667 | 0.777778 | 0.914286 | 0.222222 | 9.68% | 110.44 / 142.73* | 1.75 / 3.39 | P/MRR pass; final P95 inconclusive; best observed trade-off, frozen for research |
| QE query expansion | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0.00% | 111.28 / 165.98 | 0 / 0 | P/MRR pass; no quality change; latency inconclusive |
| CF cosine filter | 0.300000 | 0.730159 | 0.904762 | 0.269841 | -9.68% | 117.58 / 171.23 | 0 / 0 | P fail; reject |
| QE+CF Stage 2 candidate | 0.300000 | 0.730159 | 0.904762 | 0.269841 | -9.68% | 114.01 / 154.57 | 0 / 0 | P fail; reject |

*The selected candidate was repeated. Its final confirmation measured 223.07 / 343.75 ms; paired median increase was -5.51% (95% CI -16.15% to +3.38%, median gate pass), while paired P95 increase was -7.73% (95% CI -37.96% to +23.24%, P95 gate inconclusive). An intermediate repeat had still higher paired latency. The favorable initial latency point estimate is not a confirmed P95 pass. Added Stage 4 feature scoring on the final repeat was median 1.75 ms, P95 3.39 ms.

## Findings and selection

The best observed quality configuration is R10 without the technical-identifier bonus. It raised retrieved relevant pairs from 37/49 to 38/49, moved one relevant document into Top-5 for an ambiguous development query, retained P@5 and MRR@5 guardrails, and reduced answerable-query failure rate from 9.52% to 4.76%. Multi-document completeness stayed at 61.90%; unanswerable hard-negative hits stayed at 0/3. MissRate reduction is 9.68%, leaving MissRate 0.222222 versus the required point target 0.172222. The paired query bootstrap 95% CI for relative reduction is 0.00% to 27.91%; it does not establish a positive effect above zero or the 30% threshold.

The full R10 scorer and title/heading ablation had the same P/R/Miss values but failed the MRR guardrail. Removing the exact-identifier feature restored MRR and preserved the quality gain, so that feature was excluded from the frozen candidate. Depth limits, RRF sensitivities, cosine filtering, and the combined Stage 2 candidate did not meet the P@5 guardrail or worsened MissRate. Query expansion alone reproduced baseline metrics. Since no Stage 2 candidate both improved MissRate and passed quality guardrails, the pre-registered combination was skipped.

The frozen configuration is `benchmarks/advanced_rag_v2/configs/stage4_frozen_development_candidate.json`. It records exact settings, dataset/config/result hashes, implementation identity, and the unmet target/inconclusive P95 status. It is a development research candidate, not a production recommendation or a claim that all acceptance criteria passed.

## Statistical and methodological notes

Quality intervals use paired query bootstrap, 10,000 resamples, seed `20261213`; development intervals are exploratory because this split also drives selection. The selected quality metrics and ordered Top-5 lists reproduced on the follow-up run. The final paired P95 interval overlapped the approved +20% boundary, so performance remains inconclusive. No held-out query-level data or Cross-Encoder was used.

## Pre-acquisition proposal: multilingual Cross-Encoder (superseded by Stage 4.1 execution below)

Because the fixed lightweight grid did not reach its target, the next research candidate is `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, pinned to repository revision `1427fd652930e4ba29e8149678df786c240d8825`. The model card describes a multilingual MiniLM reranker trained on mMARCO translated to 14 languages; Russian is included in mMARCO. The model repository declares Apache-2.0. Sources: <https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1> and <https://huggingface.co/datasets/unicamp-dl/mmarco>.

The selected `model.safetensors` file is 471 MB; tokenizer and config files bring a selective snapshot to roughly 500 MB, while the complete repository is 4.15 GB because it also contains alternate ONNX/OpenVINO artifacts. Reserve at least 1 GB for the selected snapshot plus cache/temp overhead. The prior disk probes disagreed, so recheck free space before any authorized download. The model has about 0.1B parameters; FP32 weights alone account for roughly 471 MB. For CPU inference, the benchmark should score exactly the same top-10 development candidates per query as the frozen lightweight candidate, batch pairs, cap sequence length at 512, and record cold load, warm per-query median/P95, peak process memory, and the existing paired quality metrics. A defensible latency estimate cannot be made from the model card or parameter count alone; expect materially more CPU work than the current 1.75 ms deterministic feature scorer and gate on measurements against the approved latency tolerances. Additional complexity includes adding/pinning `transformers`/`sentence-transformers` and tokenizer dependencies, offline snapshot management, model-loading lifecycle, CPU batching/thread tuning, and reproducibility metadata. At the time this proposal was written, separate acquisition authorization was still pending; the user subsequently authorized the bounded Stage 4.1 download and evaluation recorded below.

## Stage 4.1 execution update (2026-12-13)

The user authorized acquisition of `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` revision `1427fd652930e4ba29e8149678df786c240d8825` for development-only CPU evaluation and explicitly withheld held-out authorization. The six required safetensors/tokenizer/config files were downloaded to the existing HF cache; weights are 470,592,698 bytes and the selected snapshot is about 493 MB. No dependency was changed. Model initialization and a local synthetic inference smoke test passed with remote code disabled.

The Phase A reproduction exactly matched original baseline and frozen lightweight Top-5 rankings. The first Stage 4.1 runner attempt was rejected by automatic review because it materialized both splits through the general benchmark loader before filtering. The runner was changed to decode only development records; it verifies 55 development documents and 24 development queries, and the auto-review then allowed the run. A later result-shape mismatch was fixed by comparing only the evaluator's persisted Top-5 lists while keeping the candidate pool separately for reranking.

The Stage 4.1 grid summary is `stage4_1_20261213T123023514650Z_summary.json`. Development baseline was P/R/MRR/Miss 0.308333/0.753968/0.904762/0.246032. Frozen lightweight R10-no-identifier was 0.316667/0.777778/0.914286/0.222222 (9.68% reduction). Cross-Encoder Top-10 achieved 0.350000/0.865079/1.000000/0.134921 (45.16% reduction); Top-20 achieved 0.391667/0.960317/1.000000/0.039683 (83.87%). Top-20's paired relative-reduction 95% bootstrap interval was 52.63%–100.00%; Top-10's was 0%–77.42%. Both meet point P@5/MRR guardrails and exceed the target on point estimate, but latency fails decisively: Top-10 median/P95 increased 423.73%/484.89%; Top-20 increased 785.08%/853.66%. No configuration met all acceptance criteria, and no configuration was selected or frozen.

Top-10 model inference median/P95 was 671.02/1197.02 ms/query; Top-20 was 1462.70/2734.11 ms/query. Cold initialization took 15.99 seconds. Process working set was about 221 MB before model load, 1.157 GB after, and peaked at 2.039 GB. Of 480 baseline top-20 query/document pairs, zero exceeded 512 tokens (maximum untruncated length 97). Top-10 improved recall on 3 queries, Top-20 on 6, and neither degraded answerable-query recall. Top-10 introduced one unanswerable hard-negative hit; Top-20 had none. See `docs/ADVANCED_RAG_CROSS_ENCODER_EXPERIMENT.md` for paired intervals, query-level analysis, latency classifications, and artifact links.

The first run's E depth-only rows bypassed the baseline reranker, so they are retained as historical artifacts but excluded from interpretation. A corrected standalone control run retained the baseline reranker and clipped to depth 10/20; both reproduced baseline Top-5 metrics exactly. Its summary is `stage4_1_20261213T124543270091Z_corrected_depth_controls_summary.json`. No held-out query objects were decoded for scoring, executed, or used for tuning. No Benchmark v3, production integration, shared dependency change, or historical-artifact overwrite occurred.
