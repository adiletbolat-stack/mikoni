# Advanced RAG Stage 4.1 — Multilingual Cross-Encoder reranking

## Scope and status

This document records the approved Stage 4.1 development-only experiment. Held-out queries remain unauthorized. It does not authorize production integration or instructor-level claims. Stage 4.0's frozen lightweight candidate and all historical results remain intact.

The objective is to determine whether a neural second-stage reranker can achieve at least 30% relative MissRate@5 reduction against the original unchanged development baseline while preserving P@5 and MRR@5 and meeting the approved paired latency tolerances. The Stage 4.0 candidate achieved 9.68% relative MissRate reduction and is the secondary comparator, not a replacement baseline.

## Model identity and resource preflight

- Repository: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- Pinned revision: `1427fd652930e4ba29e8149678df786c240d8825`.
- Architecture: XLM-RoBERTa sequence classification, 12 transformer layers, 384 hidden width, FP32, approximately 0.1B parameters.
- Declared license: Apache-2.0.
- Model card: multilingual mMARCO reranker trained on translated MS MARCO passage-ranking examples. mMARCO includes Russian among its 14 languages (the model page currently tags 15 languages).
- Official sources: <https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825> and <https://huggingface.co/datasets/unicamp-dl/mmarco>.
- Acquired files only: `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `sentencepiece.bpe.model`. No pickle weights, ONNX/OpenVINO files, training code, or remote code.
- Model file size: 470,592,698 bytes; tokenizer/config files bring the selected snapshot to about 493 MB. The full repository is much larger because of alternate exports, which were not downloaded.
- Pre-download C: free space: 9,625,817,088 bytes. Post-download: 9,132,044,288 bytes. HF cache already contained the pinned embedding model; the Cross-Encoder was not previously cached. Windows cache symlink support is unavailable, so files consume their full selected-snapshot size.
- Environment: Python 3.12.4, PyTorch 2.15.0+cpu, Transformers 5.27.0, Sentence Transformers 6.3.0, Hugging Face Hub 2.6.0, safetensors 0.8.0, tokenizers 0.23.3; `pip check` reports no broken requirements. No environment or package changes were made. Scoring uses Transformers directly with `trust_remote_code=False`, local-only loading, safetensors, CPU, eval mode, and `torch.inference_mode()`.

## Reproduced references

Before model scoring, the original baseline and Stage 4.0 frozen lightweight candidate were reproduced in a separate fresh development run. Both ordered development rankings matched their saved references. Baseline metrics remained P@5 0.308333, R@5 0.753968, MRR@5 0.904762, and MissRate@5 0.246032. The frozen lightweight candidate remained P@5 0.316667, R@5 0.777778, MRR@5 0.914286, and MissRate@5 0.222222. The reproduction results have new timestamped files; the frozen artifact was not modified.

## Input construction and execution

The benchmark creates one chunk per document and preserves a title plus chunk content. Each model input is the query paired with `title + "\\n\\n" + content`; no path/heading field exists in this benchmark representation. The model never receives relevance IDs, labels, judgment rationales, or expected answers. Tokenizer behavior is paired XLM-R tokenization with `truncation="longest_first"`, maximum length 512, and batch size 8. The audit counts pre-truncation lengths over the exact baseline top-20 candidate pool. This makes truncation explicit while avoiding duplicate tokenization inside timed inference.

The experimental reranker initializes once per process, accepts a configurable depth and batch size, scores pairs jointly, preserves candidate IDs and metadata, and uses deterministic score/RRF/candidate-ID tie-breaking. Duplicate candidate IDs keep their first occurrence. Empty inputs return an empty ranking. Invalid parameters, malformed/non-finite scores, and model errors raise explicit errors; there is no silent baseline fallback. It returns only the selected candidate depth, matching Stage 4.0's bounded reranking behavior.

## Predefined development grid

| ID | Candidate generation | Ranking | Candidate depth |
|---|---|---|---:|
| A | Original Hybrid Retrieval baseline | Existing baseline reranker | Original |
| B | Same original generator | Frozen Stage 4.0 R10 without identifier bonus | 10 |
| C | Same original generator | Cross-Encoder | 10 |
| D | Same original generator | Cross-Encoder | 20 |
| E10 | Same original generator | Baseline order, clipped to depth | 10 |
| E20 | Same original generator | Baseline order, clipped to depth | 20 |

C vs B is the matched primary neural/lightweight comparison. E10/E20 isolate candidate-depth effects. An optional F is allowed only if preceding quality results justify it: equal-weight reciprocal-rank fusion of the existing rank and Cross-Encoder rank, `1/(60 + rank)` each; no raw-logit probability interpretation or open weight search. No held-out feedback may influence the choice.

## Fixed evaluation protocol

The Stage 4 evaluator and all corpus, judgments, answerability handling, and acceptance definitions stay unchanged. The only scored split is development. Report per-configuration P@5, R@5, MRR@5, MissRate@5, relative MissRate reduction against A, fully successful answerable-query rate, multi-document completeness, answerable-query failure, and unanswerable hard-negative hits. Report paired query counts improved/degraded/unchanged and Top-5 order changes against both A and B.

Use 10,000 paired query bootstrap resamples with seed `20261213` for absolute P/R/MRR changes, absolute MissRate reduction, and relative MissRate reduction, both vs A and vs B. State separately whether an observed point gain is supported beyond sampling uncertainty and whether the 30% target itself is supported. Development intervals are exploratory because the same split guides configuration selection.

Warm latency uses the original baseline and each candidate in alternating order for five paired rounds, same query order and warm CPU model/index. Record cold Cross-Encoder initialization, candidate retrieval, tokenization/inference, reranking overhead, total warm latency, median, P95, and process working set. Pass requires the relevant paired interval upper bound to be within +10% median and +20% P95; fail requires its lower bound to be above the threshold; overlap is inconclusive. These are provisional research tolerances, not production SLOs.

## Results (development only, 2026-12-13)

The original baseline and frozen Stage 4.0 candidate were reproduced before scoring. Development dataset hashes stayed fixed at corpus `b2da458343752ca423551bc18177c190c56eec77ce342ad099a54f2bf511518d` and queries/judgments `025d7cc2c8d6b145ff9b3a9968f5ac4cc4d122a7c6f85ee829123170348a1371`. The original baseline stayed P@5 0.308333, R@5 0.753968, MRR@5 0.904762, MissRate@5 0.246032. The frozen lightweight candidate stayed P@5 0.316667, R@5 0.777778, MRR@5 0.914286, MissRate@5 0.222222 (9.68% point reduction).

| Configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative error reduction | Median / P95 ms | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---|
| A Original baseline | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 163.23 / 262.00 | Reference |
| B Frozen lightweight R10 | 0.316667 | 0.777778 | 0.914286 | 0.222222 | 9.68% | 180.40 / 290.28 | P/MRR pass; latency pass in paired run; quality target missed |
| C Cross-Encoder Top-10 | 0.350000 | 0.865079 | 1.000000 | 0.134921 | 45.16% | 868.47 / 1460.84 | P/MRR pass; latency median and P95 fail |
| D Cross-Encoder Top-20 | 0.391667 | 0.960317 | 1.000000 | 0.039683 | 83.87% | 1638.75 / 2973.20 | P/MRR pass; latency median and P95 fail |
| E10 Corrected depth-only | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 118.76 / 179.74 | P/MRR pass; latency median pass, P95 inconclusive |
| E20 Corrected depth-only | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 124.25 / 216.63 | P/MRR pass; latency median/P95 inconclusive |

**Latency reporting clarification:** the displayed A values (163.23 ms median / 262.00 ms P95) and B values (180.40 / 290.28 ms) are standalone aggregate summaries from different measurement subsets. Their direct ratios (+10.52% median / +10.79% P95) are not the paired estimator used for the guardrail. The retained five-round paired summary for B records median relative change −8.68% and P95 −36.20%, with 95% interval upper bounds +6.09% and +14.44%; under the preregistered +10%/+20% limits both classify as pass. The discrepancy is due to measurement subsets and aggregation, not rounding. Raw individual latency vectors were not saved, so the paired bootstrap cannot be independently recomputed from the result JSON. See the Stage 5 final evaluation for this limitation and the secondary results.

The Cross-Encoder Top-10 relative MissRate reduction 95% paired-bootstrap interval vs A is 0.00%–77.42%, which includes zero and does not establish the 30% target. Top-20's interval is 52.63%–100.00%, so this development sample supports a reduction above 30%. These intervals are exploratory, not independent generalization. Both neural configurations meet the point P@5 and MRR guardrails, but neither meets latency: Top-10 median latency was +423.73% (95% CI +368.67% to +499.43%) and P95 +484.89% (CI +140.51% to +691.42%); Top-20 median was +785.08% (CI +676.56% to +893.08%) and P95 +853.66% (CI +542.88% to +1216.36%). Relative to the lightweight candidate, neural Top-10 added 688 ms median and 1171 ms P95; Top-20 added 1458 ms and 2683 ms.

Cross-Encoder scoring itself took Top-10 median/P95 **671.02/1197.02 ms** and Top-20 **1462.70/2734.11 ms**. Candidate retrieval remained about 176/343 ms and 185/316 ms respectively. Cold model initialization was **15,987 ms**. The measured process working set was 221 MB before model loading, 1.157 GB afterward, and peaked at 2.039 GB; this process-wide reading includes the embedding model and libraries. The 480 baseline top-20 query/document pairs had **zero** truncated inputs; the longest pair was 97 tokens under the 512-token cap.

Top-10 improved recall on 3 answerable queries, degraded none, and changed 23 of 24 Top-5 lists. It promoted previously missed relevant items on ambiguous-standby, ambiguous-token-lifetime, and semantic-failover queries. Top-20 improved 6 answerable queries, degraded none, changed 23 rankings, and promoted relevant items on those three plus exact-readiness-probe, multi-network-diagnostic, and semantic-resolver-expiry. Multi-document completeness rose from 61.90% to 71.43% (Top-10) and 90.48% (Top-20); answerable-query failure fell from 9.52% to 0%. Top-10 produced one unanswerable hard-negative hit (`dev-unanswerable-orbit-schedule`); Top-20 had 0/3. Neither neural run lost a relevant exact/technical Top-5 item; Top-20 promoted a second relevant candidate for `dev-exact-readiness-probe`.

The corrected depth-only controls retained the baseline reranker before clipping to 10/20 candidates; their rankings and quality exactly match A. The initial grid's E rows bypassed the baseline reranker due to a runner wiring error. Those immutable artifacts are preserved but excluded from conclusions; the corrected controls are in `stage4_1_20261213T124543270091Z_corrected_depth_controls_summary.json` and its linked result files.

No configuration satisfies the complete target, quality, latency, and reproducibility criteria. No candidate was selected or frozen. Cross-Encoder Top-20 is the development quality leader, not a production recommendation. The equal-weight hybrid was not run because it would retain the same costly model inference and cannot address the measured latency failure; no evidence justifies further blending in this bounded Stage 4.1.

Main artifacts: grid summary `benchmarks/advanced_rag_v2/results/stage4_1_20261213T123023514650Z_summary.json`; corrected controls summary `benchmarks/advanced_rag_v2/results/stage4_1_20261213T124543270091Z_corrected_depth_controls_summary.json`; per-configuration rankings and raw paired timings are stored in the linked unique result JSON files. The main-grid runner identity recorded at execution is `EFAB45C09A8088DF3FE0BA67BA8A8F8CE6CF76DA9D1F4F6E6575E5955717758E`; after that run, only the depth-only control branch was corrected, and its separate run records the current runner identity `0BE64D4C95CDB3F8DF92462CD99F0F30500B7A8C7AFFD19E14BCA69073273DC3`. The Cross-Encoder component identity is `0144C0A236717434FA90CE6FE56C50A509E73DBBF3067486749453882F5BECB5`. C/D scoring logic was unchanged by the control correction. The original Stage 4.0 frozen configuration and historical artifacts are unchanged. The development-only loader skipped held-out record objects before decoding them; no held-out query entered retrieval or model scoring, and none was executed or used for tuning.

## Current limitations

The development split is small and synthetic. Held-out has historical query edits and harness-validation exposure; it must be presented only as a fixed secondary evaluation set if later explicitly authorized, not as a pristine independent test. The engineering criterion has not been confirmed by the instructor. CPU performance is hardware-specific and requires observed measurements; no quality or latency result is assumed in advance.
