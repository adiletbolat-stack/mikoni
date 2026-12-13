# Mikoni Advanced RAG — Final Evaluation (Stage 5)

**Status:** completed on 2026-12-13. The authorized fixed secondary evaluation was run for configurations A–D. No tuning, model selection, dataset changes, or production integration occurred.

## Scope and method

Stage 5 asks whether the quality improvements measured during development transfer to the existing fixed secondary evaluation split. That split has a documented history of query-text edits and harness verification. It is therefore described here only as the **fixed secondary evaluation set**; these results do not establish independent generalization.

The split contains 57 synthetic documents and 24 queries (21 answerable, 3 unanswerable, 51 relevant query-document pairs). Its SHA-256 values are corpus `b2da458343752ca423551bc18177c190c56eec77ce342ad099a54f2bf511518d` and query/judgment file `025d7cc2c8d6b145ff9b3a9968f5ac4cc4d122a7c6f85ee829123170348a1371`. The runner decoded only records whose top-level split was `heldout_evaluation`; both SQLite and Chroma were temporary, isolated stores. Historical data, judgments, and result artifacts were left intact.

Configuration A is the original Benchmark v2 baseline. B is the frozen `stage4-r10-no-identifier-v1`. C and D were separately frozen before execution as Top-10 and Top-20 Cross-Encoder configurations. Both use local `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, revision `1427fd652930e4ba29e8149678df786c240d8825`, CPU, batch size 8, max length 512, longest-side truncation, the Stage 4.1 input construction, finite raw logits, and the existing deterministic tie break. The model was not downloaded or changed during this stage.

The primary research comparison was predeclared as D versus A. The primary metric is answerable-query macro `MissRate@5 = 1 − Recall@5`; the point target is a 30% relative reduction. Precision@5 and MRR@5 must not fall below baseline. Latency limits remain +10% median and +20% P95; a pass requires the upper paired 95% interval within the limit, a fail requires the lower interval above it, and overlap is inconclusive. Five alternating paired warm rounds used the same query order. Quality effects use 10,000 paired query-bootstrap resamples, seed `20261213`.

## Frozen configurations and identity

| ID | Configuration | Role | SHA-256 |
|---|---|---|---|
| A | `configs/baseline.json` | Original baseline | `11BFFD9B3F32ED4AE12EBE9E182B29AA0AB37931A2DF57377BFD1A1EB1A7B697` |
| B | `configs/stage4_frozen_development_candidate.json` | Frozen lightweight R10, `stage4-r10-no-identifier-v1` | `F90CA699CCEC67DE1BD7822524A64A1461922ADD01B5574A9A606DB680C6A8F6` |
| C | `configs/stage5_frozen_cross_encoder_top10.json` | Cross-Encoder Top-10 | `C7E3672796A501DAD0C1599C43535ADF781ECEE3BBEF7C733DB583FCB52C0138` |
| D | `configs/stage5_frozen_cross_encoder_top20.json` | **Predefined primary comparison** | `304EC9A2434058CF6D459576B97FF370CB147491EA07EB61ABDC3EBD79E6164A` |

The artifact also records implementation file hashes, the local model file hashes, and the exact dataset hashes. The Stage 5 summary is [`stage5_secondary_20261213T131136638449Z_summary.json`](../benchmarks/advanced_rag_v2/results/stage5_secondary_20261213T131136638449Z_summary.json), SHA-256 `985D61A3F6911C89226C199BFAACE1EF992F1322A7B54B67A96FD80BADA3B4E9`.

## Development results

These are the previously completed Stage 4.1 development results (24 queries). Latency values are the saved Stage 4.1 point summaries. “Guardrails” in this table includes P@5/MRR point checks and the paired latency gate.

| Configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative error reduction | Median latency (ms) | P95 latency (ms) | Quality target | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| A Original baseline | 0.308333 | 0.753968 | 0.904762 | 0.246032 | 0% | 163.23 | 262.00 | Reference | Reference |
| B Frozen lightweight R10 | 0.316667 | 0.777778 | 0.914286 | 0.222222 | 9.68% | 180.40 | 290.28 | No | P/MRR pass; paired median pass; P95 pass in Stage 4.1 paired analysis |
| C Cross-Encoder Top-10 | 0.350000 | 0.865079 | 1.000000 | 0.134921 | 45.16% | 868.47 | 1460.84 | Yes, point estimate | P/MRR pass; latency fail |
| D Cross-Encoder Top-20 | 0.391667 | 0.960317 | 1.000000 | 0.039683 | 83.87% | 1638.75 | 2973.20 | Yes, point and bootstrap CI | P/MRR pass; latency fail |

For development, the relative MissRate reduction 95% interval was 0.00%–77.42% for C and 52.63%–100.00% for D. These are development estimates, not independent evidence. C's interval includes zero and 30%; D's lower bound exceeds 30%. Both Cross-Encoder latency confidence intervals were far above the limits. The complete historical Stage 4.1 details and corrected depth-only controls remain in [`ADVANCED_RAG_CROSS_ENCODER_EXPERIMENT.md`](ADVANCED_RAG_CROSS_ENCODER_EXPERIMENT.md).

## Fixed secondary evaluation results

The historical baseline was reproduced exactly: all four preserved baseline artifacts agree on the ordered Top-5 rankings, and exact metrics are P@5 0.3416667, R@5 0.8015873, MRR@5 0.9047619, and MissRate@5 0.1984127. The original 30% Precision target would require P@5 0.4441667, above this split's fixed-label ceiling of 0.425. Under the revised MissRate target, the required MissRate is at most 0.1388889 (Recall at least 0.8611111).

| Configuration | P@5 | R@5 | MRR@5 | MissRate@5 | Relative error reduction | Median latency (ms) | P95 latency (ms) | Quality target | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| A Original baseline | 0.341667 | 0.801587 | 0.904762 | 0.198413 | 0% | 103.62* | 125.00* | Reference | Reference |
| B Frozen lightweight R10 | 0.350000 | 0.825397 | 0.904762 | 0.174603 | 12.00% | 104.56 | 136.95 | No | P/MRR pass; median pass; P95 inconclusive |
| C Cross-Encoder Top-10 | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72.00% | 494.70 | 626.08 | Yes, point estimate | P/MRR pass; median/P95 fail |
| D Cross-Encoder Top-20 | 0.400000 | 0.944444 | 0.976190 | 0.055556 | 72.00% | 847.43 | 1015.03 | Yes, point estimate | P/MRR pass; median/P95 fail |

\* A's displayed latency is the baseline side of the B paired comparison, calculated from B's saved paired deltas; each candidate's latency comparison used its own contemporaneous baseline rounds. The raw timing vectors were not persisted, so these values are approximate reconstructions from the preserved aggregates, not an independent baseline SLO measurement.

Both C and D exceed the point MissRate target and preserve the P@5/MRR point guardrails. The predeclared primary comparison D has a 95% relative-reduction interval of **18.18%–100%**: it supports a positive MissRate effect, but does not establish with 95% confidence that the effect reaches 30%. C's comparative interval is **35.29%–100%**, whose lower bound exceeds 30%; C is secondary and does not replace the predeclared primary comparison. MRR effect intervals for both Cross-Encoder configs include zero, so the observed MRR increase is not statistically conclusive. B's relative-reduction interval is 0%–40%, which includes no effect and misses the point target.

Bootstrap intervals for candidate-minus-baseline effects:

| Configuration | ΔP@5 95% CI | ΔR@5 95% CI | ΔMRR@5 95% CI | Absolute MissRate reduction 95% CI | Relative reduction 95% CI |
|---|---:|---:|---:|---:|---:|
| B | 0.0000 to 0.0250 | 0.0000 to 0.0750 | 0 to 0 | 0.0000 to 0.0750 | 0% to 40.00% |
| C | 0.0167 to 0.1083 | 0.0455 to 0.2652 | −0.0435 to 0.2045 | 0.0455 to 0.2652 | 35.29% to 100% |
| D (primary) | 0.0167 to 0.1083 | 0.0217 to 0.2778 | −0.0435 to 0.2045 | 0.0217 to 0.2778 | 18.18% to 100% |

Observed answerable-query counts improved/degraded/unchanged were B **1/0/20**, C **6/0/15**, and D **7/1/13**. Every Cross-Encoder Top-5 ranking changed; B changed four. Complete answerable-query rate and multi-document completeness were A 57.14%, B 61.90%, C/D 85.71%. Answerable-query failure was 4.76% for A/B and 0% for C/D. Across the three unanswerable queries, none of A–D returned an annotated hard negative; all returned some document, and the system has no abstention behavior.

The shared original candidate pool covered **50/51 relevant pairs** and contained all relevant evidence for **20/21 answerable queries**. Thus one relevant item could not be recovered by reranking. C and D had identical aggregate quality; Top-20 added no observed recall or precision over Top-10 in this secondary split while taking substantially more time.

## Performance and resource use

The warm median/P95 increases versus each configuration's paired baseline were B **+0.91% / +9.56%**, C **+388.66% / +393.00%**, and D **+706.08% / +714.38%**. B's paired 95% relative-increase intervals were median −4.52% to +5.05% and P95 −6.07% to +79.32%; median passes while P95 is inconclusive. C's intervals were median +368.47% to +400.00% and P95 +309.67% to +465.43%; D's were median +680.48% to +745.46% and P95 +635.16% to +851.29%. Both neural configurations decisively fail both latency limits.

Median/P95 additional reranking time was 1.78/2.72 ms for B, 388.56/500.66 ms for C, and 739.53/886.58 ms for D. Model inference accounts for nearly all of C/D reranking time. Cold Cross-Encoder initialization was 11.17 seconds in this run. The process working set was 220 MB before and 1.156 GB after model load, with a 2.042 GB peak; these are process-wide figures, not model-only allocation. The secondary index setup, embedding and vector indexing took 3.87 seconds total (embedding 1.34 seconds, vector upsert 0.08 seconds). All 480 potential baseline top-20 query/document pairs fit under the 512-token cap (maximum 97 tokens).

## Resolving the Stage 4.1 lightweight latency discrepancy

The displayed Stage 4.1 medians 163.23 ms (A) and 180.40 ms (B) produce an unpaired ratio of **+10.52%**; the displayed P95 values 262.00 and 290.28 ms produce **+10.79%**. Those values came from separate aggregate summaries and are not the paired observations used for guardrail acceptance. In the retained Stage 4.1 paired summary, B's recorded point estimates were median **−8.68%** and P95 **−36.20%** versus the paired baseline sample. Its paired 95% interval upper bounds were **+6.09%** median and **+14.44%** P95, both within the unchanged +10%/+20% limits, so the recorded paired classification is pass/pass.

The difference is explained by **different measurement subsets and aggregation** (unpaired displayed summaries versus five paired rounds with same-query hierarchical resampling), not rounding. It is a reporting clarity issue: the table juxtaposed measurements that readers could reasonably divide directly. The Stage 4.1 result JSON preserves the point estimates and interval but not the individual latency vectors, so the paired bootstrap cannot now be independently recomputed from raw observations. No thresholds were changed.

## Research interpretation

1. The original v1 request sought a 30% Precision@5 gain from 0.20 to 0.26. There were only 24 relevant pairs across 22 queries and 110 fixed precision slots, so the ceiling was 0.21818. On the v2 fixed secondary set, the 30% target is also impossible: 0.341667 × 1.30 = 0.444167, above its 0.425 ceiling. This impossibility is split-specific; the v2 development Precision target was mathematically possible, though not reached by the strongest Cross-Encoder result.
2. MissRate was proposed because answerable-query recall error leaves headroom when Precision is constrained by a fixed five-slot denominator and a small set of labels. MissRate reduction is not the same as a Precision increase or a relative Recall increase.
3. Candidate-pool analysis showed ranking, rather than candidate generation alone, was the main observed development bottleneck. Secondary coverage reached 50/51 relevant pairs. The lightweight lexical-feature reranker moved only one answerable query to higher recall; the learned multilingual scorer reordered semantic candidates more effectively.
4. On the fixed secondary set, the Cross-Encoder point improvement transferred: C and D both reduce MissRate by 72%, raise P@5 by 0.05833 and Recall by 0.14286, and have no answerable-query failures. The predefined primary D comparison shows positive effect beyond zero under its paired bootstrap, but the lower confidence bound is below 30%; therefore the 30% target is achieved as a point estimate, not established at the 95% confidence level.
5. C and D satisfy observed P@5/MRR quality guardrails and the target point estimate, but fail both latency guardrails by large margins. D adds cost over C without observed quality gain in this split. No configuration is suitable for immediate production integration. The research demonstrates a quality–compute trade-off; that is a substantive research result, not a failed study.

These findings are limited by the small synthetic benchmark, three unanswerable queries, shared topical structure, CPU-specific latency, and the fixed secondary split's prior exposure. Bootstrap intervals describe resampling uncertainty conditional on these queries; they do not repair independence limitations or establish broad deployment behavior. Instructor acceptance of the revised MissRate criterion remains unconfirmed.

## Stage 6 — extended metric validation and academic audit

The Stage 6 audit recalculated evidence completeness from the frozen query rankings rather than changing the evaluator or rerunning retrieval. The old `multi_document_completeness` label selected answerable queries with more than one relevant document; in v2 that is all 21 answerable queries per split. The reported 61.90%→90.48% development and 57.14%→85.71% secondary results therefore mean Complete Evidence Rate@5 over all answerable queries. The separate category-tagged `multi_document` subset has only three queries per split.

| Split | D vs A Complete Evidence | Relative change | Paired relative 95% CI | Binary transitions: gain/loss | Leave-one-query-out relative range |
|---|---|---:|---:|---:|---:|
| Development | 13/21 → 19/21 | +46.15% | +12.50% to +111.11% | 6 / 0 | +38.46% to +50.00% |
| Fixed secondary | 12/21 → 18/21 | +50.00% | +6.67% to +137.50% | 7 / 1 | +41.67% to +63.64% |

Both point estimates exceed 30%, and every one-query omission does too. The paired bootstrap intervals nonetheless include relative effects below 30%, so Stage 6 does not establish a ≥30% population effect. The secondary D binary comparison's exploratory exact McNemar p-value is 0.0703; this tests discordant direction, not the 30% threshold. The explicit-category subset reaches 2/3→3/3 on development and 1/3→3/3 on secondary, but n=3 yields very broad intervals and is not a stable confirmation.

No answerable query has more than five relevant labels; the complete-evidence ceiling is 100%. Development D misses two relevant pairs versus A's twelve; secondary D misses three versus ten. All configurations return documents for unanswerable queries, and none retrieves annotated hard negatives for the three unanswerables. There is no rejection mechanism, so false-acceptance and generated-answer hallucination rates cannot be calculated.

The additional completeness assessment is a useful retrospective retrieval proxy: having every judged source available can support answers combining multiple notes, but does not show the generated response used them correctly. It is not independent of recall or the historical multi-document diagnostic on this data. No production user experience, answer quality, context-token cost, or user satisfaction was measured.

The original assignment still asks for Precision@5, whose v1 and fixed-secondary ceilings remain below its 30% target. The revised MissRate target reaches its point criterion on both splits; the development historical CI lower bound is above 30%, while the fixed-secondary D CI (18.18%–100%) is not. The instructor has not confirmed that the revised engineering target satisfies the academic requirement. No grade is inferred.

Stage 6 latency review confirmed that historical paired summaries are available but raw per-query timing vectors are not. The A/B displayed aggregate discrepancy is explained by unpaired summaries versus the paired estimator, without changing the original latency thresholds or pass result. Python 3.12.4 was restored to its previously authorized per-user path and the requested verification suite passed. A new timing-only run was not performed because preflight found 689,516 KiB free memory, below the prior comparable process peak of 2,042,167,296 bytes; the run was stopped before model load. There are no new raw latency observations. Full Stage 6 analysis and limitations are recorded in [`ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md`](ADVANCED_RAG_EXTENDED_METRIC_VALIDATION.md), [`ADVANCED_RAG_ACCEPTANCE_AUDIT.md`](ADVANCED_RAG_ACCEPTANCE_AUDIT.md), and [`ADVANCED_RAG_LATENCY_VALIDATION.md`](ADVANCED_RAG_LATENCY_VALIDATION.md).

### Stage 6 execution verification

The Stage 6 synthetic tests passed (**13 passed**) and the full project suite passed (**224 passed, 1 skipped**). Python syntax compilation passed for benchmarks, tests, and the main application modules. `build_dataset.py --check` confirmed the deterministic benchmark source, `pip check` found no broken requirements, all 67 Advanced RAG JSON files parsed, and corpus/query plus frozen A–D configuration hashes matched their recorded identities. The v1 fingerprint test is included in the passing full suite. `git diff --check` passed; its only output was Git's LF-to-CRLF normalization notices for two edited Markdown files. No retrieval settings, production databases, Voice Loop code, benchmark labels, historical result artifacts, or dependencies changed.

## Final automated verification

Checks run for this Stage 5 completion (not carried forward from earlier stages):

- Python 3.12.4 syntax compilation: `compileall` passed for `benchmarks`, `tests`, `mikoni.py`, and `mikoni_retrieval.py`.
- Benchmark v2 deterministic authoring check: `build_dataset.py --check` passed.
- Targeted benchmark v1/v2, Stage 4 preflight/experiments, Cross-Encoder, retrieval, and search-index suites: **117 passed**.
- Full project suite: **211 passed, 1 skipped in 17.06s**.
- Benchmark v1 artifact fingerprint test: **1 passed**.
- Dependency health: `pip check` reported no broken requirements.
- All **79** benchmark JSON files parsed successfully.
- Benchmark v2 corpus and query/judgment hashes matched the frozen values; A–D configuration hashes matched the result artifact.
- Local Cross-Encoder revision matched `1427fd652930e4ba29e8149678df786c240d8825`; selected model file hashes are recorded in the machine-readable result.
- `git diff --check` passed. No datasets, historical result JSONs, production data, or dependencies changed.

The measured environment reported Python 3.12.4, PyTorch 2.15.0, Transformers 5.27.0, Sentence Transformers 6.3.0, ChromaDB 1.3.7, NumPy 2.5.5, and huggingface-hub 2.6.0.

## Future architecture proposals (not implemented)

| Direction | Expected benefit | Quality trade-off | Complexity / resources | Future experiment required |
|---|---|---|---|---|
| Selective/adaptive Cross-Encoder | Spend inference only on ambiguous or difficult queries | Gate may miss queries that need reranking | Medium-high; requires calibrated signals and retained model memory | Predefine ambiguity features; compare quality and p95 under a frozen gate |
| Smaller reranking model | Lower CPU latency and memory | May lose multilingual ranking quality | Medium; model evaluation, licensing and offline packaging | Compare pinned multilingual candidates on an independently authorized set |
| ONNX Runtime | Faster inference on supported CPU kernels | Numerical/runtime changes may shift ties or ranks | Medium; export and runtime support | Validate rank stability, cold load, throughput, and paired latency |
| CPU quantization | Lower memory and possibly higher throughput | Quantization can reorder close scores | Medium; quantization and accuracy audit | Compare FP32 versus quantized outputs and end-to-end paired metrics |
| Hardware acceleration | Reduce inference time where suitable hardware exists | Availability and numeric behavior vary by device | High operational dependency; device memory/power | Benchmark representative deployment hardware and fallback behavior |
| Asynchronous deeper retrieval | Hide some cost behind the fast initial answer | Late results may arrive after user acts | High; cancellation, ordering, and UI/voice lifecycle | Measure time-to-first-result and useful late-result rate |
| Two-tier fast/high-quality modes | Give explicit latency-quality choice | Fast mode keeps baseline miss rate; high-quality mode remains slower | Medium; product and routing behavior | User-task evaluation with separately reported quality and latency |
| Candidate-depth reduction | Reduce pair count and inference cost | May remove evidence before reranking | Low-medium; depth must stay frozen per comparison | Test predefined depths against candidate coverage and paired quality |
| Retrieval result caching | Avoid repeated retrieval and inference for equivalent queries | Staleness and cache-key mismatch can return wrong context | Medium; invalidation and privacy-aware keys | Measure hit rate, freshness, correctness, and cold/warm latency |

These are proposals only. Stage 5 implemented none of them and did not begin another optimization cycle.
