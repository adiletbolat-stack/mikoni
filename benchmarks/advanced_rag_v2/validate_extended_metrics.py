"""Offline Stage 6 metric validation for frozen Advanced RAG v2 rankings.

This utility does not run retrieval or load any model. It validates explicit
saved artifacts against the unchanged benchmark judgments, computes evidence
completeness diagnostics, paired query bootstrap intervals, exact binary
transitions, and leave-one-query-out sensitivity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

K = 5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261213
EXPECTED_DATASET_HASHES = {
    "corpus": "b2da458343752ca423551bc18177c190c56eec77ce342ad099a54f2bf511518d",
    "queries": "025d7cc2c8d6b145ff9b3a9968f5ac4cc4d122a7c6f85ee829123170348a1371",
}
FROZEN_CONFIG_HASHES = {
    "A": "11BFFD9B3F32ED4AE12EBE9E182B29AA0AB37931A2DF57377BFD1A1EB1A7B697",
    "B": "F90CA699CCEC67DE1BD7822524A64A1461922ADD01B5574A9A606DB680C6A8F6",
    "C": "C7E3672796A501DAD0C1599C43535ADF781ECEE3BBEF7C733DB583FCB52C0138",
    "D": "304EC9A2434058CF6D459576B97FF370CB147491EA07EB61ABDC3EBD79E6164A",
}
CONFIG_LABELS = {
    "A": "Original baseline",
    "B": "Frozen lightweight R10",
    "C": "Cross-Encoder Top-10",
    "D": "Cross-Encoder Top-20",
}


class _XorShift32:
    """Small cross-language deterministic RNG used only for bootstrap indices."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF
        if self.state == 0:
            self.state = 0x6D2B79F5

    def randrange(self, stop: int) -> int:
        self.state ^= (self.state << 13) & 0xFFFFFFFF
        self.state ^= self.state >> 17
        self.state ^= (self.state << 5) & 0xFFFFFFFF
        self.state &= 0xFFFFFFFF
        return self.state % stop


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def validate_dataset_hashes(actual: Mapping[str, str]) -> None:
    if dict(actual) != EXPECTED_DATASET_HASHES:
        raise ValueError(f"Benchmark v2 dataset hash mismatch: {dict(actual)}")


def validate_diagnostics_dir(path: Path, *, expected: Path) -> Path:
    """Require the intended isolated diagnostics location, including symlink safety."""
    resolved = path.resolve()
    expected_resolved = expected.resolve()
    if resolved != expected_resolved or resolved.parent != expected.parent.resolve():
        raise ValueError(f"Output must resolve to the isolated Stage 6 diagnostics directory: {expected}")
    return resolved


def _retrieved(row: Mapping[str, Any], k: int = K) -> list[str]:
    ranked = row.get("ranked_document_ids", row.get("top5_document_ids"))
    if not isinstance(ranked, list) or any(not isinstance(item, str) or not item for item in ranked):
        raise ValueError(f"Invalid ranked_document_ids for {row.get('query_id')!r}")
    top = ranked[:k]
    if len(set(top)) != len(top):
        raise ValueError(f"Duplicate retrieved document IDs for {row.get('query_id')!r}")
    return top


def _query_sets(rows: Sequence[Mapping[str, Any]], k: int = K) -> list[dict[str, Any]]:
    normalized = []
    seen: set[str] = set()
    for row in rows:
        qid = row.get("query_id")
        if not isinstance(qid, str) or not qid:
            raise ValueError(f"Missing or invalid query_id: {qid!r}")
        if qid in seen:
            raise ValueError(f"Duplicate query_id: {qid!r}")
        seen.add(qid)
        relevant = row.get("relevant_document_ids")
        hard = row.get("hard_negative_document_ids")
        if not isinstance(relevant, list) or not isinstance(hard, list):
            raise ValueError(f"Missing relevance annotations for {qid}")
        if len(set(relevant)) != len(relevant) or len(set(hard)) != len(hard):
            raise ValueError(f"Duplicate judgment IDs for {qid}")
        top = _retrieved(row, k)
        rel = set(relevant)
        hits = len(rel & set(top))
        normalized.append({
            "query_id": qid,
            "category": row.get("category"),
            "relevant": rel,
            "hard_negatives": set(hard),
            "top": top,
            "hits": hits,
            "answerable": bool(rel),
            "complete": bool(rel) and rel <= set(top),
            "success": bool(rel & set(top)),
            "partial": bool(rel & set(top)) and not rel <= set(top),
            "recall": hits / len(rel) if rel else None,
        })
    return normalized


def _average(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def calculate_extended_metrics(rows: Sequence[Mapping[str, Any]], *, k: int = K) -> dict[str, Any]:
    """Calculate exact@k evidence metrics using query-level macro denominators."""
    if k < 1:
        raise ValueError("k must be positive")
    queries = _query_sets(rows, k)
    if not queries:
        raise ValueError("At least one query result is required")
    answerable = [q for q in queries if q["answerable"]]
    multi_by_labels = [q for q in answerable if len(q["relevant"]) > 1]
    multi_by_category = [q for q in answerable if q["category"] == "multi_document"]
    complete_n = sum(q["complete"] for q in answerable)
    partial_n = sum(q["partial"] for q in answerable)
    success_n = sum(q["success"] for q in answerable)
    failed_n = len(answerable) - success_n
    missed_pairs = sum(len(q["relevant"] - set(q["top"])) for q in answerable)
    relevant_pairs = sum(len(q["relevant"]) for q in answerable)
    retrieved_pairs = sum(q["hits"] for q in answerable)
    over_k = [q["query_id"] for q in answerable if len(q["relevant"]) > k]

    def complete_rate(subset: Sequence[Mapping[str, Any]]) -> float | None:
        return _average([float(q["complete"]) for q in subset])

    def recall(subset: Sequence[Mapping[str, Any]]) -> float | None:
        return _average([float(q["recall"]) for q in subset])

    hard_annotated = [q for q in queries if q["hard_negatives"]]
    hard_counts = [len(q["hard_negatives"] & set(q["top"])) for q in hard_annotated]
    unanswerable = [q for q in queries if not q["answerable"]]
    unanswerable_hard_counts = [len(q["hard_negatives"] & set(q["top"])) for q in unanswerable]
    return {
        "query_count": len(queries),
        "answerable_query_count": len(answerable),
        "unanswerable_query_count": len(unanswerable),
        "k": k,
        "precision_at_5": sum(q["hits"] / k for q in queries) / len(queries),
        "macro_recall_at_5": recall(answerable),
        "micro_recall_at_5": retrieved_pairs / relevant_pairs if relevant_pairs else None,
        "mrr_at_5": _average([
            1.0 / (next(i for i, doc in enumerate(q["top"], 1) if doc in q["relevant"]))
            if q["success"] else 0.0
            for q in answerable
        ]),
        "miss_rate_at_5": 1.0 - float(recall(answerable)) if answerable else None,
        "complete_evidence_rate_at_5": complete_rate(answerable),
        "complete_evidence_successes": complete_n,
        "partial_evidence_rate_at_5": partial_n / len(answerable) if answerable else None,
        "partial_evidence_queries": partial_n,
        "answerable_success_rate_at_5": success_n / len(answerable) if answerable else None,
        "answerable_successes": success_n,
        "answerable_failure_rate_at_5": failed_n / len(answerable) if answerable else None,
        "answerable_failures": failed_n,
        "complete_partial_failure_sum": (complete_n + partial_n + failed_n) / len(answerable) if answerable else None,
        "total_missed_relevant_pairs": missed_pairs,
        "total_relevant_pairs": relevant_pairs,
        "mean_missing_relevant_documents_per_answerable_query": missed_pairs / len(answerable) if answerable else None,
        "multi_document_by_relevance_count": {
            "definition": "answerable queries with more than one judged relevant document",
            "query_count": len(multi_by_labels),
            "query_ids": [q["query_id"] for q in multi_by_labels],
            "complete_evidence_rate_at_5": complete_rate(multi_by_labels),
            "multi_document_recall_at_5": recall(multi_by_labels),
            "complete_successes": sum(q["complete"] for q in multi_by_labels),
        },
        "explicit_multi_document_category": {
            "definition": "answerable queries whose benchmark category is multi_document",
            "query_count": len(multi_by_category),
            "query_ids": [q["query_id"] for q in multi_by_category],
            "complete_evidence_rate_at_5": complete_rate(multi_by_category),
            "multi_document_recall_at_5": recall(multi_by_category),
            "complete_successes": sum(q["complete"] for q in multi_by_category),
        },
        "answerable_queries_with_more_than_k_relevant_documents": over_k,
        "complete_evidence_theoretical_ceiling": sum(len(q["relevant"]) <= k for q in answerable) / len(answerable) if answerable else None,
        "hard_negative_exposure_all_annotated_queries": {
            "denominator_queries_with_hard_negative_annotations": len(hard_annotated),
            "queries_with_at_least_one_annotated_hard_negative_in_top5": sum(n > 0 for n in hard_counts),
            "exposure_rate": sum(n > 0 for n in hard_counts) / len(hard_counts) if hard_counts else None,
            "mean_annotated_hard_negatives_in_top5": _average([float(n) for n in hard_counts]),
            "total_annotated_hard_negatives_in_top5": sum(hard_counts),
        },
        "unanswerable_behavior": {
            "empty_top5_queries": 0,
            "queries_with_annotated_hard_negative_in_top5": sum(n > 0 for n in unanswerable_hard_counts),
            "mean_annotated_hard_negatives_in_top5": _average([float(n) for n in unanswerable_hard_counts]),
            "abstention_or_rejection_mechanism_measured": False,
        },
    }


def _metric_value(rows: Sequence[Mapping[str, Any]], metric: str, k: int = K) -> float | None:
    queries = _query_sets(rows, k)
    if metric == "complete_evidence_rate_at_5":
        subset = [q for q in queries if q["answerable"]]
        return _average([float(q["complete"]) for q in subset])
    if metric == "multi_document_complete_evidence_rate_at_5":
        subset = [q for q in queries if q["answerable"] and len(q["relevant"]) > 1]
        return _average([float(q["complete"]) for q in subset])
    if metric == "explicit_multi_document_complete_evidence_rate_at_5":
        subset = [q for q in queries if q["answerable"] and q["category"] == "multi_document"]
        return _average([float(q["complete"]) for q in subset])
    if metric == "multi_document_recall_at_5":
        subset = [q for q in queries if q["answerable"] and len(q["relevant"]) > 1]
        return _average([float(q["recall"]) for q in subset])
    if metric == "answerable_success_rate_at_5":
        subset = [q for q in queries if q["answerable"]]
        return _average([float(q["success"]) for q in subset])
    if metric == "partial_evidence_rate_at_5":
        subset = [q for q in queries if q["answerable"]]
        return _average([float(q["partial"]) for q in subset])
    raise ValueError(f"Unsupported metric {metric!r}")


def _eligible_ids(rows: Sequence[Mapping[str, Any]], metric: str) -> list[str]:
    queries = _query_sets(rows)
    if metric in {"complete_evidence_rate_at_5", "answerable_success_rate_at_5", "partial_evidence_rate_at_5"}:
        return [q["query_id"] for q in queries if q["answerable"]]
    if metric == "multi_document_complete_evidence_rate_at_5" or metric == "multi_document_recall_at_5":
        return [q["query_id"] for q in queries if q["answerable"] and len(q["relevant"]) > 1]
    if metric == "explicit_multi_document_complete_evidence_rate_at_5":
        return [q["query_id"] for q in queries if q["answerable"] and q["category"] == "multi_document"]
    raise ValueError(metric)


def _subset_rows(rows: Sequence[Mapping[str, Any]], ids: Sequence[str]) -> list[Mapping[str, Any]]:
    by_id = {row["query_id"]: row for row in rows}
    return [by_id[qid] for qid in ids]


def _percentile_interval(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"lower_95": None, "upper_95": None}
    ordered = sorted(values)
    low = int(0.025 * (len(ordered) - 1))
    high = int(0.975 * (len(ordered) - 1))
    return {"lower_95": ordered[low], "upper_95": ordered[high]}


def paired_bootstrap(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap over the metric's eligible queries only."""
    baseline_ids = _eligible_ids(baseline, metric)
    candidate_ids = _eligible_ids(candidate, metric)
    if baseline_ids != candidate_ids:
        raise ValueError(f"Paired metric subset differs for {metric}")
    if not baseline_ids:
        return {"eligible_query_count": 0, "eligible_query_ids": [], "resamples": resamples, "seed": seed, "undefined_relative_resamples": resamples, "effects": {"absolute": {"lower_95": None, "upper_95": None}, "relative": {"lower_95": None, "upper_95": None}}}
    base_subset = _subset_rows(baseline, baseline_ids)
    cand_subset = _subset_rows(candidate, candidate_ids)
    base_values = [_metric_value([row], metric) for row in base_subset]
    candidate_values = [_metric_value([row], metric) for row in cand_subset]
    rng = _XorShift32(seed)
    absolute: list[float] = []
    relative: list[float] = []
    undefined = 0
    for _ in range(resamples):
        picks = [rng.randrange(len(baseline_ids)) for _ in baseline_ids]
        # A bootstrap draw may select the same source query more than once.
        # Give each sampled occurrence a unique temporary ID so source-level
        # duplicate validation remains strict without rejecting resampling.
        base_value = sum(float(base_values[i]) for i in picks) / len(picks)
        cand_value = sum(float(candidate_values[i]) for i in picks) / len(picks)
        if base_value is None or cand_value is None:
            undefined += 1
            continue
        delta = cand_value - base_value
        absolute.append(delta)
        if base_value == 0:
            undefined += 1
        else:
            relative.append(delta / base_value)
    return {
        "eligible_query_count": len(baseline_ids),
        "eligible_query_ids": baseline_ids,
        "resamples": resamples,
        "seed": seed,
        "undefined_relative_resamples": undefined,
        "undefined_relative_proportion": undefined / resamples,
        "relative_interval_defined_resamples": len(relative),
        "effects": {
            "absolute": _percentile_interval(absolute),
            "relative": _percentile_interval(relative),
        },
        "interval_method": "empirical percentile; order statistics floor(0.025*(n-1)) and floor(0.975*(n-1)); undefined relative ratios omitted and counted",
        "resampling_rng": "xorshift32; 32-bit unsigned state; indices selected by state modulo eligible query count",
    }


def _paired_transitions(
    baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]], metric: str
) -> dict[str, Any]:
    bq, cq = _query_sets(baseline), _query_sets(candidate)
    if [q["query_id"] for q in bq] != [q["query_id"] for q in cq]:
        raise ValueError("Paired query order mismatch")
    if metric == "complete_evidence":
        eligible = [i for i, q in enumerate(bq) if q["answerable"]]
        left, right = [bq[i]["complete"] for i in eligible], [cq[i]["complete"] for i in eligible]
    elif metric == "answerable_success":
        eligible = [i for i, q in enumerate(bq) if q["answerable"]]
        left, right = [bq[i]["success"] for i in eligible], [cq[i]["success"] for i in eligible]
    elif metric == "multi_document_complete_evidence":
        eligible = [i for i, q in enumerate(bq) if q["answerable"] and len(q["relevant"]) > 1]
        left, right = [bq[i]["complete"] for i in eligible], [cq[i]["complete"] for i in eligible]
    elif metric == "explicit_multi_document_complete_evidence":
        eligible = [i for i, q in enumerate(bq) if q["answerable"] and q["category"] == "multi_document"]
        left, right = [bq[i]["complete"] for i in eligible], [cq[i]["complete"] for i in eligible]
    else:
        raise ValueError(metric)
    counts = {
        "baseline_success_candidate_success": sum(a and b for a, b in zip(left, right)),
        "baseline_failure_candidate_success": sum((not a) and b for a, b in zip(left, right)),
        "baseline_success_candidate_failure": sum(a and (not b) for a, b in zip(left, right)),
        "baseline_failure_candidate_failure": sum((not a) and (not b) for a, b in zip(left, right)),
    }
    gain = counts["baseline_failure_candidate_success"]
    loss = counts["baseline_success_candidate_failure"]
    n = gain + loss
    if n:
        tail = sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / (2**n)
        p_value = min(1.0, 2 * tail)
    else:
        p_value = 1.0
    counts.update({
        "eligible_query_count": len(eligible),
        "exact_mcnemar_two_sided_p_value_exploratory": p_value,
        "mcnemar_discordant_pairs": n,
    })
    return counts


def _leave_one_out(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]], metric: str) -> dict[str, Any]:
    ids = _eligible_ids(baseline, metric)
    if ids != _eligible_ids(candidate, metric):
        raise ValueError("Paired leave-one-out subset mismatch")
    if len(ids) <= 1:
        return {"eligible_query_count": len(ids), "omitted_query_results": [], "relative_change_min": None, "relative_change_max": None}
    b = _subset_rows(baseline, ids)
    c = _subset_rows(candidate, ids)
    results = []
    rels = []
    for omitted in ids:
        keep = [i for i, qid in enumerate(ids) if qid != omitted]
        bv, cv = _metric_value([b[i] for i in keep], metric), _metric_value([c[i] for i in keep], metric)
        relative = (cv - bv) / bv if bv not in (None, 0) and cv is not None else None
        if relative is not None:
            rels.append(relative)
        results.append({"omitted_query_id": omitted, "baseline": bv, "candidate": cv, "absolute_change": cv - bv if bv is not None and cv is not None else None, "relative_change": relative})
    return {
        "eligible_query_count": len(ids),
        "omitted_query_results": results,
        "relative_change_min": min(rels) if rels else None,
        "relative_change_max": max(rels) if rels else None,
        "relative_change_at_least_30_percent_for_all_omissions": bool(rels) and all(v >= 0.30 for v in rels),
    }


def _load_rows(path: Path, *, config: str, split: str, secondary_summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if split == "development":
        if config == "A":
            rows = data.get("query_results")
            if data.get("dataset", {}).get("split") != "development":
                raise ValueError("Development A artifact split identity mismatch")
        else:
            rows = data.get("query_results")
            expected_id = {"B": "B-lightweight-R10", "C": "C-cross-encoder-R10", "D": "D-cross-encoder-R20"}[config]
            if data.get("experiment_id") != expected_id:
                raise ValueError(f"Expected {expected_id} in {path}")
            if config in {"C", "D"} and data.get("candidate_depth") != (10 if config == "C" else 20):
                raise ValueError("Cross-Encoder depth differs from frozen identity")
    elif split == "heldout_evaluation":
        if data.get("split") != split or data.get("dataset", {}).get("corpus_sha256") != EXPECTED_DATASET_HASHES["corpus"]:
            raise ValueError("Secondary summary dataset identity mismatch")
        results = {row["config_id"]: row["query_level_results"] for row in data["results"]}
        ids = {
            "A": "A-original-baseline",
            "B": "stage4-r10-no-identifier-v1",
            "C": "stage5-cross-encoder-top10-v1",
            "D": "stage5-cross-encoder-top20-v1",
        }
        rows = results.get(ids[config])
    else:
        raise ValueError(f"Unsupported split: {split}")
    if not isinstance(rows, list):
        raise ValueError(f"No query result rows for {split} {config} in {path}")
    return rows


def _validate_rows(rows: Sequence[Mapping[str, Any]], authoritative: Mapping[str, Mapping[str, Any]], split: str) -> list[dict[str, Any]]:
    seen: set[str] = set()
    normalized = []
    for row in rows:
        qid = row.get("query_id")
        if qid not in authoritative or qid in seen:
            raise ValueError(f"Missing, out-of-split, or duplicate query ID {qid!r}")
        seen.add(qid)
        expected = authoritative[qid]
        if row.get("split") != split:
            raise ValueError(f"Split mismatch for {qid}")
        if row.get("relevant_document_ids") != expected["relevant_document_ids"]:
            raise ValueError(f"Relevance judgment mismatch for {qid}")
        if row.get("hard_negative_document_ids") != expected["hard_negative_document_ids"]:
            raise ValueError(f"Hard-negative judgment mismatch for {qid}")
        if row.get("category") != expected["category"]:
            raise ValueError(f"Category mismatch for {qid}")
        normalized.append(dict(row))
    if seen != set(authoritative):
        raise ValueError(f"Missing query records: {sorted(set(authoritative)-seen)}")
    normalized.sort(key=lambda row: row["query_id"])
    return normalized


def _result_comparison(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    b = calculate_extended_metrics(baseline)
    c = calculate_extended_metrics(candidate)
    metrics = [
        "complete_evidence_rate_at_5",
        "multi_document_by_relevance_count.complete_evidence_rate_at_5",
        "multi_document_by_relevance_count.multi_document_recall_at_5",
        "explicit_multi_document_category.complete_evidence_rate_at_5",
        "explicit_multi_document_category.multi_document_recall_at_5",
        "answerable_success_rate_at_5",
        "partial_evidence_rate_at_5",
    ]
    changes = {}
    for name in metrics:
        key = name.split(".")[-1]
        subpath = name.split(".")[0] if "." in name else None
        bv = b[subpath][key] if subpath else b[name]
        cv = c[subpath][key] if subpath else c[name]
        delta = cv - bv if bv is not None and cv is not None else None
        rel = delta / bv if delta is not None and bv not in (None, 0) else None
        changes[name] = {
            "baseline": bv,
            "candidate": cv,
            "absolute_change": delta,
            "percentage_point_change": delta * 100 if delta is not None else None,
            "relative_increase": rel,
            "relative_reduction": -rel if name == "partial_evidence_rate_at_5" and rel is not None else None,
            "eligible_query_count": len(_eligible_ids(baseline, "explicit_multi_document_complete_evidence_rate_at_5" if name.startswith("explicit_") else "multi_document_complete_evidence_rate_at_5" if name.startswith("multi_document_by_") else "complete_evidence_rate_at_5" if name == "complete_evidence_rate_at_5" else "answerable_success_rate_at_5" if name == "answerable_success_rate_at_5" else "partial_evidence_rate_at_5")),
        }
    paired = {
        name: _paired_transitions(baseline, candidate, name)
        for name in ("complete_evidence", "answerable_success", "multi_document_complete_evidence", "explicit_multi_document_complete_evidence")
    }
    bootstraps = {
        name: paired_bootstrap(baseline, candidate, name)
        for name in (
            "complete_evidence_rate_at_5",
            "multi_document_complete_evidence_rate_at_5",
            "explicit_multi_document_complete_evidence_rate_at_5",
            "multi_document_recall_at_5",
            "answerable_success_rate_at_5",
            "partial_evidence_rate_at_5",
        )
    }
    sensitivity = {
        name: _leave_one_out(baseline, candidate, name)
        for name in (
            "complete_evidence_rate_at_5",
            "multi_document_complete_evidence_rate_at_5",
            "explicit_multi_document_complete_evidence_rate_at_5",
            "multi_document_recall_at_5",
        )
    }
    return {"metrics": changes, "paired_binary_transitions": paired, "bootstrap": bootstraps, "leave_one_query_out": sensitivity}


def analyze(
    *,
    dev_paths: Mapping[str, Path],
    secondary_path: Path,
    corpus_path: Path,
    queries_path: Path,
) -> dict[str, Any]:
    actual_hashes = {"corpus": file_sha256(corpus_path), "queries": file_sha256(queries_path)}
    validate_dataset_hashes(actual_hashes)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    judgments = json.loads(queries_path.read_text(encoding="utf-8"))
    docs = {doc["document_id"] for doc in corpus["documents"]}
    questions = judgments["queries"]
    expected_by_split: dict[str, dict[str, Mapping[str, Any]]] = {}
    for split in ("development", "heldout_evaluation"):
        split_queries = [q for q in questions if q["split"] == split]
        for query in split_queries:
            if not set(query["relevant_document_ids"]) <= docs or not set(query["hard_negative_document_ids"]) <= docs:
                raise ValueError(f"Judgment references unknown document for {query['query_id']}")
        expected_by_split[split] = {q["query_id"]: q for q in split_queries}

    secondary_data = json.loads(secondary_path.read_text(encoding="utf-8"))
    secondary_dataset = secondary_data.get("dataset", {})
    validate_dataset_hashes({
        "corpus": secondary_dataset.get("corpus_sha256"),
        "queries": secondary_dataset.get("queries_and_judgments_sha256"),
    })
    baseline_dev = json.loads(dev_paths["A"].read_text(encoding="utf-8"))
    dev_dataset = baseline_dev.get("dataset", {})
    validate_dataset_hashes({
        "corpus": dev_dataset.get("corpus_sha256"),
        "queries": dev_dataset.get("judgments_sha256"),
    })
    secondary_hashes = {
        "A": secondary_data["configurations"]["A"]["sha256"],
        "B": secondary_data["configurations"]["B"]["sha256"],
        "C": secondary_data["configurations"]["C"]["sha256"],
        "D": secondary_data["configurations"]["D"]["sha256"],
    }
    for key, expected in FROZEN_CONFIG_HASHES.items():
        if secondary_hashes[key].upper() != expected:
            raise ValueError(f"Frozen config {key} hash does not match Stage 5 identity")
    for key, path in {
        "A": dev_paths["A"].parents[1] / "configs" / "baseline.json",
        "B": dev_paths["A"].parents[1] / "configs" / "stage4_frozen_development_candidate.json",
        "C": secondary_path.parents[1] / "configs" / "stage5_frozen_cross_encoder_top10.json",
        "D": secondary_path.parents[1] / "configs" / "stage5_frozen_cross_encoder_top20.json",
    }.items():
        if file_sha256(path).upper() != FROZEN_CONFIG_HASHES[key]:
            raise ValueError(f"Frozen config file changed: {path}")

    rankings: dict[str, dict[str, list[dict[str, Any]]]] = {"development": {}, "heldout_evaluation": {}}
    for split in rankings:
        for config in "ABCD":
            path = dev_paths[config] if split == "development" else secondary_path
            raw = _load_rows(path, config=config, split=split, secondary_summary=secondary_data)
            rankings[split][config] = _validate_rows(raw, expected_by_split[split], split)
            if config == "A" and split == "development":
                pass
            if split == "heldout_evaluation":
                stored_config = next(r for r in secondary_data["results"] if r["config_id"] == {"A":"A-original-baseline","B":"stage4-r10-no-identifier-v1","C":"stage5-cross-encoder-top10-v1","D":"stage5-cross-encoder-top20-v1"}[config])
                calculated = calculate_extended_metrics(rankings[split][config])
                for metric in ("precision_at_5", "macro_recall_at_5", "mrr_at_5"):
                    stored_key = {"precision_at_5":"precision_at_5", "macro_recall_at_5":"recall_at_5", "mrr_at_5":"mrr_at_5"}[metric]
                    if not math.isclose(calculated[metric], stored_config["metrics"][stored_key], abs_tol=1e-12):
                        raise ValueError(f"Stage 5 stored {metric} does not recalculate for {config}")

    split_outputs = {}
    all_effects = {}
    all_bootstraps = {}
    all_transitions = {}
    for split, config_rows in rankings.items():
        per_config = {config: calculate_extended_metrics(config_rows[config]) for config in "ABCD"}
        comparisons = {config: _result_comparison(config_rows["A"], config_rows[config]) for config in "BCD"}
        split_outputs[split] = {"configurations": per_config, "comparisons_vs_A": comparisons}
        for config, result in comparisons.items():
            key = f"{split}:{config}_vs_A"
            all_effects[key] = result["metrics"]
            all_bootstraps[key] = result["bootstrap"]
            all_transitions[key] = result["paired_binary_transitions"]

    definitions = {
        "cutoff": K,
        "precision_at_5": "macro over all queries; per query relevant Top-5 unique documents divided by fixed 5 slots, including unanswerables as zero",
        "recall_at_5": "macro over answerable queries only; per query relevant Top-5 divided by all judged relevant documents",
        "micro_recall_at_5": "total relevant Top-5 hits divided by total relevant pairs across answerable queries",
        "mrr_at_5": "macro over answerable queries only; reciprocal rank of first relevant Top-5 document, zero when none is found",
        "miss_rate_at_5": "1 - macro Recall@5; undesirable metric, not the same as no-hit failure rate",
        "complete_evidence_rate_at_5": "among all answerable queries, proportion whose unique retrieved Top-5 contains every judged relevant document",
        "multi_document_complete_evidence_rate_at_5": "same all-relevant-documents criterion on answerable queries with more than one relevant judgment",
        "explicit_multi_document_category": "subset tagged category=multi_document, reported separately from relevance-count-defined multi-document subset",
        "multi_document_recall_at_5": "macro per-query Recall@5 on relevance-count-defined multi-document subset",
        "answerable_success_rate_at_5": "proportion of answerable queries with at least one relevant Top-5 document",
        "partial_evidence_rate_at_5": "proportion of answerable queries with at least one but not all judged relevant documents in Top-5",
        "answerable_failure_rate_at_5": "1 - Answerable Success Rate@5; derived diagnostic",
        "unanswerable_policy": "unanswerables excluded from recall, MRR, evidence-completeness and answerable-success denominators; included in Precision's five-slot denominator; no rejection threshold exists",
        "duplicate_policy": "duplicate IDs within retrieved Top-5 or relevance annotations are rejected",
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "paired eligible query IDs", "interval": "empirical percentile", "resampling_rng": "xorshift32; 32-bit unsigned state; indices selected by state modulo eligible query count"},
    }
    return {
        "schema_version": 1,
        "stage": "6",
        "analysis_kind": "offline metric validation from frozen saved rankings; no retrieval/model execution",
        "dataset_sha256": actual_hashes,
        "frozen_configuration_sha256": secondary_hashes,
        "authoritative_artifacts": {
            "development": {key: str(path) for key, path in dev_paths.items()},
            "secondary": str(secondary_path),
        },
        "split_results": split_outputs,
        "metric_definitions": definitions,
        "statistical_method": {
            "paired_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "subset_resampling": "Only eligible paired query IDs are resampled for each metric.",
            "undefined_relative_effect": "If the baseline bootstrap metric is zero, relative effect is null; replicate is counted undefined and excluded from relative interval.",
            "multiple_comparisons": "Exploratory retrospective metrics; no confirmatory familywise claim is made.",
            "exact_mcnemar": "Two-sided exact binomial test on discordant paired binary query outcomes, exploratory only.",
        },
    }


def write_new_json(path: Path, value: Mapping[str, Any], *, protected_roots: Sequence[Path]) -> None:
    resolved = path.resolve()
    for root in protected_roots:
        if resolved == root.resolve() or root.resolve() in resolved.parents:
            raise ValueError(f"Refusing output inside protected historical path: {resolved}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite Stage 6 artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-a", type=Path, required=True)
    parser.add_argument("--dev-b", type=Path, required=True)
    parser.add_argument("--dev-c", type=Path, required=True)
    parser.add_argument("--dev-d", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    dev_paths = {key: path.resolve() for key, path in zip("ABCD", (args.dev_a, args.dev_b, args.dev_c, args.dev_d))}
    secondary = args.secondary.resolve()
    corpus, queries = args.corpus.resolve(), args.queries.resolve()
    diagnostics_dir = args.output_dir.resolve()
    diagnostics_dir = validate_diagnostics_dir(
        diagnostics_dir,
        expected=Path(__file__).resolve().parent / "diagnostics" / "stage6",
    )
    report = analyze(dev_paths=dev_paths, secondary_path=secondary, corpus_path=corpus, queries_path=queries)
    protected = [corpus, queries, secondary, *dev_paths.values()]
    payloads = {
        "extended_metrics.json": {"development": report["split_results"]["development"]["configurations"], "heldout_evaluation": report["split_results"]["heldout_evaluation"]["configurations"]},
        "metric_definitions.json": report["metric_definitions"],
        "paired_comparisons.json": {split: info["comparisons_vs_A"] for split, info in report["split_results"].items()},
        "bootstrap_results.json": all_bootstrap_view(report),
    }
    for filename, payload in payloads.items():
        write_new_json(diagnostics_dir / filename, payload, protected_roots=protected)
    summary_path = diagnostics_dir / "stage6_analysis_summary.json"
    write_new_json(summary_path, report, protected_roots=protected)
    print(json.dumps({"output_dir": str(diagnostics_dir), "files": [*payloads, summary_path.name], "configurations": {split: list(value["configurations"]) for split, value in report["split_results"].items()}}, indent=2))
    return 0


def all_bootstrap_view(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        split: {config: details["bootstrap"] for config, details in result["comparisons_vs_A"].items()}
        for split, result in report["split_results"].items()
    }


if __name__ == "__main__":
    raise SystemExit(main())
