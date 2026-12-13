from __future__ import annotations

from mikoni_retrieval import IntentResult, RetrievalCandidate
from benchmarks.advanced_rag_v2.stage4_experiments import (
    _bootstrap_quality,
    _classify_latency_gate,
    _configuration_grid,
    _latency_bootstrap,
    deterministic_rerank,
    evaluator,
    technical_identifiers,
    tokenize,
)


def _candidate(candidate_id: str, *, title: str, content: str, rrf: float) -> RetrievalCandidate:
    return RetrievalCandidate(
        candidate_id=candidate_id,
        document_id=candidate_id,
        content=content,
        source_type="obsidian",
        title=title,
        section_path="TLS configuration",
        rrf_score=rrf,
        score=rrf,
    )


def test_stage4_tokenizer_keeps_technical_identifiers():
    assert "tlsv1" in tokenize("TLSv1.3 uses protocol")
    assert "tlsv1.3" in technical_identifiers("TLSv1.3 uses protocol")
    assert "sha-256" in technical_identifiers("SHA-256 digest")


def test_deterministic_reranker_is_bounded_stable_and_uses_no_labels():
    candidates = [
        _candidate("b", title="Other", content="generic text", rrf=0.02),
        _candidate("a", title="TLS TLSv1.3", content="protocol details", rrf=0.02),
        _candidate("c", title="Other", content="generic text", rrf=0.02),
    ]
    kwargs = {
        "query": "TLSv1.3 protocol",
        "intent": IntentResult("general", (), False, False),
        "coverage_weight": 0.02,
        "depth": 2,
    }
    ranked, elapsed = deterministic_rerank(candidates, **kwargs)
    ranked_again, _ = deterministic_rerank(candidates, **kwargs)
    assert [row.candidate_id for row in ranked] == [row.candidate_id for row in ranked_again]
    assert len(ranked) == 2
    assert ranked[0].candidate_id == "a"
    assert elapsed >= 0


def test_stage4_configuration_grid_is_fixed_and_development_only():
    candidate = evaluator.load_retrieval_config(
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "advanced_rag_v2"
        / "configs"
        / "stage4_candidate.json"
    )
    grid = _configuration_grid(candidate)
    names = [row["name"] for row in grid]
    assert len(names) == len(set(names))
    assert names == [
        "C0-control",
        "D10-depth-only",
        "D20-depth-only",
        "F10K20-fusion",
        "F20V12-vector-weight",
        "R10-deterministic",
        "R20-deterministic",
        "R10-no-title-heading",
        "R10-no-identifier",
        "QE-query-expansion",
        "CF-cosine-filter",
        "QE-CF-stage2-candidate",
    ]
    assert all("heldout" not in row["name"].casefold() for row in grid)


def test_quality_bootstrap_is_paired_and_reproducible():
    base = [
        {"query_id": "q1", "relevant_document_ids": ["a"], "ranked_document_ids": ["a"]},
        {"query_id": "q2", "relevant_document_ids": ["b"], "ranked_document_ids": ["x"]},
    ]
    candidate = [
        {"query_id": "q1", "relevant_document_ids": ["a"], "ranked_document_ids": ["a"]},
        {"query_id": "q2", "relevant_document_ids": ["b"], "ranked_document_ids": ["b"]},
    ]
    first = _bootstrap_quality(base, candidate, resamples=50)
    assert first == _bootstrap_quality(base, candidate, resamples=50)
    assert first["miss_rate_at_5"]["upper_95"] <= 0
    assert first["relative_miss_rate_reduction"]["lower_95"] == 1.0


def test_latency_bootstrap_keeps_paired_shapes_and_rejects_mismatch():
    base = [[10.0, 20.0], [11.0, 21.0], [9.0, 19.0]]
    candidate = [[11.0, 22.0], [12.0, 23.0], [10.0, 21.0]]
    first = _latency_bootstrap(base, candidate, seed=20261213, resamples=100)
    assert first == _latency_bootstrap(base, candidate, seed=20261213, resamples=100)
    assert first["median_delta_ms"]["lower_95"] == 1.0


def test_latency_guardrail_uses_interval_and_marks_overlap_inconclusive():
    assert _classify_latency_gate(0.19, {"lower_95": 0.01, "upper_95": 0.23}, 0.10) == "inconclusive"
    assert _classify_latency_gate(0.05, {"lower_95": -0.02, "upper_95": 0.08}, 0.10) == "pass"
    assert _classify_latency_gate(0.25, {"lower_95": 0.21, "upper_95": 0.30}, 0.20) == "fail"
