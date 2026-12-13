from __future__ import annotations

import json

import pytest

from benchmarks.advanced_rag_v2 import validate_extended_metrics as metrics


def row(qid, relevant, ranked, *, category="exact_match", hard=None, split="development"):
    return {
        "query_id": qid,
        "split": split,
        "category": category,
        "relevant_document_ids": list(relevant),
        "hard_negative_document_ids": list(hard or []),
        "ranked_document_ids": list(ranked),
    }


@pytest.fixture
def fixture_rows():
    return [
        row("q1", ["a", "b"], ["a", "b", "x"]),
        row("q2", ["c", "d", "e"], ["c", "x", "y"], category="multi_document"),
        row("q3", [], ["h", "y"], category="unanswerable", hard=["h"]),
        row("q4", ["f"], []),
    ]


def test_extended_metrics_denominators_and_evidence_partition(fixture_rows):
    result = metrics.calculate_extended_metrics(fixture_rows)
    assert result["query_count"] == 4
    assert result["answerable_query_count"] == 3
    assert result["precision_at_5"] == pytest.approx(3 / 20)
    assert result["macro_recall_at_5"] == pytest.approx(4 / 9)
    assert result["micro_recall_at_5"] == pytest.approx(3 / 6)
    assert result["mrr_at_5"] == pytest.approx(2 / 3)
    assert result["complete_evidence_rate_at_5"] == pytest.approx(1 / 3)
    assert result["partial_evidence_rate_at_5"] == pytest.approx(1 / 3)
    assert result["answerable_failure_rate_at_5"] == pytest.approx(1 / 3)
    assert result["complete_partial_failure_sum"] == pytest.approx(1.0)
    assert result["total_missed_relevant_pairs"] == 3
    assert result["mean_missing_relevant_documents_per_answerable_query"] == 1


def test_multi_document_subsets_are_explicit_and_not_conflated(fixture_rows):
    result = metrics.calculate_extended_metrics(fixture_rows)
    by_labels = result["multi_document_by_relevance_count"]
    by_category = result["explicit_multi_document_category"]
    assert by_labels["query_count"] == 2
    assert by_labels["query_ids"] == ["q1", "q2"]
    assert by_labels["complete_evidence_rate_at_5"] == pytest.approx(1 / 2)
    assert by_labels["multi_document_recall_at_5"] == pytest.approx(2 / 3)
    assert by_category["query_count"] == 1
    assert by_category["query_ids"] == ["q2"]
    assert by_category["complete_evidence_rate_at_5"] == 0


def test_no_eligible_multidocument_subset_is_null():
    result = metrics.calculate_extended_metrics([row("q1", ["a"], ["a"])])
    assert result["multi_document_by_relevance_count"]["query_count"] == 0
    assert result["multi_document_by_relevance_count"]["complete_evidence_rate_at_5"] is None
    assert result["explicit_multi_document_category"]["multi_document_recall_at_5"] is None


def test_more_than_k_relevant_documents_limits_complete_evidence_ceiling():
    result = metrics.calculate_extended_metrics([row("q1", ["a", "b", "c", "d", "e", "f"], ["a", "b", "c", "d", "e"])])
    assert result["answerable_queries_with_more_than_k_relevant_documents"] == ["q1"]
    assert result["complete_evidence_theoretical_ceiling"] == 0
    assert result["complete_evidence_rate_at_5"] == 0


def test_unanswerables_excluded_from_answerable_denominators_and_hard_negative_logged(fixture_rows):
    result = metrics.calculate_extended_metrics(fixture_rows)
    assert result["unanswerable_query_count"] == 1
    assert result["unanswerable_behavior"]["queries_with_annotated_hard_negative_in_top5"] == 1
    assert result["hard_negative_exposure_all_annotated_queries"]["denominator_queries_with_hard_negative_annotations"] == 1
    assert result["answerable_query_count"] == 3
    assert result["unanswerable_behavior"]["abstention_or_rejection_mechanism_measured"] is False


def test_duplicate_query_and_retrieved_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate query_id"):
        metrics.calculate_extended_metrics([row("q", ["a"], ["a"]), row("q", ["a"], ["a"])])
    with pytest.raises(ValueError, match="Duplicate retrieved"):
        metrics.calculate_extended_metrics([row("q", ["a"], ["a", "a"])])


def test_paired_bootstrap_is_deterministic_and_uses_eligible_queries(fixture_rows):
    candidate = [dict(r) for r in fixture_rows]
    candidate[1] = row("q2", ["c", "d", "e"], ["c", "d", "e"], category="multi_document")
    first = metrics.paired_bootstrap(fixture_rows, candidate, "multi_document_complete_evidence_rate_at_5", resamples=250)
    second = metrics.paired_bootstrap(fixture_rows, candidate, "multi_document_complete_evidence_rate_at_5", resamples=250)
    assert first == second
    assert first["eligible_query_count"] == 2
    assert first["eligible_query_ids"] == ["q1", "q2"]
    assert first["effects"]["absolute"]["lower_95"] is not None


def test_zero_baseline_bootstrap_relative_effect_is_undefined():
    baseline = [row("q1", ["a"], ["x"]), row("q2", ["b"], ["x"])]
    candidate = [row("q1", ["a"], ["a"]), row("q2", ["b"], ["b"])]
    result = metrics.paired_bootstrap(baseline, candidate, "complete_evidence_rate_at_5", resamples=50)
    assert result["undefined_relative_resamples"] == 50
    assert result["undefined_relative_proportion"] == 1
    assert result["relative_interval_defined_resamples"] == 0
    assert result["effects"]["relative"] == {"lower_95": None, "upper_95": None}


def test_paired_transition_counts_and_exact_mcnemar():
    base = [row("q1", ["a", "b"], ["a"]), row("q2", ["c"], ["c"]), row("q3", [], [])]
    cand = [row("q1", ["a", "b"], ["a", "b"]), row("q2", ["c"], []), row("q3", [], [])]
    result = metrics._paired_transitions(base, cand, "complete_evidence")
    assert result["baseline_failure_candidate_success"] == 1
    assert result["baseline_success_candidate_failure"] == 1
    assert result["baseline_success_candidate_success"] == 0
    assert result["baseline_failure_candidate_failure"] == 0
    assert result["exact_mcnemar_two_sided_p_value_exploratory"] == 1


def test_leave_one_query_out_reports_all_paired_sensitivities(fixture_rows):
    candidate = [dict(r) for r in fixture_rows]
    candidate[1] = row("q2", ["c", "d", "e"], ["c", "d", "e"], category="multi_document")
    result = metrics._leave_one_out(fixture_rows, candidate, "multi_document_complete_evidence_rate_at_5")
    assert result["eligible_query_count"] == 2
    assert len(result["omitted_query_results"]) == 2
    assert result["relative_change_min"] is not None


def test_authoritative_rows_require_exact_queries_judgments_and_categories():
    authoritative = {"q": {"relevant_document_ids": ["a"], "hard_negative_document_ids": ["x"], "category": "exact_match"}}
    base = row("q", ["a"], ["a"], hard=["x"])
    normalized = metrics._validate_rows([base], authoritative, "development")
    assert len(normalized) == 1
    with pytest.raises(ValueError, match="Relevance judgment mismatch"):
        metrics._validate_rows([row("q", ["wrong"], ["a"], hard=["x"])], authoritative, "development")
    with pytest.raises(ValueError, match="Missing query records"):
        metrics._validate_rows([], authoritative, "development")


def test_new_json_writer_refuses_overwrite_and_protected_artifacts(tmp_path):
    protected = tmp_path / "historical.json"
    protected.write_text('{"keep":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="protected historical"):
        metrics.write_new_json(protected, {"replace": True}, protected_roots=[protected])
    output = tmp_path / "stage6" / "new.json"
    metrics.write_new_json(output, {"ok": True}, protected_roots=[protected])
    assert json.loads(output.read_text(encoding="utf-8")) == {"ok": True}
    with pytest.raises(FileExistsError):
        metrics.write_new_json(output, {"replace": True}, protected_roots=[protected])


def test_dataset_identity_and_stage6_output_path_validation(tmp_path):
    metrics.validate_dataset_hashes(metrics.EXPECTED_DATASET_HASHES)
    with pytest.raises(ValueError, match="dataset hash mismatch"):
        metrics.validate_dataset_hashes({"corpus": "wrong", "queries": "wrong"})

    expected = tmp_path / "diagnostics" / "stage6"
    expected.mkdir(parents=True)
    assert metrics.validate_diagnostics_dir(expected, expected=expected) == expected.resolve()
    with pytest.raises(ValueError, match="isolated Stage 6"):
        metrics.validate_diagnostics_dir(tmp_path / "results" / "stage6", expected=expected)
