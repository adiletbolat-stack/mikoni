from __future__ import annotations

import unittest
from pathlib import Path

from benchmarks.advanced_rag_baseline.evaluate import (
    calculate_metrics,
    load_benchmark,
    resolve_rerank_coverage_weight,
    resolve_rrf_weights,
    validate_output_path,
)


class AdvancedRagBaselineTests(unittest.TestCase):
    def test_fixed_corpus_and_judgments_are_valid_and_cover_query_kinds(self) -> None:
        documents, queries = load_benchmark()

        self.assertEqual(len(documents), 33)
        self.assertEqual(len(queries), 22)
        self.assertEqual(
            {query["kind"] for query in queries},
            {
                "exact_match",
                "semantic_match",
                "multi_document",
                "no_relevant_documents",
            },
        )

    def test_no_relevant_queries_are_excluded_from_recall_and_mrr(self) -> None:
        metrics = calculate_metrics(
            [
                {
                    "relevant_document_ids": ["doc-a"],
                    "relevant_ranks": [2],
                },
                {
                    "relevant_document_ids": [],
                    "relevant_ranks": [],
                },
            ]
        )

        self.assertEqual(metrics["answerable_query_count"], 1)
        self.assertEqual(metrics["no_relevant_query_count"], 1)
        self.assertAlmostEqual(metrics["precision_at_5"], 0.1)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr_at_5"], 0.5)

    def test_empty_judgment_set_has_explicit_null_recall_and_mrr(self) -> None:
        metrics = calculate_metrics(
            [{"relevant_document_ids": [], "relevant_ranks": []}]
        )

        self.assertEqual(metrics["precision_at_5"], 0.0)
        self.assertIsNone(metrics["recall_at_5"])
        self.assertIsNone(metrics["mrr_at_5"])

    def test_rrf_override_changes_only_requested_channel(self) -> None:
        weights = resolve_rrf_weights({"fts5": 1.5})

        self.assertEqual(weights, {"structured": 1.5, "fts5": 1.5, "vector": 0.8})

    def test_rrf_override_rejects_invalid_channel_or_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown RRF weight channel"):
            resolve_rrf_weights({"semantic": 1.0})
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            resolve_rrf_weights({"vector": -0.1})

    def test_rerank_coverage_override_is_validated(self) -> None:
        self.assertEqual(resolve_rerank_coverage_weight(0.04), 0.04)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            resolve_rerank_coverage_weight(-0.01)

    def test_result_path_must_be_inside_experiments_directory(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        result_path = (
            repository_root
            / "benchmarks"
            / "advanced_rag_baseline"
            / "experiments"
            / "path-validation.json"
        )

        self.assertEqual(validate_output_path(result_path), result_path.resolve())
        with self.assertRaisesRegex(ValueError, "experiments directory"):
            validate_output_path(
                repository_root
                / "benchmarks"
                / "advanced_rag_baseline"
                / "baseline_results.json"
            )


if __name__ == "__main__":
    unittest.main()
