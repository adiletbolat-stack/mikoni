from __future__ import annotations

import unittest

from benchmarks.advanced_rag_v2.stage4_preflight import (
    calculate_oracle_metrics,
    relative_error_reduction,
)


class Stage4PreflightMetricTests(unittest.TestCase):
    def test_oracle_metrics_preserve_fixed_precision_and_answerable_recall(self) -> None:
        queries = [
            {
                "query_id": "multi",
                "relevant_document_ids": ["a", "b", "c"],
            },
            {
                "query_id": "unanswerable",
                "relevant_document_ids": [],
            },
        ]

        metrics = calculate_oracle_metrics(
            queries,
            {
                "multi": {"a", "b", "x"},
                "unanswerable": {"negative"},
            },
        )

        self.assertEqual(metrics["candidate_recall_at_pool"], 2 / 3)
        self.assertEqual(metrics["oracle_precision_at_5"], 2 / 10)
        self.assertEqual(metrics["oracle_recall_at_5"], 2 / 3)
        self.assertAlmostEqual(metrics["oracle_miss_rate_at_5"], 1 / 3)
        self.assertEqual(metrics["oracle_complete_answerable_queries"], 0)
        self.assertEqual(metrics["relevant_pairs_available"], 2)
        self.assertEqual(metrics["relevant_pair_count"], 3)

    def test_oracle_counts_all_evidence_when_pool_supports_complete_query(self) -> None:
        queries = [
            {
                "query_id": "q1",
                "relevant_document_ids": ["a", "b"],
            },
            {
                "query_id": "q2",
                "relevant_document_ids": ["c"],
            },
        ]

        metrics = calculate_oracle_metrics(
            queries,
            {
                "q1": {"a", "b", "negative"},
                "q2": {"c"},
            },
        )

        self.assertEqual(metrics["candidate_recall_at_pool"], 1.0)
        self.assertEqual(metrics["oracle_recall_at_5"], 1.0)
        self.assertEqual(metrics["oracle_miss_rate_at_5"], 0.0)
        self.assertEqual(metrics["oracle_complete_answerable_queries"], 2)

    def test_empty_pool_misses_answerable_queries_and_keeps_unanswerable_precision(self) -> None:
        queries = [
            {"query_id": "answerable", "relevant_document_ids": ["a"]},
            {"query_id": "none", "relevant_document_ids": []},
        ]

        metrics = calculate_oracle_metrics(queries, {})

        self.assertEqual(metrics["candidate_recall_at_pool"], 0.0)
        self.assertEqual(metrics["oracle_precision_at_5"], 0.0)
        self.assertEqual(metrics["oracle_recall_at_5"], 0.0)
        self.assertEqual(metrics["oracle_miss_rate_at_5"], 1.0)
        self.assertEqual(metrics["oracle_complete_answerable_queries"], 0)

    def test_relative_error_reduction_and_zero_baseline(self) -> None:
        self.assertAlmostEqual(relative_error_reduction(0.25, 0.175), 0.30)
        self.assertEqual(relative_error_reduction(0.25, 0.0), 1.0)
        self.assertIsNone(relative_error_reduction(0.0, 0.0))
        with self.assertRaises(ValueError):
            relative_error_reduction(-0.1, 0.0)

    def test_oracle_rejects_invalid_query_collection_and_k(self) -> None:
        with self.assertRaises(ValueError):
            calculate_oracle_metrics([], {})
        with self.assertRaises(ValueError):
            calculate_oracle_metrics(
                [{"query_id": "q", "relevant_document_ids": ["a"]}],
                {},
                k=0,
            )


if __name__ == "__main__":
    unittest.main()
