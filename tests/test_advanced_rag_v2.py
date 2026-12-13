from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from benchmarks.advanced_rag_v2.build_dataset import (
    CATEGORIES,
    build_benchmark,
)
from benchmarks.advanced_rag_v2.evaluate import (
    BENCHMARK_DIR,
    CONFIG_DIR,
    REPOSITORY_ROOT,
    _evaluate_queries,
    calculate_category_metrics,
    calculate_metrics,
    calculate_theoretical_precision_ceiling,
    create_isolated_resources,
    load_benchmark,
    load_retrieval_config,
    validate_benchmark,
    validate_output_path,
    verify_repeat_consistency,
    write_result,
)


class AdvancedRagV2Tests(unittest.TestCase):
    def test_fixed_dataset_schema_splits_categories_and_ceiling(self) -> None:
        documents, queries = load_benchmark()
        self.assertEqual(len(documents), 112)
        self.assertEqual(len(queries), 48)
        self.assertEqual(
            calculate_theoretical_precision_ceiling(queries),
            {
                "relevant_pair_count": 100,
                "scored_query_count": 48,
                "precision_denominator": 240,
                "precision_at_5_ceiling": 100 / 240,
            },
        )

        for split, expected_documents, expected_pairs in (
            ("development", 55, 49),
            ("heldout_evaluation", 57, 51),
        ):
            split_documents = [item for item in documents if item["split"] == split]
            split_queries = [item for item in queries if item["split"] == split]
            self.assertEqual(len(split_documents), expected_documents)
            self.assertEqual(len(split_queries), 24)
            self.assertEqual(
                sum(len(query["relevant_document_ids"]) for query in split_queries),
                expected_pairs,
            )
            for category in CATEGORIES:
                self.assertEqual(
                    sum(query["category"] == category for query in split_queries),
                    3,
                )

    def test_dataset_builder_is_deterministic(self) -> None:
        expected_corpus, expected_judgments = build_benchmark()
        self.assertEqual(
            json.loads((BENCHMARK_DIR / "corpus.json").read_text(encoding="utf-8")),
            expected_corpus,
        )
        self.assertEqual(
            json.loads((BENCHMARK_DIR / "queries.json").read_text(encoding="utf-8")),
            expected_judgments,
        )

    def test_duplicate_document_ids_are_rejected(self) -> None:
        corpus, judgments = build_benchmark()
        corpus["documents"].append(copy.deepcopy(corpus["documents"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate document_id"):
            validate_benchmark(corpus, judgments)

    def test_duplicate_query_ids_are_rejected(self) -> None:
        corpus, judgments = build_benchmark()
        judgments["queries"].append(copy.deepcopy(judgments["queries"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate query_id"):
            validate_benchmark(corpus, judgments)

    def test_invalid_relevant_document_reference_is_rejected(self) -> None:
        corpus, judgments = build_benchmark()
        judgments["queries"][0]["relevant_document_ids"][0] = "missing-document"
        with self.assertRaisesRegex(ValueError, "Unknown relevant document"):
            validate_benchmark(corpus, judgments)

    def test_invalid_hard_negative_reference_is_rejected(self) -> None:
        corpus, judgments = build_benchmark()
        judgments["queries"][0]["hard_negative_document_ids"][0] = "missing-document"
        with self.assertRaisesRegex(ValueError, "Unknown hard negative"):
            validate_benchmark(corpus, judgments)

    def test_incomplete_query_schema_is_rejected(self) -> None:
        corpus, judgments = build_benchmark()
        del judgments["queries"][0]["judgment_rationale"]
        with self.assertRaisesRegex(ValueError, "judgment_rationale"):
            validate_benchmark(corpus, judgments)

    def test_relevant_documents_cannot_cross_the_query_split(self) -> None:
        corpus, judgments = build_benchmark()
        heldout_query = next(
            query
            for query in judgments["queries"]
            if query["split"] == "heldout_evaluation"
        )
        heldout_query["split"] = "development"
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_benchmark(corpus, judgments)

    def test_unanswerable_queries_must_have_no_relevant_documents(self) -> None:
        corpus, judgments = build_benchmark()
        query = next(
            item
            for item in judgments["queries"]
            if item["category"] == "unanswerable"
        )
        query["relevant_document_ids"] = ["dev-exact-nimbus-threshold-e1"]
        with self.assertRaisesRegex(ValueError, "Unanswerable query"):
            validate_benchmark(corpus, judgments)

    def test_relevance_labels_are_exhaustive_for_evidence_documents(self) -> None:
        documents, queries = load_benchmark()
        relevant = {
            document_id
            for query in queries
            for document_id in query["relevant_document_ids"]
        }
        self.assertEqual(
            {
                document["document_id"]
                for document in documents
                if document["role"] == "evidence"
            },
            relevant,
        )

    def test_every_query_routes_to_the_existing_knowledge_channels(self) -> None:
        from mikoni_retrieval import (
            classify_intent,
            deterministic_query_expansions,
        )

        _, queries = load_benchmark()
        for query in queries:
            with self.subTest(query_id=query["query_id"]):
                self.assertIn("fts5", classify_intent(query["query"]).channels)
                self.assertEqual(deterministic_query_expansions(query["query"]), ())

    def test_unanswerable_metrics_use_precision_slots_but_null_recall_and_mrr(self) -> None:
        query_results = [
            {
                "category": "specific_detail",
                "relevant_document_ids": ["doc-a", "doc-b"],
                "ranked_document_ids": ["doc-x", "doc-a", "doc-b"],
            },
            {
                "category": "specific_detail",
                "relevant_document_ids": ["doc-c"],
                "ranked_document_ids": ["doc-c"],
            },
            {
                "category": "unanswerable",
                "relevant_document_ids": [],
                "ranked_document_ids": ["doc-negative"],
            },
        ]
        metrics = calculate_metrics(query_results)
        self.assertEqual(metrics["precision_denominator"], 15)
        self.assertEqual(metrics["retrieved_relevant_count"], 3)
        self.assertAlmostEqual(metrics["precision_at_5"], 0.2)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertEqual(metrics["mrr_at_5"], 0.75)
        categories = calculate_category_metrics(query_results)
        self.assertEqual(categories["unanswerable"]["precision_at_5"], 0.0)
        self.assertIsNone(categories["unanswerable"]["recall_at_5"])
        self.assertIsNone(categories["unanswerable"]["mrr_at_5"])

    def test_metric_ceiling_uses_fixed_five_slot_denominator(self) -> None:
        ceiling = calculate_theoretical_precision_ceiling(
            [
                {"relevant_document_ids": ["a", "b"]},
                {"relevant_document_ids": []},
            ]
        )
        self.assertEqual(ceiling["precision_denominator"], 10)
        self.assertEqual(ceiling["precision_at_5_ceiling"], 0.2)

    def test_invalid_metric_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_metrics(
                [{"relevant_document_ids": [], "ranked_document_ids": []}],
                k=0,
            )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            calculate_metrics(
                [
                    {
                        "relevant_document_ids": ["doc-a"],
                        "ranked_document_ids": ["doc-a", "doc-a"],
                    }
                ]
            )

    def test_fake_retrieval_rankings_are_deterministic(self) -> None:
        query = {
            "query_id": "test-query",
            "split": "development",
            "category": "exact_match",
            "topic_id": "test-topic",
            "query": "Atlas example",
            "relevant_document_ids": ["doc-a"],
            "hard_negative_document_ids": ["doc-b"],
        }

        class FakeEngine:
            def retrieve(self, query_text: str, *, token_budget: int) -> Any:
                self.last_query = query_text
                self.last_budget = token_budget
                return SimpleNamespace(
                    candidates=[
                        SimpleNamespace(document_id="doc-b"),
                        SimpleNamespace(document_id="doc-a"),
                    ],
                    diagnostics=SimpleNamespace(channel_counts={"fts5": 2}),
                )

        first_engine = FakeEngine()
        second_engine = FakeEngine()
        first, _ = _evaluate_queries(first_engine, [query])
        second, _ = _evaluate_queries(second_engine, [query])
        self.assertEqual(first[0]["ranked_document_ids"], ["doc-b", "doc-a"])
        self.assertEqual(
            first[0]["ranked_document_ids"],
            second[0]["ranked_document_ids"],
        )
        self.assertEqual(first[0]["relevant_ranks"], [2])
        self.assertEqual(first_engine.last_query, query["query"])
        self.assertEqual(first_engine.last_budget, 100_000)

    def test_saved_heldout_baselines_have_identical_metrics_and_rankings(self) -> None:
        result_dir = BENCHMARK_DIR / "results"
        reports = [
            json.loads(
                (result_dir / f"baseline_heldout_run{run_number}.json").read_text(
                    encoding="utf-8"
                )
            )
            for run_number in (1, 2, 3)
        ]
        consistency = verify_repeat_consistency(reports)
        self.assertEqual(consistency["run_count"], 3)
        self.assertTrue(consistency["deterministic"])

    def test_repeat_consistency_rejects_changed_rankings(self) -> None:
        report = {
            "benchmark": "advanced_rag_v2",
            "dataset": {"split": "heldout_evaluation"},
            "method": {"retrieval_config": {"name": "baseline"}},
            "metrics": {"precision_at_5": 0.2},
            "category_metrics": {},
            "query_results": [
                {"query_id": "q1", "ranked_document_ids": ["a", "b"]}
            ],
        }
        changed = copy.deepcopy(report)
        changed["query_results"][0]["ranked_document_ids"] = ["b", "a"]
        with self.assertRaisesRegex(ValueError, "rankings"):
            verify_repeat_consistency([report, changed])

    def test_output_paths_are_restricted_and_never_overwritten(self) -> None:
        result_path = BENCHMARK_DIR / "results" / "new-run.json"
        self.assertEqual(validate_output_path(result_path), result_path.resolve())
        with self.assertRaisesRegex(ValueError, "inside the v2 benchmark"):
            validate_output_path(
                REPOSITORY_ROOT
                / "benchmarks"
                / "advanced_rag_baseline"
                / "baseline_results.json"
            )
        with tempfile.TemporaryDirectory(dir=BENCHMARK_DIR) as temp_name:
            existing_path = Path(temp_name) / "existing.json"
            existing_path.write_text('{"keep": true}\n', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_result({"replacement": True}, existing_path)
            self.assertEqual(
                json.loads(existing_path.read_text(encoding="utf-8")),
                {"keep": True},
            )

    def test_v1_benchmark_artifact_fingerprint_is_unchanged(self) -> None:
        v1_dir = REPOSITORY_ROOT / "benchmarks" / "advanced_rag_baseline"
        paths = [
            v1_dir / "corpus.json",
            v1_dir / "queries.json",
            v1_dir / "baseline_results.json",
            v1_dir / "evaluate.py",
        ]
        paths.extend(sorted((v1_dir / "experiments").glob("*.json")))
        digest = hashlib.sha256()
        for path in paths:
            digest.update(path.relative_to(REPOSITORY_ROOT).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        self.assertEqual(
            digest.hexdigest(),
            "e9d86d791f7d73265689c33e9027c1d0bffc083c50f09b324a3cc077e1def0fb",
        )

    def test_production_retrieval_defaults_and_stage4_candidate_are_opt_in(self) -> None:
        from mikoni_retrieval import (
            DEFAULT_RERANK_COVERAGE_WEIGHT,
            DEFAULT_RRF_WEIGHTS,
            RetrievalConfig,
            deterministic_query_expansions,
        )

        defaults = RetrievalConfig()
        self.assertEqual(dict(defaults.rrf_weights), DEFAULT_RRF_WEIGHTS)
        self.assertEqual(defaults.rerank_coverage_weight, DEFAULT_RERANK_COVERAGE_WEIGHT)
        self.assertIsNone(defaults.max_cosine_distance)
        self.assertFalse(defaults.allow_uncalibrated_vectors)
        self.assertFalse(defaults.query_expansion_enabled)

        candidate = load_retrieval_config(CONFIG_DIR / "stage4_candidate.json")
        self.assertEqual(candidate["max_cosine_distance"], 0.6)
        self.assertTrue(candidate["query_expansion_enabled"])
        self.assertEqual(
            deterministic_query_expansions(
                "How long can the Atlas resolver reuse a name lookup?"
            ),
            ("DNS domain name resolution cache TTL",),
        )
        self.assertEqual(
            deterministic_query_expansions(
                "How can a browser trust the Meridian dashboard identity?"
            ),
            ("TLS certificate hostname authority validation",),
        )

    def test_sqlite_and_chroma_resources_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temp_name:
            temp_root = Path(temp_name).resolve()
            repository, vector_store, client = create_isolated_resources(temp_root)
            self.assertTrue(repository.database_path.resolve().is_relative_to(temp_root))
            self.assertTrue(vector_store.config.vector_dir.resolve().is_relative_to(temp_root))
            self.assertEqual(client.list_collections(), [])
            self.assertFalse(vector_store.config.vector_dir.exists())

        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temp_name:
            with self.assertRaisesRegex(ValueError, "cannot reside in the repository"):
                create_isolated_resources(Path(temp_name))


if __name__ == "__main__":
    unittest.main()
