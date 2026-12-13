from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from benchmarks.advanced_rag_v2.cross_encoder_reranker import (
    CrossEncoderInferenceError,
    CrossEncoderReranker,
    count_truncated_pairs,
    document_text,
)
from benchmarks.advanced_rag_v2 import stage4_cross_encoder_experiments as experiments


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    content: str
    title: str = ""
    score: float = 0.0
    rrf_score: float = 0.0
    explanation: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


class Tensor:
    def __init__(self, values):
        self.values = list(values)

    def to(self, _device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_shape):
        return self

    def tolist(self):
        return self.values


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, queries, documents, **kwargs):
        self.calls.append((queries, documents, kwargs))
        values = [float(len(text)) for text in documents]
        return {"input_ids": Tensor(values)}

    def encode(self, query, text_pair=None, **kwargs):
        return list(range(len(query) + len(text_pair or "")))


class FakeModel:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.device = None
        self.evaluating = False

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluating = True
        return self

    def __call__(self, *, input_ids):
        if self.fail:
            raise OSError("mock model failure")
        return SimpleNamespace(logits=Tensor(input_ids.values))


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


def make_reranker(model=None):
    tokenizer = FakeTokenizer()
    model = model or FakeModel()
    return CrossEncoderReranker(tokenizer, model, FakeTorch), tokenizer, model


def test_joint_input_uses_title_and_content_only():
    candidate = Candidate("c1", "Document body", title="A title", metadata={"relevance": True})
    assert document_text(candidate) == "A title\n\nDocument body"
    reranker, tokenizer, model = make_reranker()
    reranker.rerank("user query", [candidate], depth=1, batch_size=4)
    assert tokenizer.calls[0][0] == ["user query"]
    assert tokenizer.calls[0][1] == ["A title\n\nDocument body"]
    assert tokenizer.calls[0][2]["truncation"] == "longest_first"
    assert tokenizer.calls[0][2]["max_length"] == 512
    assert model.device == "cpu" and model.evaluating


def test_depth_batch_sorting_and_candidate_metadata_are_preserved():
    reranker, tokenizer, _model = make_reranker()
    items = [Candidate("short", "x", metadata={"v": 1}), Candidate("long", "longer", metadata={"v": 2}), Candidate("tail", "not scored")]
    ranked, _elapsed = reranker.rerank("q", items, depth=2, batch_size=1)
    assert [item.candidate_id for item in ranked] == ["long", "short"]
    assert len(tokenizer.calls) == 2
    assert ranked[0].metadata == {"v": 2}
    assert "stage4-cross-encoder" in ranked[0].explanation
    assert items[0].score == 0.0


def test_empty_candidates_do_not_call_model():
    reranker, tokenizer, _model = make_reranker()
    assert reranker.rerank("q", [], depth=10, batch_size=8) == ([], 0.0)
    assert tokenizer.calls == []


def test_duplicate_candidate_ids_keep_first_occurrence():
    reranker, tokenizer, _model = make_reranker()
    items = [Candidate("same", "first"), Candidate("same", "second"), Candidate("other", "third")]
    ranked, _elapsed = reranker.rerank("q", items, depth=5, batch_size=8)
    assert len(ranked) == 2
    assert len(tokenizer.calls[0][1]) == 2
    assert "first" in {item.content for item in ranked}
    assert "second" not in {item.content for item in ranked}


def test_invalid_parameters_and_candidate_ids_are_rejected():
    reranker, _tokenizer, _model = make_reranker()
    with pytest.raises(ValueError, match="depth"):
        reranker.rerank("q", [], depth=0, batch_size=1)
    with pytest.raises(ValueError, match="batch"):
        reranker.rerank("q", [], depth=1, batch_size=0)
    with pytest.raises(ValueError, match="candidate_id"):
        reranker.rerank("q", [Candidate("", "body")], depth=1, batch_size=1)


def test_non_finite_model_scores_fail_explicitly():
    class NonFiniteModel(FakeModel):
        def __call__(self, *, input_ids):
            return SimpleNamespace(logits=Tensor([float("nan")]))

    reranker, _tokenizer, _model = make_reranker(NonFiniteModel())
    with pytest.raises(CrossEncoderInferenceError, match="non-finite"):
        reranker.rerank("q", [Candidate("c", "body")], depth=1, batch_size=1)


def test_model_failure_is_explicit_and_never_falls_back():
    reranker, _tokenizer, _model = make_reranker(FakeModel(fail=True))
    with pytest.raises(CrossEncoderInferenceError, match="mock model failure"):
        reranker.rerank("q", [Candidate("c", "body")], depth=1, batch_size=1)


def test_truncation_count_uses_pair_token_length():
    result = count_truncated_pairs(FakeTokenizer(), [("q" * 4, "x" * 4), ("q", "x" * 8)], max_length=8)
    assert result == {
        "pair_count": 2,
        "truncated_pair_count": 1,
        "maximum_untruncated_tokens": 9,
        "max_length": 8,
    }


def test_non_cpu_execution_is_rejected():
    with pytest.raises(ValueError, match="CPU"):
        CrossEncoderReranker(FakeTokenizer(), FakeModel(), FakeTorch, device="cuda")


def test_runner_rejects_non_development_queries():
    with pytest.raises(RuntimeError, match="development queries only"):
        experiments.verify_development_only([{"query_id": "heldout", "split": "heldout_evaluation"}])


def test_development_reader_skips_heldout_record_objects():
    raw = '{"queries":[{"split":"heldout_evaluation","query":"do not materialize me","secret":[1,2,3]},{"split":"development","query":"dev only","query_id":"d1"}]}'
    rows = list(experiments._development_objects(raw, "queries"))
    assert rows == [{"split": "development", "query": "dev only", "query_id": "d1"}]


def test_result_paths_are_confined_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "BENCHMARK_DIR", tmp_path)
    (tmp_path / "results").mkdir()
    path = experiments.exclusive_result_path("fixed", "safe")
    assert path == (tmp_path / "results" / "stage4_1_fixed_safe.json").resolve()
    path.write_text("historical", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        experiments.exclusive_result_path("fixed", "safe")
