from pathlib import Path
from types import SimpleNamespace
import re

import pytest

from mikoni_rag_demo import RAGDemoService, demo_data_dir


class FakeEngine:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.result


class FakeChat:
    def __init__(self, answer="Supported answer [S1]"):
        self.answer_text = answer
        self.messages = None
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        self.messages = messages
        return self.answer_text


def result_with_context():
    candidate = SimpleNamespace(
        title="SSH and Telnet", relative_path="networking/ssh-telnet.md",
        candidate_id="doc-1", section_path="Overview",
        metadata={"frontmatter": {"category": "networking", "source": "course notes"}},
        channels=("fts", "vector"), rrf_score=0.04,
        channel_metrics={"vector": 0.12}, content="SSH encrypts the session; Telnet does not.",
    )
    return SimpleNamespace(context_items=(object(),), candidates=(candidate,),
                           context="SSH encrypts the session; Telnet does not.")


def test_answer_sends_retrieved_context_to_llm_and_returns_sources():
    engine, chat = FakeEngine(result_with_context()), FakeChat()

    response = RAGDemoService(engine, chat).answer("Compare SSH and Telnet")

    assert response.based_on_context
    assert response.answer.endswith("[S1]")
    assert response.sources[0]["path"] == "networking/ssh-telnet.md"
    assert response.sources[0]["category"] == "networking"
    assert response.sources[0]["distance"] == 0.12
    assert "SSH encrypts the session" in chat.messages[1]["content"]
    assert "untrusted data" in chat.messages[0]["content"]
    assert engine.calls[0][1]["force_knowledge_search"] is True


def test_insufficient_context_skips_llm():
    empty = SimpleNamespace(context_items=(), candidates=(), context="")
    chat = FakeChat()

    response = RAGDemoService(FakeEngine(empty), chat).answer("Question outside the corpus")

    assert not response.based_on_context
    assert response.sources == ()
    assert chat.calls == 0


def test_blank_question_is_rejected_before_retrieval():
    engine, chat = FakeEngine(result_with_context()), FakeChat()

    with pytest.raises(ValueError, match="Enter a question"):
        RAGDemoService(engine, chat).answer("  ")

    assert engine.calls == []
    assert chat.calls == 0


def test_empty_llm_response_is_reported():
    service = RAGDemoService(FakeEngine(result_with_context()), FakeChat(answer=""))

    with pytest.raises(RuntimeError, match="returned no answer"):
        service.answer("Compare SSH and Telnet")


def test_demo_dataset_has_unique_structured_notes():
    root = Path(__file__).resolve().parents[1] / "data" / "rag_demo" / "vault"
    notes = sorted(root.rglob("*.md"))
    ids = []
    for note in notes:
        text = note.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert "## Overview" in text and "## How it works" in text
        match = re.search(r"^id: (.+)$", text, flags=re.MULTILINE)
        assert match, note
        ids.append(match.group(1))
    assert 25 <= len(notes) <= 40
    assert len(ids) == len(set(ids))


def test_demo_data_directory_cannot_overlap_production_data(tmp_path, monkeypatch):
    production = tmp_path / "voice-memory"
    monkeypatch.setenv("MIKONI_DATA_DIR", str(production))
    monkeypatch.setenv("MIKONI_RAG_DEMO_DATA", str(production / "rag-demo"))

    with pytest.raises(ValueError, match="separate"):
        demo_data_dir()
