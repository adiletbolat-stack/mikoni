"""Opt-in, CPU-only Cross-Encoder reranking for Advanced RAG v2 experiments."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence


MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
DEFAULT_MAX_LENGTH = 512


class CrossEncoderInferenceError(RuntimeError):
    """Raised when local Cross-Encoder inference fails; no baseline fallback occurs."""


def document_text(candidate: Any) -> str:
    """Build the fixed title + body pair text; benchmark judgments are never read."""
    title = (getattr(candidate, "title", None) or "").strip()
    body = (getattr(candidate, "content", None) or "").strip()
    return f"{title}\n\n{body}" if title else body


def count_truncated_pairs(
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, int]:
    if max_length < 4:
        raise ValueError("max_length must leave room for paired special tokens")
    lengths = [
        len(tokenizer.encode(query, text_pair=document, add_special_tokens=True, truncation=False))
        for query, document in pairs
    ]
    return {
        "pair_count": len(lengths),
        "truncated_pair_count": sum(length > max_length for length in lengths),
        "maximum_untruncated_tokens": max(lengths, default=0),
        "max_length": max_length,
    }


class CrossEncoderReranker:
    """A persistent local model that scores query/document pairs jointly."""

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        torch_module: Any,
        *,
        device: str = "cpu",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        if device != "cpu":
            raise ValueError("Stage 4.1 is restricted to CPU inference")
        if max_length < 4:
            raise ValueError("max_length must leave room for paired special tokens")
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch_module
        self.device = device
        self.max_length = max_length
        self.model.to(device)
        self.model.eval()

    @classmethod
    def from_snapshot(
        cls,
        snapshot_path: str | Path,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> "CrossEncoderReranker":
        """Load only local files, safetensors weights, and no remote custom code."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        snapshot = str(Path(snapshot_path).resolve())
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        return cls(tokenizer, model, torch, device="cpu", max_length=max_length)

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        *,
        depth: int,
        batch_size: int,
    ) -> tuple[list[Any], float]:
        if depth < 1:
            raise ValueError("candidate depth must be positive")
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        unique: list[Any] = []
        seen_ids: set[str] = set()
        for candidate in candidates:
            candidate_id = getattr(candidate, "candidate_id", None)
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("each candidate must have a non-empty candidate_id")
            if candidate_id in seen_ids:
                continue
            seen_ids.add(candidate_id)
            unique.append(candidate)
        shortlisted = unique[:depth]
        if not shortlisted:
            return [], 0.0

        texts = [document_text(candidate) for candidate in shortlisted]
        scores: list[float] = []
        started = time.perf_counter()
        try:
            for offset in range(0, len(shortlisted), batch_size):
                batch_texts = texts[offset : offset + batch_size]
                encoded = self.tokenizer(
                    [query] * len(batch_texts),
                    batch_texts,
                    padding=True,
                    truncation="longest_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                with self.torch.inference_mode():
                    output = self.model(**encoded)
                logits = output.logits.detach().cpu().reshape(-1).tolist()
                if len(logits) != len(batch_texts):
                    raise CrossEncoderInferenceError(
                        f"expected {len(batch_texts)} scalar scores, received {len(logits)}"
                    )
                if any(not math.isfinite(float(score)) for score in logits):
                    raise CrossEncoderInferenceError("model returned a non-finite score")
                scores.extend(float(score) for score in logits)
        except CrossEncoderInferenceError:
            raise
        except Exception as error:
            raise CrossEncoderInferenceError(
                f"local Cross-Encoder inference failed: {type(error).__name__}: {error}"
            ) from error

        if len(scores) != len(shortlisted):
            raise CrossEncoderInferenceError(
                f"expected {len(shortlisted)} scores, received {len(scores)}"
            )
        scored = [
            replace(
                candidate,
                score=score,
                explanation=tuple(dict.fromkeys((*candidate.explanation, "stage4-cross-encoder"))),
            )
            for candidate, score in zip(shortlisted, scores)
        ]
        ranked = sorted(
            scored,
            key=lambda candidate: (
                -candidate.score,
                -candidate.rrf_score,
                candidate.candidate_id,
            ),
        )
        return ranked, (time.perf_counter() - started) * 1000
