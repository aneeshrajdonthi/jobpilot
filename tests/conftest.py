"""Shared pytest fixtures and mocked LLM helpers (no GPU, Ollama, or network)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest

from jobpilot.config import Settings
from jobpilot.llm.base import LLMClient, LLMResponse
from jobpilot.rag.embeddings import EmbeddingClient, FloatArray


class FakeLLMClient(LLMClient):
    """Deterministic in-memory LLMClient for unit tests."""

    provider_name = "fake"

    def __init__(
        self,
        responses: Iterable[str],
        *,
        model: str = "fake-4b",
    ) -> None:
        super().__init__(model=model)
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        content = self._responses.pop(0)
        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=50,
            completion_tokens=max(1, len(content.split())),
            latency_ms=12.5,
            tokens_per_sec=40.0,
        )


class FakeEmbeddingClient(EmbeddingClient):
    """Deterministic keyword-axis embedder for offline RAG ranking tests."""

    _VOCAB: tuple[str, ...] = (
        "python",
        "pytorch",
        "onnx",
        "fastapi",
        "rag",
        "langgraph",
        "qdrant",
        "kafka",
        "pyspark",
        "dbt",
        "airflow",
        "java",
        "spring",
        "postgresql",
        "docker",
        "kubernetes",
    )

    def __init__(self, model: str = "fake-embed") -> None:
        super().__init__(model=model)

    def embed_documents(self, texts: list[str]) -> FloatArray:
        rows: list[list[float]] = []
        for text in texts:
            lowered = text.casefold()
            vec = [float(lowered.count(term)) for term in self._VOCAB]
            # Small bias channel so even non-vocab texts produce non-zero unit vectors
            vec.append(0.01)
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture
def sample_jd_text() -> str:
    """Realistic ML/AI Engineer job description fixture."""
    return (
        "Senior Machine Learning Engineer - Acme AI\n"
        "Location: Bengaluru / Hybrid\n"
        "About the Role:\n"
        "We are seeking a Senior ML Engineer to build production RAG and LLM pipelines.\n"
        "Required Skills:\n"
        "- Python, PyTorch, FastAPI, Docker, SQL\n"
        "- Experience deploying LLM inference and vector search systems\n"
        "Nice to Have:\n"
        "- Kubernetes, vLLM, Ollama\n"
    )


@pytest.fixture
def test_settings() -> Settings:
    """Isolated Settings object without relying on local .env secrets."""
    return Settings.model_construct(
        ollama_host="http://127.0.0.1:11434",
        llm_backend="ollama",
        default_model="qwen3.5:4b",
        cloud_enabled=False,
    )
