"""Embedding client abstraction and Ollama embedding backend."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32]


class EmbeddingError(RuntimeError):
    """Raised when generating embeddings fails."""


class EmbeddingClient(ABC):
    """Abstract interface for text embedding models."""

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> FloatArray:
        """Embed a batch of document texts into a 2D float32 array ``(N, D)``."""

    def embed_query(self, text: str) -> FloatArray:
        """Embed a single query string into a 1D float32 array ``(D,)``."""
        matrix = self.embed_documents([text])
        return np.asarray(matrix[0], dtype=np.float32)


class OllamaEmbeddingClient(EmbeddingClient):
    """Local embedding client calling Ollama's ``/api/embed`` endpoint."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        host: str = "http://127.0.0.1:11434",
        timeout_sec: float = 60.0,
    ) -> None:
        super().__init__(model=model)
        self.host = host.rstrip("/")
        self.timeout_sec = timeout_sec

    def embed_documents(self, texts: list[str]) -> FloatArray:
        """Embed ``texts`` in a single Ollama ``/api/embed`` request."""
        if not texts:
            raise ValueError("texts must not be empty")

        url = f"{self.host}/api/embed"
        logger.debug("Embedding %d text(s) via Ollama model=%s", len(texts), self.model)
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(url, json={"model": self.model, "input": texts})
                if resp.status_code == 404:
                    return self._embed_legacy(client, texts)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"Failed to embed texts via Ollama ({self.host}, model={self.model}): {exc}"
            ) from exc

        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError(
                f"Unexpected Ollama /api/embed response shape for {len(texts)} inputs"
            )
        return np.asarray(vectors, dtype=np.float32)

    def _embed_legacy(self, client: httpx.Client, texts: list[str]) -> FloatArray:
        """Fallback to Ollama's older ``/api/embeddings`` endpoint if needed."""
        vectors: list[list[float]] = []
        legacy_url = f"{self.host}/api/embeddings"
        for text in texts:
            resp = client.post(legacy_url, json={"model": self.model, "prompt": text})
            resp.raise_for_status()
            emb = resp.json().get("embedding")
            if not isinstance(emb, list) or not emb:
                raise EmbeddingError("Empty embedding returned from /api/embeddings")
            vectors.append(emb)
        return np.asarray(vectors, dtype=np.float32)
