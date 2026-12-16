"""Persistent FAISS vector store for candidate profile chunks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from jobpilot.rag.chunker import ProfileChunk

logger = logging.getLogger(__name__)

_INDEX_FILENAME = "index.faiss"
_METADATA_FILENAME = "chunks.json"


class VectorStoreError(RuntimeError):
    """Raised when the vector store is missing, empty, or incompatible."""


class RetrievedChunk(BaseModel):
    """A profile chunk returned from similarity search with cosine score."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float = Field(..., ge=-1.0, le=1.0001)


def _l2_normalize(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """L2-normalize a 2D float32 matrix row-wise so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class FaissVectorStore:
    """Disk-persisted FAISS IndexFlatIP store using cosine similarity."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[ProfileChunk],
        *,
        embed_model: str,
        dimension: int,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embed_model = embed_model
        self.dimension = dimension

    @classmethod
    def from_chunks(
        cls,
        chunks: list[ProfileChunk],
        embeddings: npt.NDArray[np.float32],
        *,
        embed_model: str,
    ) -> FaissVectorStore:
        """Construct an in-memory FAISS index from chunks and embedding matrix."""
        if not chunks:
            raise VectorStoreError("Cannot build vector store from empty chunk list")
        normalized = _l2_normalize(embeddings)
        if normalized.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embeddings ({normalized.shape[0]})"
            )
        dim = int(normalized.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(normalized)
        return cls(index=index, chunks=list(chunks), embed_model=embed_model, dimension=dim)

    def save(self, store_dir: Path) -> None:
        """Persist FAISS index and chunk metadata to ``store_dir``."""
        store_dir.mkdir(parents=True, exist_ok=True)
        index_path = store_dir / _INDEX_FILENAME
        meta_path = store_dir / _METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))
        metadata = {
            "embed_model": self.embed_model,
            "dimension": self.dimension,
            "chunks": [chunk.model_dump() for chunk in self.chunks],
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info(
            "Persisted %d chunks (dim=%d) to '%s'.",
            len(self.chunks),
            self.dimension,
            store_dir,
        )

    @classmethod
    def load(cls, store_dir: Path) -> FaissVectorStore:
        """Load persisted FAISS index and chunk metadata from ``store_dir``."""
        index_path = store_dir / _INDEX_FILENAME
        meta_path = store_dir / _METADATA_FILENAME
        if not index_path.exists() or not meta_path.exists():
            raise VectorStoreError(
                f"Vector store not found at '{store_dir}'. Run `uv run jobpilot reindex` first."
            )

        index = faiss.read_index(str(index_path))
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [ProfileChunk.model_validate(item) for item in raw_meta.get("chunks", [])]
        embed_model = str(raw_meta.get("embed_model", "unknown"))
        dimension = int(raw_meta.get("dimension", index.d))
        if not chunks or index.ntotal != len(chunks):
            raise VectorStoreError(
                f"Corrupted vector store at '{store_dir}': index/chunk count mismatch."
            )
        return cls(index=index, chunks=chunks, embed_model=embed_model, dimension=dimension)

    def search(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        top_k: int = 5,
        exclude_sources: set[str] | frozenset[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k most similar profile chunks ranked by descending cosine score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []

        excluded = exclude_sources or frozenset()
        search_k = len(self.chunks) if excluded else min(top_k, len(self.chunks))
        query_norm = _l2_normalize(query_vector)
        if int(query_norm.shape[1]) != self.dimension:
            raise VectorStoreError(
                f"Query embedding dim ({query_norm.shape[1]}) != index dim ({self.dimension}). "
                "Run `uv run jobpilot reindex`."
            )

        scores, indices = self.index.search(query_norm, search_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            if chunk.source in excluded:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    section=chunk.section,
                    content=chunk.content,
                    score=float(score),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def text_for_sources(self, sources: set[str] | frozenset[str]) -> str:
        """Return concatenated chunk contents for specific source filenames."""
        return "\n\n".join(c.content for c in self.chunks if c.source in sources)
