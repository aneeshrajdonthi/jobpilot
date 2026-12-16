"""RAG indexing, embeddings, vector storage, and profile retrieval."""

from jobpilot.rag.chunker import (
    ProfileChunk,
    ProfileNotFoundError,
    chunk_markdown,
    load_profile_chunks,
)
from jobpilot.rag.embeddings import EmbeddingClient, EmbeddingError, OllamaEmbeddingClient
from jobpilot.rag.retriever import IndexStats, ProfileRetriever, build_jd_search_query
from jobpilot.rag.store import FaissVectorStore, RetrievedChunk, VectorStoreError

__all__ = [
    "EmbeddingClient",
    "EmbeddingError",
    "FaissVectorStore",
    "IndexStats",
    "OllamaEmbeddingClient",
    "ProfileChunk",
    "ProfileNotFoundError",
    "ProfileRetriever",
    "RetrievedChunk",
    "VectorStoreError",
    "build_jd_search_query",
    "chunk_markdown",
    "load_profile_chunks",
]
