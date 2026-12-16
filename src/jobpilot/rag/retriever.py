"""High-level indexing and retrieval pipeline over candidate profile chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from jobpilot.rag.chunker import load_profile_chunks
from jobpilot.rag.embeddings import EmbeddingClient
from jobpilot.rag.store import FaissVectorStore, RetrievedChunk
from jobpilot.schemas import ParsedJD

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Summary returned after reindexing candidate profile files."""

    files_indexed: int
    chunks_indexed: int
    embed_model: str
    store_dir: Path


def build_jd_search_query(parsed_jd: ParsedJD) -> str:
    """Build a dense retrieval query summarizing a ``ParsedJD``."""
    parts = [f"Role: {parsed_jd.title}"]
    if parsed_jd.experience_level and parsed_jd.experience_level != "unknown":
        parts.append(f"Level: {parsed_jd.experience_level}")
    if parsed_jd.required_skills:
        parts.append(f"Required skills: {', '.join(parsed_jd.required_skills)}")
    if parsed_jd.nice_to_have_skills:
        parts.append(f"Preferred skills: {', '.join(parsed_jd.nice_to_have_skills)}")
    if parsed_jd.summary:
        parts.append(f"Summary: {parsed_jd.summary}")
    return "\n".join(parts)


class ProfileRetriever:
    """Coordinates profile indexing and top-k retrieval."""

    def __init__(self, embedder: EmbeddingClient) -> None:
        self.embedder = embedder

    def reindex(
        self,
        profile_dir: Path,
        store_dir: Path,
        *,
        max_words: int = 160,
        overlap_words: int = 30,
    ) -> IndexStats:
        """Chunk markdown files in ``profile_dir``, embed, and save FAISS store."""
        chunks, file_count = load_profile_chunks(
            profile_dir,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        embeddings = self.embedder.embed_documents([c.content for c in chunks])
        store = FaissVectorStore.from_chunks(
            chunks,
            embeddings,
            embed_model=self.embedder.model,
        )
        store.save(store_dir)
        return IndexStats(
            files_indexed=file_count,
            chunks_indexed=len(chunks),
            embed_model=self.embedder.model,
            store_dir=store_dir,
        )

    def retrieve_query(
        self,
        query: str,
        store_dir: Path,
        *,
        top_k: int = 7,
        exclude_sources: set[str] | frozenset[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks for a raw query string."""
        store = FaissVectorStore.load(store_dir)
        query_vec = self.embedder.embed_query(query)
        results = store.search(query_vec, top_k=top_k, exclude_sources=exclude_sources)
        logger.debug("Retrieved %d chunk(s) from '%s'.", len(results), store_dir)
        return results

    def retrieve_for_jd(
        self,
        parsed_jd: ParsedJD,
        store_dir: Path,
        *,
        top_k: int = 7,
        exclude_sources: set[str] | frozenset[str] | None = frozenset({"skills_summary.md"}),
    ) -> list[RetrievedChunk]:
        """Retrieve top-k narrative profile chunks relevant to a parsed JD."""
        query = build_jd_search_query(parsed_jd)
        return self.retrieve_query(
            query,
            store_dir,
            top_k=top_k,
            exclude_sources=exclude_sources,
        )

    def retrieve_with_skill_context(
        self,
        parsed_jd: ParsedJD,
        store_dir: Path,
        *,
        top_k: int = 7,
        skill_only_sources: set[str] | frozenset[str] = frozenset({"skills_summary.md"}),
    ) -> tuple[list[RetrievedChunk], str]:
        """Retrieve narrative chunks while separating skill-inventory text for scoring."""
        store = FaissVectorStore.load(store_dir)
        query = build_jd_search_query(parsed_jd)
        query_vec = self.embedder.embed_query(query)
        chunks = store.search(query_vec, top_k=top_k, exclude_sources=skill_only_sources)
        skill_text = store.text_for_sources(skill_only_sources)
        return chunks, skill_text
