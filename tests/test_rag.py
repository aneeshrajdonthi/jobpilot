"""Unit tests for RAG chunking, Ollama embeddings, FAISS persistence, and ranking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from jobpilot.rag import (
    FaissVectorStore,
    OllamaEmbeddingClient,
    ProfileChunk,
    ProfileNotFoundError,
    ProfileRetriever,
    VectorStoreError,
    chunk_markdown,
    load_profile_chunks,
)
from jobpilot.schemas import ParsedJD
from tests.conftest import FakeEmbeddingClient


def test_chunk_markdown_preserves_sections_and_overlaps_long_blocks() -> None:
    """chunk_markdown splits by headings and applies overlap on long sections."""
    long_words = " ".join(f"word{i}" for i in range(45))
    md = f"# Intro\nShort intro.\n\n## Deep Project\n{long_words}\n"

    chunks = chunk_markdown(md, source="profile.md", max_words=20, overlap_words=5)
    assert len(chunks) == 4  # 1 for Intro + 3 overlapping windows for 45 words (step=15)
    assert chunks[0].section == "Intro"
    assert chunks[1].section == "Deep Project"
    assert "word15" in chunks[1].content
    assert "word15" in chunks[2].content  # overlap preserved


def test_load_profile_chunks_raises_when_missing_or_empty(tmp_path: Path) -> None:
    """load_profile_chunks raises ProfileNotFoundError for missing or empty dirs."""
    with pytest.raises(ProfileNotFoundError):
        load_profile_chunks(tmp_path / "nope")

    empty_dir = tmp_path / "profile"
    empty_dir.mkdir()
    with pytest.raises(ProfileNotFoundError):
        load_profile_chunks(empty_dir)


def test_ollama_embedding_client_batch_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OllamaEmbeddingClient parses /api/embed and falls back to /api/embeddings on 404."""
    resp_ok = MagicMock()
    resp_ok.status_code = 200
    resp_ok.raise_for_status.return_value = None
    resp_ok.json.return_value = {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}

    client_ok = MagicMock()
    client_ok.__enter__.return_value = client_ok
    client_ok.__exit__.return_value = None
    client_ok.post.return_value = resp_ok
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_ok))

    embedder = OllamaEmbeddingClient()
    mat = embedder.embed_documents(["a", "b"])
    assert mat.shape == (2, 2)
    assert mat.dtype == np.float32

    # Legacy 404 fallback
    resp_404 = MagicMock()
    resp_404.status_code = 404
    resp_legacy = MagicMock()
    resp_legacy.raise_for_status.return_value = None
    resp_legacy.json.return_value = {"embedding": [0.5, 0.5]}

    client_legacy = MagicMock()
    client_legacy.__enter__.return_value = client_legacy
    client_legacy.__exit__.return_value = None
    client_legacy.post.side_effect = [resp_404, resp_legacy]
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client_legacy))

    vec = embedder.embed_query("hello")
    assert vec.shape == (2,)


def test_retrieval_ranking_and_persistence(tmp_path: Path) -> None:
    """ProfileRetriever persists FAISS index and ranks the matching ML chunk #1."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "projects.md").write_text(
        "# Projects\n"
        "## Payments Ledger\n"
        "Built Java Spring Boot service with PostgreSQL and Kafka.\n\n"
        "## Defect Classifier\n"
        "Fine-tuned PyTorch ResNet-18, exported to ONNX, served via FastAPI and Docker.\n\n"
        "## Lakehouse ELT\n"
        "Built PySpark, dbt, and Airflow 3 medallion pipeline.\n",
        encoding="utf-8",
    )

    store_dir = tmp_path / "vectorstore"
    retriever = ProfileRetriever(FakeEmbeddingClient())
    stats = retriever.reindex(profile_dir, store_dir)

    assert stats.files_indexed == 1
    assert stats.chunks_indexed == 3
    assert (store_dir / "index.faiss").exists()
    assert (store_dir / "chunks.json").exists()

    jd = ParsedJD(
        title="ML Engineer",
        required_skills=["PyTorch", "ONNX", "FastAPI", "Docker"],
        summary="Deploy computer vision models with PyTorch and ONNX.",
    )
    results = retriever.retrieve_for_jd(jd, store_dir, top_k=2)

    assert len(results) == 2
    assert results[0].section == "Defect Classifier"
    assert results[0].score >= results[1].score


def test_retrieve_with_skill_context_excludes_skills_summary_from_narrative(
    tmp_path: Path,
) -> None:
    """skills_summary.md is excluded from narrative chunks but kept for skill matching."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "skills_summary.md").write_text(
        "# Skills\nPython, PyTorch, ONNX, FastAPI, Docker, Kubernetes",
        encoding="utf-8",
    )
    (profile_dir / "projects.md").write_text(
        "# Projects\n## Defect Classifier\nBuilt PyTorch + ONNX Runtime service in FastAPI.",
        encoding="utf-8",
    )

    store_dir = tmp_path / "vectorstore"
    retriever = ProfileRetriever(FakeEmbeddingClient())
    retriever.reindex(profile_dir, store_dir)

    jd = ParsedJD(title="ML Engineer", required_skills=["PyTorch", "ONNX", "Kubernetes"])
    chunks, skill_text = retriever.retrieve_with_skill_context(jd, store_dir, top_k=5)

    assert all(c.source != "skills_summary.md" for c in chunks)
    assert len(chunks) == 1
    assert chunks[0].section == "Defect Classifier"
    assert "Kubernetes" in skill_text


def test_vector_store_errors_on_missing_or_dim_mismatch(tmp_path: Path) -> None:
    """FaissVectorStore raises VectorStoreError when missing or queried with wrong dim."""
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(tmp_path / "missing_store")

    chunk = ProfileChunk(
        chunk_id="a.md#0",
        source="a.md",
        section="Skills",
        content="Python FastAPI",
        chunk_index=0,
    )
    store = FaissVectorStore.from_chunks(
        [chunk],
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        embed_model="fake",
    )
    with pytest.raises(VectorStoreError, match="dim"):
        store.search(np.asarray([1.0, 0.0], dtype=np.float32))
