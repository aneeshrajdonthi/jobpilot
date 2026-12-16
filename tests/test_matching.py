"""Unit tests for deterministic and combined fit scoring."""

from __future__ import annotations

import json

import pytest

from jobpilot.matching import compute_deterministic_fit, score_fit
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import ParsedJD
from tests.conftest import FakeLLMClient


def test_deterministic_fit_full_zero_and_weighted_overlap() -> None:
    """Verify deterministic score formula across 100%, 0%, and 80/20 weighted matches."""
    jd = ParsedJD(
        title="ML Engineer",
        required_skills=["Python", "PyTorch", "FastAPI", "Kubernetes"],
        nice_to_have_skills=["Docker", "ONNX"],
    )

    full = compute_deterministic_fit(
        jd,
        "Built Python PyTorch FastAPI services with k8s, Docker, and ONNX.",
    )
    assert full.score == 100.0
    assert full.missing_skills == []

    none = compute_deterministic_fit(jd, "Managed spreadsheets and marketing campaigns.")
    assert none.score == 0.0
    assert len(none.missing_skills) == 6

    # 2/4 required (0.5 * 80 = 40) + 1/2 nice-to-have (0.5 * 20 = 10) => 50.0
    partial = compute_deterministic_fit(jd, "Python and FastAPI backend with Docker.")
    assert partial.score == pytest.approx(50.0)
    assert partial.matched_skills == ["Python", "FastAPI", "Docker"]
    assert partial.missing_skills == ["PyTorch", "Kubernetes", "ONNX"]


def test_deterministic_fit_boundary_and_empty_skill_edge_cases() -> None:
    """Ensure Java != JavaScript, R != React, and empty skill lists fall back cleanly."""
    jd = ParsedJD(
        title="Software Engineer",
        required_skills=["Java", "R", "C++"],
        nice_to_have_skills=[],
    )
    overlap = compute_deterministic_fit(jd, "Built React and JavaScript apps with C++ modules.")
    assert overlap.matched_skills == ["C++"]
    assert overlap.missing_skills == ["Java", "R"]
    assert overlap.score == pytest.approx(33.3)

    empty_jd = ParsedJD(title="Generalist Engineer")
    empty_overlap = compute_deterministic_fit(empty_jd, "Python FastAPI")
    assert empty_overlap.score == 50.0


def test_score_fit_combines_deterministic_and_llm_scores() -> None:
    """score_fit blends 0.55*det + 0.45*llm and filters semantic matches to JD skills."""
    jd = ParsedJD(
        title="AI Engineer",
        required_skills=["Python", "Distributed Systems"],
        nice_to_have_skills=["Kubernetes"],
    )
    chunks = [
        RetrievedChunk(
            chunk_id="projects.md#0",
            source="projects.md",
            section="Incident Resolution",
            content="Built Python + Kafka event-driven pipeline deployed on Kubernetes.",
            score=0.91,
        )
    ]
    # Deterministic matches Python & Kubernetes: R_hit=1/2 (40) + N_hit=1/1 (20) => det=60.0
    # LLM gives llm_score=90.0 and confirms "Distributed Systems" via Kafka; bogus "Rust" ignored
    llm = FakeLLMClient(
        [
            json.dumps(
                {
                    "llm_score": 90.0,
                    "semantic_matched_skills": ["Distributed Systems", "Rust"],
                    "reasoning": "Strong Python, Kafka event-driven, and Kubernetes match.",
                }
            )
        ]
    )

    result = score_fit(jd, chunks, llm)
    # 0.55 * 60.0 + 0.45 * 90.0 = 33.0 + 40.5 = 73.5
    assert result.deterministic_score == pytest.approx(60.0)
    assert result.llm_score == pytest.approx(90.0)
    assert result.score == pytest.approx(73.5)
    assert result.matched_skills == ["Python", "Kubernetes", "Distributed Systems"]
    assert result.missing_skills == []
