"""Unit tests for Phase 1 Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from jobpilot.schemas import FitResult, JobPosting, ParsedJD, TailoredBullet, TailoredOutput


def test_parsed_jd_normalizes_skills_and_defaults() -> None:
    """ParsedJD deduplicates skills case-insensitively and sets clean defaults."""
    jd = ParsedJD(
        title="  ML Engineer ",
        company="",
        required_skills=["Python", "python", " FastAPI ", ""],
        nice_to_have_skills=None,  # type: ignore[arg-type]
        experience_level="  Senior ",
        location=None,  # type: ignore[arg-type]
    )

    assert jd.title == "ML Engineer"
    assert jd.company == "Unknown"
    assert jd.location == "Unknown"
    assert jd.experience_level == "senior"
    assert jd.required_skills == ["Python", "FastAPI"]
    assert jd.nice_to_have_skills == []


def test_job_posting_rejects_empty_text() -> None:
    """JobPosting requires non-empty raw_text."""
    with pytest.raises(ValidationError):
        JobPosting(source="inline", source_type="text", raw_text="   ")


def test_fit_result_bounds_score() -> None:
    """FitResult enforces 0..100 score bounds."""
    ok = FitResult(
        score=82.5,
        matched_skills=["Python", "FastAPI", "python"],
        missing_skills=["Kubernetes"],
        reasoning="Strong Python and backend API match.",
    )
    assert ok.matched_skills == ["Python", "FastAPI"]

    with pytest.raises(ValidationError):
        FitResult(score=105.0, reasoning="Out of range")


def test_tailored_output_enforces_bullet_count_and_outreach_word_limit() -> None:
    """TailoredOutput requires 3-5 attributed bullets and <= 120 words in outreach_message."""
    valid = TailoredOutput(
        bullets=[
            TailoredBullet(text="Built RAG service", source_chunk_id="a.md#0"),
            TailoredBullet(text="Cut latency by 30%", source_chunk_id="a.md#0"),
            TailoredBullet(text="Deployed FastAPI microservice", source_chunk_id="a.md#1"),
        ],
        outreach_message="Hi team, I built local RAG pipelines in Python and would love to chat.",
    )
    assert len(valid.bullets) == 3

    with pytest.raises(ValidationError):
        TailoredOutput(
            bullets=[
                TailoredBullet(text="Only one", source_chunk_id="a.md#0"),
                TailoredBullet(text="Two", source_chunk_id="a.md#0"),
            ],
            outreach_message="Short message.",
        )

    too_long = " ".join(["word"] * 121)
    with pytest.raises(ValidationError):
        TailoredOutput(
            bullets=[
                TailoredBullet(text="One", source_chunk_id="a.md#0"),
                TailoredBullet(text="Two", source_chunk_id="a.md#0"),
                TailoredBullet(text="Three", source_chunk_id="a.md#0"),
            ],
            outreach_message=too_long,
        )
