"""Unit tests for tailored bullet/outreach generation and per-chunk hallucination guard."""

from __future__ import annotations

import json

import pytest

from jobpilot.generation import (
    HallucinationGuardError,
    generate_tailored_output,
    verify_groundedness,
)
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import FitResult, ParsedJD, TailoredBullet, TailoredOutput
from tests.conftest import FakeLLMClient


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="projects_ai_ml.md#3",
            source="projects_ai_ml.md",
            section="Sample Defect Classifier",
            content=(
                "Fine-tuned ResNet-18 in PyTorch on 1,800 images achieving 98.40% test accuracy "
                "and 0.9926 macro F1; served via FastAPI and ONNX Runtime in Docker at p50 59 ms."
            ),
            score=0.92,
        ),
        RetrievedChunk(
            chunk_id="resume_work_experience.md#0",
            source="resume_work_experience.md",
            section="AI Engineer | Northwind Systems Pvt. Ltd.",
            content=(
                "Built a CTO-sponsored serverless knowledge-retention platform: AWS Step Functions "
                "orchestrate AWS Lambda, Amazon Transcribe, and AWS Bedrock to turn expert "
                "interviews into Insight Cards indexed in OpenSearch; led an employee super-app "
                "for ~3,000 employees."
            ),
            score=0.88,
        ),
    ]


def test_verify_groundedness_accepts_per_chunk_grounded_and_flags_fake_metrics() -> None:
    """verify_groundedness passes verified per-chunk facts and catches fake metrics."""
    chunks = _sample_chunks()
    grounded = TailoredOutput(
        bullets=[
            TailoredBullet(
                text=(
                    "Fine-tuned ResNet-18 in PyTorch to 98.40% test accuracy and served via "
                    "FastAPI + ONNX Runtime at p50 59 ms."
                ),
                source_chunk_id="projects_ai_ml.md#3",
            ),
            TailoredBullet(
                text=(
                    "Built a serverless AWS Bedrock, Step Functions, Lambda, and OpenSearch "
                    "knowledge-retention platform at Northwind Systems."
                ),
                source_chunk_id="resume_work_experience.md#0",
            ),
            TailoredBullet(
                text="Led full-stack delivery of an internal super-app used by 3,000 employees.",
                source_chunk_id="resume_work_experience.md#0",
            ),
        ],
        outreach_message=(
            "Hi team, at Northwind Systems I built an AWS Bedrock and OpenSearch pipeline and "
            "deployed a PyTorch + ONNX Runtime classifier via FastAPI at 59 ms p50."
        ),
        cited_sources=["projects_ai_ml.md#3", "resume_work_experience.md#0"],
    )
    assert verify_groundedness(grounded, chunks).is_grounded

    hallucinated = TailoredOutput(
        bullets=[
            TailoredBullet(
                text="Fine-tuned ResNet-18 in PyTorch achieving 99.9% accuracy and 65% savings.",
                source_chunk_id="projects_ai_ml.md#3",
            ),
            TailoredBullet(
                text="Architected quantum blockchain compiler at NASA for orbital telemetry.",
                source_chunk_id="projects_ai_ml.md#3",
            ),
            TailoredBullet(
                text="Built an AWS Bedrock and OpenSearch platform at Northwind Systems.",
                source_chunk_id="unknown_chunk#9",
            ),
        ],
        outreach_message="Hi team, I managed 500 engineers at Google.",
        cited_sources=["projects_ai_ml.md#3"],
    )
    report = verify_groundedness(hallucinated, chunks)
    assert not report.is_grounded
    assert "99.9%" in report.ungrounded_metrics
    assert "65%" in report.ungrounded_metrics
    assert "500" in report.ungrounded_metrics
    assert 0 in report.ungrounded_bullets
    assert 1 in report.ungrounded_bullets
    assert 2 in report.ungrounded_bullets


def test_regression_onnx_runtime_cross_chunk_mixup_is_caught() -> None:
    """Regression: attributing ONNX Runtime to Insight Cards chunk fails per-chunk guard."""
    chunks = _sample_chunks()
    mixed_output = TailoredOutput(
        bullets=[
            TailoredBullet(
                text=(
                    "Deployed ONNX Runtime inside the CTO-sponsored Northwind Systems "
                    "Insight Cards platform using AWS Bedrock and OpenSearch."
                ),
                source_chunk_id="resume_work_experience.md#0",
            ),
            TailoredBullet(
                text=(
                    "Fine-tuned ResNet-18 in PyTorch on 1,800 images and served via "
                    "FastAPI + ONNX Runtime in Docker at p50 59 ms."
                ),
                source_chunk_id="projects_ai_ml.md#3",
            ),
            TailoredBullet(
                text="Led an employee super-app used by ~3,000 employees.",
                source_chunk_id="resume_work_experience.md#0",
            ),
        ],
        outreach_message=(
            "Hi team, I built AWS Bedrock + OpenSearch workflows and PyTorch ONNX Runtime APIs."
        ),
    )

    report = verify_groundedness(mixed_output, chunks)
    assert not report.is_grounded
    assert 0 in report.ungrounded_bullets
    assert any("cross-chunk" in issue for issue in report.issues)


def test_generate_tailored_output_retries_on_hallucination_and_succeeds() -> None:
    """generate_tailored_output retries once when ungrounded claims are detected."""
    chunks = _sample_chunks()
    jd = ParsedJD(title="ML Engineer", company="Acme", required_skills=["PyTorch", "FastAPI"])
    fit = FitResult(
        score=88.0,
        matched_skills=["PyTorch", "FastAPI"],
        missing_skills=[],
        reasoning="Strong PyTorch and FastAPI production match.",
    )

    bad_json = json.dumps(
        {
            "bullets": [
                {
                    "text": (
                        "Fine-tuned PyTorch ResNet-18 achieving 85% speedups across 900 servers."
                    ),
                    "source_chunk_id": "projects_ai_ml.md#3",
                },
                {
                    "text": "Built AWS Bedrock and OpenSearch platform at Northwind Systems.",
                    "source_chunk_id": "resume_work_experience.md#0",
                },
                {
                    "text": "Led super-app for 3,000 employees.",
                    "source_chunk_id": "resume_work_experience.md#0",
                },
            ],
            "outreach_message": "Hi team, I deployed FastAPI + PyTorch models in production.",
            "cited_sources": ["projects_ai_ml.md#3"],
        }
    )
    good_json = json.dumps(
        {
            "bullets": [
                {
                    "text": (
                        "Fine-tuned PyTorch ResNet-18 on 1,800 images to 98.40% accuracy, "
                        "served via FastAPI + ONNX Runtime at 59 ms p50."
                    ),
                    "source_chunk_id": "projects_ai_ml.md#3",
                },
                {
                    "text": (
                        "Built an AWS Bedrock, Step Functions, Lambda, and OpenSearch "
                        "knowledge-retention platform at Northwind Systems."
                    ),
                    "source_chunk_id": "resume_work_experience.md#0",
                },
                {
                    "text": "Led architecture of an employee super-app serving 3,000 employees.",
                    "source_chunk_id": "resume_work_experience.md#0",
                },
            ],
            "outreach_message": (
                "Hi team, I built AWS Bedrock + OpenSearch retrieval pipelines at Northwind "
                "Systems and deployed a PyTorch + ONNX Runtime service in FastAPI at 59 ms p50."
            ),
            "cited_sources": ["projects_ai_ml.md#3", "resume_work_experience.md#0"],
        }
    )
    llm = FakeLLMClient([bad_json, good_json])

    result = generate_tailored_output(jd, fit, chunks, llm)
    assert len(result.bullets) == 3
    assert "98.40%" in result.bullets[0].text
    assert result.bullets[0].source_chunk_id == "projects_ai_ml.md#3"
    assert len(llm.calls) == 2
    assert "CRITICAL CORRECTION" in llm.calls[1]["prompt"]


def test_generate_tailored_output_raises_if_hallucination_persists() -> None:
    """generate_tailored_output raises HallucinationGuardError after retry fails."""
    chunks = _sample_chunks()
    jd = ParsedJD(title="ML Engineer", company="Acme")
    fit = FitResult(score=80.0, reasoning="Good match.")

    bad = json.dumps(
        {
            "bullets": [
                {
                    "text": "Scaled distributed TensorRT cluster across 250 GPUs with 78% load.",
                    "source_chunk_id": "projects_ai_ml.md#3",
                },
                {
                    "text": "Built AWS Bedrock and OpenSearch platform at Northwind Systems.",
                    "source_chunk_id": "resume_work_experience.md#0",
                },
                {
                    "text": "Led super-app for 3,000 employees.",
                    "source_chunk_id": "resume_work_experience.md#0",
                },
            ],
            "outreach_message": "Hello, I built TensorRT systems.",
            "cited_sources": ["projects_ai_ml.md#3"],
        }
    )
    llm = FakeLLMClient([bad, bad])

    with pytest.raises(HallucinationGuardError, match="hallucination guard"):
        generate_tailored_output(jd, fit, chunks, llm)
