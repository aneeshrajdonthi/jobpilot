"""Unit tests for rule-based LLMRouter and local->cloud escalation."""

from __future__ import annotations

import json
import logging

import pytest

from jobpilot.generation import generate_tailored_output
from jobpilot.llm import LLMRouter, RouterConfig
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import FitResult, ParsedJD
from tests.conftest import FakeLLMClient


def test_router_rules_and_cloud_share_metrics(caplog: pytest.LogCaptureFixture) -> None:
    """LLMRouter routes simple calls locally and escalates on length, skills, or ambiguous fit."""
    local = FakeLLMClient(["local ok", "local ok"], model="qwen3.5:4b")
    cloud = FakeLLMClient(["cloud len", "cloud skills", "cloud fit"], model="gpt-4o-mini")
    router = LLMRouter(
        local_client=local,
        cloud_client=cloud,
        config=RouterConfig(
            max_local_chars=50,
            max_local_skills=5,
            ambiguous_fit_low=45.0,
            ambiguous_fit_high=65.0,
        ),
    )

    with caplog.at_level(logging.INFO):
        r1 = router.generate("short prompt")
        assert r1.content == "local ok"

        r2 = router.generate("x" * 60)
        assert r2.content == "cloud len"

        with router.context(stage="score", input_chars=20, skill_count=8):
            r3 = router.generate("score skills")
            assert r3.content == "cloud skills"

        with router.context(stage="score", input_chars=20, skill_count=3, deterministic_score=55.0):
            r4 = router.generate("ambiguous fit")
            assert r4.content == "cloud fit"

    assert router.total_calls == 4
    assert router.local_calls == 1
    assert router.cloud_calls == 3
    assert router.cloud_share == pytest.approx(0.75)
    assert "Router decision" in caplog.text


def test_router_length_rule_ignores_chunk_heavy_stage_prompts() -> None:
    """Score/tailor prompts embed profile chunks; their length must not trigger escalation."""
    local = FakeLLMClient(["local score", "local tailor"], model="qwen3.5:4b")
    cloud = FakeLLMClient(["should not be used"], model="gpt-4o-mini")
    router = LLMRouter(
        local_client=local,
        cloud_client=cloud,
        config=RouterConfig(max_local_chars=50),
    )

    long_prompt = "chunk text " * 100  # far above max_local_chars
    with router.context(stage="score", skill_count=3, deterministic_score=90.0):
        assert router.generate(long_prompt).content == "local score"
    with router.context(stage="tailor", skill_count=3, deterministic_score=90.0):
        assert router.generate(long_prompt).content == "local tailor"

    assert router.cloud_calls == 0
    assert all(d.reason == "default_local" for d in router.decisions)


def test_router_counts_local_structured_failures_even_when_cloud_rescues() -> None:
    """invalid-JSON metrics must reflect local failures, not be hidden by escalation."""
    valid_jd = json.dumps({"title": "SDE", "company": "Acme", "required_skills": ["Python"]})
    local = FakeLLMClient(["bad json", "still bad", valid_jd], model="qwen3.5:4b")
    cloud = FakeLLMClient([valid_jd], model="gpt-4o-mini")
    router = LLMRouter(local_client=local, cloud_client=cloud)

    router.generate_structured("Parse JD one", ParsedJD)  # local fails twice -> cloud
    router.generate_structured("Parse JD two", ParsedJD)  # local succeeds

    assert router.structured_calls == 2
    assert router.structured_failures == 1
    router.reset_metrics()
    assert (router.structured_calls, router.structured_failures) == (0, 0)


def test_router_stays_local_when_cloud_unavailable() -> None:
    """When cloud_client is None, escalation rules fall back cleanly to local."""
    local = FakeLLMClient(["local fallback"], model="qwen3.5:4b")
    router = LLMRouter(
        local_client=local,
        cloud_client=None,
        config=RouterConfig(max_local_chars=10),
    )

    res = router.generate("this prompt is longer than ten characters")
    assert res.content == "local fallback"
    assert router.cloud_calls == 0
    assert "cloud_unavailable" in router.decisions[0].reason


def test_router_escalates_on_structured_output_failure() -> None:
    """If local fails JSON twice (StructuredOutputError), router escalates to cloud."""
    local = FakeLLMClient(["bad json", "still bad"], model="qwen3.5:4b")
    valid_jd = json.dumps(
        {
            "title": "AI Engineer",
            "company": "Acme",
            "required_skills": ["Python"],
            "nice_to_have_skills": [],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Build AI systems.",
        }
    )
    cloud = FakeLLMClient([valid_jd], model="gpt-4o-mini")
    router = LLMRouter(local_client=local, cloud_client=cloud)

    parsed, resp = router.generate_structured("Parse short JD", ParsedJD)
    assert parsed.title == "AI Engineer"
    assert resp.model == "gpt-4o-mini"
    assert router.decisions[0].reason == "local_structured_output_failure"
    assert router.decisions[0].target == "cloud"


def test_router_escalates_on_hallucination_guard_failure() -> None:
    """When local output fails hallucination guard, generate_tailored_output escalates to cloud."""
    chunks = [
        RetrievedChunk(
            chunk_id="proj.md#0",
            source="proj.md",
            section="Defect Classifier",
            content="Fine-tuned ResNet-18 in PyTorch to 98.40% accuracy, served via FastAPI.",
            score=0.9,
        )
    ]
    jd = ParsedJD(title="ML Engineer", company="Acme", required_skills=["PyTorch", "FastAPI"])
    fit = FitResult(score=90.0, matched_skills=["PyTorch", "FastAPI"], reasoning="Good match.")

    bad_local = json.dumps(
        {
            "bullets": [
                {
                    "text": "Trained GPT-5 cluster with 99.9% savings.",
                    "source_chunk_id": "proj.md#0",
                },
                {"text": "Built FastAPI service in PyTorch.", "source_chunk_id": "proj.md#0"},
                {
                    "text": "Fine-tuned ResNet-18 to 98.40% accuracy.",
                    "source_chunk_id": "proj.md#0",
                },
            ],
            "outreach_message": "Hi team, I built FastAPI and PyTorch systems.",
        }
    )
    good_cloud = json.dumps(
        {
            "bullets": [
                {
                    "text": "Fine-tuned ResNet-18 in PyTorch achieving 98.40% accuracy.",
                    "source_chunk_id": "proj.md#0",
                },
                {
                    "text": "Served ResNet-18 PyTorch predictions via FastAPI.",
                    "source_chunk_id": "proj.md#0",
                },
                {
                    "text": "Delivered PyTorch image classification model with 98.40% accuracy.",
                    "source_chunk_id": "proj.md#0",
                },
            ],
            "outreach_message": (
                "Hi Acme, I fine-tuned ResNet-18 in PyTorch and served it via FastAPI."
            ),
        }
    )

    local = FakeLLMClient([bad_local, bad_local], model="qwen3.5:4b")
    cloud = FakeLLMClient([good_cloud], model="gpt-4o-mini")
    router = LLMRouter(local_client=local, cloud_client=cloud)

    out = generate_tailored_output(jd, fit, chunks, router)
    assert len(out.bullets) == 3
    assert any(
        d.reason == "hallucination_guard_failure" and d.target == "cloud"
        for d in router.decisions
    )
