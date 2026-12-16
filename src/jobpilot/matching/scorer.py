"""Candidate-to-job fit scoring combining deterministic skill overlap and LLM judgement.

Fit Score Formula
-----------------
Let ``R`` be the number of ``required_skills`` and ``N`` be the number of
``nice_to_have_skills`` in the parsed job description, and let ``R_hit`` and
``N_hit`` be the counts matched against the candidate profile:

* Required ratio ``r = R_hit / R`` (if ``R > 0``)
* Nice-to-have ratio ``n = N_hit / N`` (if ``N > 0``)

Deterministic skill-overlap score ``S_det`` (0-100):

* If ``R > 0`` and ``N > 0``: ``S_det = 100 * (0.80 * r + 0.20 * n)``
* If ``R > 0`` and ``N == 0``: ``S_det = 100 * r``
* If ``R == 0`` and ``N > 0``: ``S_det = 100 * n``
* If ``R == 0`` and ``N == 0``: ``S_det = 50.0`` (neutral fallback)

Combined fit score ``S_fit`` (0-100):

* If ``R + N > 0``: ``S_fit = round(clamp(0.55 * S_det + 0.45 * S_llm, 0, 100), 1)``
* If ``R + N == 0``: ``S_fit = round(clamp(S_llm, 0, 100), 1)``
"""

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass

from pydantic import BaseModel, Field

from jobpilot.llm.base import LLMClient
from jobpilot.llm.router import LLMRouter
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import FitResult, ParsedJD

logger = logging.getLogger(__name__)

_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python",),
    "java": ("java",),
    "javascript": ("javascript", "js", "node.js", "nodejs"),
    "typescript": ("typescript", "ts"),
    "node.js": ("node.js", "nodejs", "node"),
    "react": ("react", "react 18", "reactjs"),
    "fastapi": ("fastapi",),
    "spring boot": ("spring boot", "springboot"),
    "postgresql": ("postgresql", "postgres"),
    "sql": ("sql", "postgresql", "t-sql", "ms sql server", "sqlite", "duckdb"),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "pytorch": ("pytorch", "torch"),
    "tensorflow": ("tensorflow", "keras"),
    "kubernetes": ("kubernetes", "k8s"),
    "docker": ("docker",),
    "aws": ("aws", "amazon web services", "aws bedrock", "aws lambda"),
    "kafka": ("kafka", "apache kafka"),
    "apache kafka": ("apache kafka", "kafka"),
    "spark": ("spark", "pyspark", "apache spark"),
    "pyspark": ("pyspark", "apache spark", "spark"),
    "airflow": ("airflow", "apache airflow"),
    "c++": ("c++", "cpp"),
    "rag": ("rag", "retrieval-augmented generation", "hybrid retrieval"),
    "llm": ("llm", "llms", "large language model", "large language models"),
    "vector database": ("qdrant", "chromadb", "faiss", "opensearch", "vector"),
}

_FIT_SYSTEM_PROMPT = """You are a rigorous technical recruiter evaluating candidate fit.
Base your assessment strictly on the provided retrieved profile chunks.
Rules:
- Score fit from 0 to 100 based on experience depth, seniority match, and domain alignment.
- Only include a skill in `semantic_matched_skills` if it is in the JD skill lists AND
  genuinely supported by the retrieved chunks (e.g. Qdrant supports "vector database").
- Keep `reasoning` concise (2-3 factual sentences) citing projects or roles from the chunks."""


class _LLMFitJudgement(BaseModel):
    """Internal structured output schema for LLM fit judgement."""

    llm_score: float = Field(..., ge=0.0, le=100.0)
    semantic_matched_skills: list[str] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=1)


@dataclass(frozen=True, slots=True)
class DeterministicOverlap:
    """Result of deterministic skill-overlap scoring."""

    score: float
    matched_skills: list[str]
    missing_skills: list[str]


def _skill_matches_text(skill: str, normalized_text: str) -> bool:
    """Return True if ``skill`` or a known alias appears as a whole token in ``normalized_text``."""
    canonical = " ".join(skill.casefold().split())
    if not canonical:
        return False
    variants = _SKILL_ALIASES.get(canonical, (canonical,))
    for variant in variants:
        pattern = rf"(?<![a-z0-9_]){re.escape(variant)}(?![a-z0-9_])"
        if re.search(pattern, normalized_text):
            return True
    return False


def compute_deterministic_fit(parsed_jd: ParsedJD, profile_text: str) -> DeterministicOverlap:
    """Compute deterministic skill-overlap score (0-100) and matched/missing lists."""
    normalized_text = " ".join(profile_text.casefold().split())

    req_hits: list[str] = []
    req_misses: list[str] = []
    for skill in parsed_jd.required_skills:
        if _skill_matches_text(skill, normalized_text):
            req_hits.append(skill)
        else:
            req_misses.append(skill)

    nice_hits: list[str] = []
    nice_misses: list[str] = []
    for skill in parsed_jd.nice_to_have_skills:
        if _skill_matches_text(skill, normalized_text):
            nice_hits.append(skill)
        else:
            nice_misses.append(skill)

    r_total = len(parsed_jd.required_skills)
    n_total = len(parsed_jd.nice_to_have_skills)

    if r_total > 0 and n_total > 0:
        score = 100.0 * (0.80 * (len(req_hits) / r_total) + 0.20 * (len(nice_hits) / n_total))
    elif r_total > 0:
        score = 100.0 * (len(req_hits) / r_total)
    elif n_total > 0:
        score = 100.0 * (len(nice_hits) / n_total)
    else:
        score = 50.0

    matched = _dedupe_preserve(req_hits + nice_hits)
    matched_keys = {s.casefold() for s in matched}
    missing = [
        s for s in _dedupe_preserve(req_misses + nice_misses) if s.casefold() not in matched_keys
    ]

    return DeterministicOverlap(
        score=round(min(100.0, max(0.0, score)), 1),
        matched_skills=matched,
        missing_skills=missing,
    )


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def score_fit(
    parsed_jd: ParsedJD,
    chunks: list[RetrievedChunk],
    llm: LLMClient,
    *,
    extra_profile_text: str | None = None,
) -> FitResult:
    """Combine deterministic skill-overlap with LLM judgement into a ``FitResult``."""
    if not chunks:
        raise ValueError("At least one retrieved profile chunk is required to score fit.")

    retrieved_text = "\n\n".join(
        f"[{c.chunk_id}] (score={c.score:.3f}, source={c.source})\n{c.content}"
        for c in chunks
    )
    deterministic_corpus = (
        f"{retrieved_text}\n\n{extra_profile_text}" if extra_profile_text else retrieved_text
    )
    overlap = compute_deterministic_fit(parsed_jd, deterministic_corpus)

    prompt = (
        f"Job Title: {parsed_jd.title}\n"
        f"Company: {parsed_jd.company}\n"
        f"Experience Level: {parsed_jd.experience_level}\n"
        f"Required Skills: {', '.join(parsed_jd.required_skills) or 'None listed'}\n"
        f"Nice-to-Have Skills: {', '.join(parsed_jd.nice_to_have_skills) or 'None listed'}\n"
        f"Summary: {parsed_jd.summary or 'N/A'}\n\n"
        f"Deterministic Skill Overlap: {overlap.score:.1f}/100\n"
        f"Deterministic Matched: {', '.join(overlap.matched_skills) or 'None'}\n"
        f"Deterministic Missing: {', '.join(overlap.missing_skills) or 'None'}\n\n"
        "Retrieved Candidate Profile Chunks:\n"
        "---\n"
        f"{retrieved_text}\n"
        "---"
    )

    all_jd_skills = _dedupe_preserve(parsed_jd.required_skills + parsed_jd.nice_to_have_skills)
    ctx_mgr = (
        llm.context(
            stage="score",
            skill_count=len(all_jd_skills),
            deterministic_score=overlap.score,
        )
        if isinstance(llm, LLMRouter)
        else nullcontext()
    )
    with ctx_mgr:
        judgement, resp = llm.generate_structured(
            prompt,
            _LLMFitJudgement,
            system_prompt=_FIT_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=768,
        )

    jd_skill_lookup = {s.casefold(): s for s in all_jd_skills}
    merged_matched = list(overlap.matched_skills)
    matched_keys = {s.casefold() for s in merged_matched}

    for candidate in judgement.semantic_matched_skills:
        key = candidate.strip().casefold()
        if key in jd_skill_lookup and key not in matched_keys:
            merged_matched.append(jd_skill_lookup[key])
            matched_keys.add(key)

    final_missing = [s for s in all_jd_skills if s.casefold() not in matched_keys]

    has_listed_skills = bool(all_jd_skills)
    if has_listed_skills:
        combined = 0.55 * overlap.score + 0.45 * judgement.llm_score
    else:
        combined = judgement.llm_score
    final_score = round(min(100.0, max(0.0, combined)), 1)

    logger.info(
        "Scored fit for '%s': combined=%.1f (det=%.1f, llm=%.1f) via %s/%s",
        parsed_jd.title,
        final_score,
        overlap.score,
        judgement.llm_score,
        resp.provider,
        resp.model,
    )

    return FitResult(
        score=final_score,
        matched_skills=merged_matched,
        missing_skills=final_missing,
        reasoning=judgement.reasoning,
        deterministic_score=overlap.score,
        llm_score=round(judgement.llm_score, 1),
    )
