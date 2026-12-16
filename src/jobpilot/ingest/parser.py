"""Structured job description parsing powered by LLMClient."""

from __future__ import annotations

import logging
from contextlib import nullcontext

from jobpilot.llm.base import LLMClient
from jobpilot.llm.router import LLMRouter
from jobpilot.schemas import JobPosting, ParsedJD

logger = logging.getLogger(__name__)

_MAX_JD_CHARS = 16000

_SYSTEM_PROMPT = """You are an accurate job-description extraction assistant.
Extract structured details strictly from the provided job posting text.
Rules:
- Extract only skills explicitly mentioned in the posting; do NOT invent skills.
- Put mandatory qualifications in `required_skills` and bonus ones in `nice_to_have_skills`.
- Normalize `experience_level` to one of: intern, entry, mid, senior, staff, lead, or unknown.
- Use "Unknown" if company or location is not stated.
- Keep `summary` to 1-2 factual sentences."""


def parse_jd(posting: JobPosting, llm: LLMClient) -> ParsedJD:
    """Parse a raw ``JobPosting`` into a validated ``ParsedJD`` schema."""
    text = posting.raw_text
    if len(text) > _MAX_JD_CHARS:
        logger.warning(
            "Truncating JD from %d to %d characters to fit local model context.",
            len(text),
            _MAX_JD_CHARS,
        )
        text = text[:_MAX_JD_CHARS]

    title_hint = f"Page Title Hint: {posting.page_title}\n" if posting.page_title else ""
    prompt = (
        f"{title_hint}"
        f"Source Type: {posting.source_type}\n"
        "Job Description:\n"
        "---\n"
        f"{text}\n"
        "---"
    )

    ctx_mgr = (
        llm.context(stage="parse", input_chars=len(posting.raw_text))
        if isinstance(llm, LLMRouter)
        else nullcontext()
    )
    with ctx_mgr:
        parsed, llm_resp = llm.generate_structured(
            prompt,
            ParsedJD,
            system_prompt=_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=1024,
        )
    logger.info(
        "Parsed JD '%s' at '%s' (%d required, %d nice-to-have skills) via %s/%s in %.0fms",
        parsed.title,
        parsed.company,
        len(parsed.required_skills),
        len(parsed.nice_to_have_skills),
        llm_resp.provider,
        llm_resp.model,
        llm_resp.latency_ms,
    )
    return parsed
