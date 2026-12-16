"""Tailored résumé bullet and outreach generation with per-chunk groundedness checks."""

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass

from jobpilot.llm.base import LLMClient
from jobpilot.llm.router import LLMRouter
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import FitResult, ParsedJD, TailoredOutput

logger = logging.getLogger(__name__)

_METRIC_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:\d[\d,]*\.\d+%?|\d[\d,]*\s*(?:%|k\+?|m\+?|ms|s|x|hrs?|hours?|mins?|minutes?)|\d[\d,]{1,})"
    r"(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]{1,}", flags=re.IGNORECASE)
_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/]{1,}")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "across",
        "after",
        "against",
        "and",
        "applied",
        "architected",
        "automated",
        "based",
        "before",
        "built",
        "compared",
        "created",
        "cutting",
        "deployed",
        "designed",
        "developed",
        "driven",
        "end",
        "engineered",
        "ensuring",
        "experience",
        "for",
        "from",
        "high",
        "implemented",
        "improved",
        "into",
        "led",
        "managed",
        "model",
        "models",
        "over",
        "pipeline",
        "pipelines",
        "platform",
        "production",
        "reduced",
        "role",
        "scalable",
        "service",
        "services",
        "shipped",
        "stack",
        "streamed",
        "strong",
        "system",
        "systems",
        "team",
        "tested",
        "that",
        "the",
        "their",
        "this",
        "through",
        "using",
        "verified",
        "with",
        "worked",
        "wrote",
    }
)

_TAILOR_SYSTEM_PROMPT = """You are a precise career coach writing tailored application materials.
Strict grounding rules (MUST obey):
1. Write 3 to 5 tailored résumé bullets as objects: {"text": "...", "source_chunk_id": "..."}.
2. Each bullet MUST be grounded ONLY in the single chunk matching its `source_chunk_id`.
3. NEVER mix technologies, metrics, or facts from one chunk into a bullet citing another chunk.
4. NEVER invent employers, degrees, projects, tools, metrics, or years not in the chunks.
5. Keep `outreach_message` concise, specific, and strictly UNDER 120 words.
6. Populate `cited_sources` with the exact `chunk_id` values used."""


class HallucinationGuardError(RuntimeError):
    """Raised when generated bullets or outreach fail groundedness verification."""


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """Diagnostics produced by the deterministic per-chunk hallucination guard."""

    is_grounded: bool
    ungrounded_metrics: list[str]
    ungrounded_bullets: list[int]
    issues: list[str]


def _normalize_metric(token: str) -> str:
    return re.sub(r"[\s,]+", "", token).casefold()


def _extract_metrics(text: str) -> list[str]:
    """Extract numeric metrics/units (e.g. 98.40%, 3,000, 59 ms, 20K+) from text."""
    return [_normalize_metric(m.group(0)) for m in _METRIC_RE.finditer(text)]


def _content_tokens(text: str) -> set[str]:
    """Extract normalized non-stopword domain tokens from text."""
    tokens = {m.group(0).casefold() for m in _WORD_RE.finditer(text)}
    return {t for t in tokens if t not in _STOPWORDS and not t.isdigit()}


def _extract_distinctive_terms(text: str) -> set[str]:
    """Extract distinctive technical terms, acronyms, and mixed-case entities."""
    terms: set[str] = set()
    for match in _RAW_TOKEN_RE.finditer(text):
        raw = match.group(0).strip(".,;:")
        if len(raw) < 2:
            continue
        has_upper = any(ch.isupper() for ch in raw)
        has_digit = any(ch.isdigit() for ch in raw)
        has_tech_sym = any(ch in "+#./-" for ch in raw)
        if has_upper or has_digit or has_tech_sym:
            lowered = raw.casefold()
            if lowered not in _STOPWORDS:
                terms.add(lowered)
    return terms


def verify_groundedness(
    output: TailoredOutput,
    chunks: list[RetrievedChunk],
    *,
    min_bullet_overlap: float = 0.25,
) -> GroundingReport:
    """Verify each bullet strictly against its cited ``source_chunk_id``.

    Checks:
    1. Every bullet's ``source_chunk_id`` exists in ``chunks``.
    2. Metrics and domain tokens in bullet ``i`` match ``chunk_map[source_chunk_id]``
       (not the union of all chunks), preventing cross-project attribution bleed.
    3. Distinctive technical/entity terms found in *other* retrieved chunks but absent
       from a bullet's cited ``source_chunk_id`` are rejected.
    4. Metrics in ``outreach_message`` exist in the retrieved narrative chunks.
    """
    chunk_map = {c.chunk_id: c for c in chunks}
    issues: list[str] = []
    ungrounded_metrics: list[str] = []
    ungrounded_bullets: list[int] = []

    distinctive_by_chunk = {
        cid: _extract_distinctive_terms(chunk.content) for cid, chunk in chunk_map.items()
    }

    for idx, bullet in enumerate(output.bullets):
        src_chunk = chunk_map.get(bullet.source_chunk_id)
        if src_chunk is None:
            ungrounded_bullets.append(idx)
            issues.append(
                f"Bullet {idx + 1} cites unknown source_chunk_id '{bullet.source_chunk_id}'."
            )
            continue

        src_normalized = re.sub(r"[\s,]+", "", src_chunk.content).casefold()
        src_tokens = _content_tokens(src_chunk.content)
        src_lower = src_chunk.content.casefold()

        for metric in _extract_metrics(bullet.text):
            if metric not in src_normalized:
                ungrounded_metrics.append(metric)
                if idx not in ungrounded_bullets:
                    ungrounded_bullets.append(idx)
                issues.append(
                    f"Metric '{metric}' in bullet {idx + 1} not found in cited chunk "
                    f"'{bullet.source_chunk_id}'."
                )

        bullet_tokens = _content_tokens(bullet.text)
        if not bullet_tokens:
            if idx not in ungrounded_bullets:
                ungrounded_bullets.append(idx)
            issues.append(f"Bullet {idx + 1} has no verifiable domain tokens.")
            continue

        shared = bullet_tokens & src_tokens
        ratio = len(shared) / len(bullet_tokens)
        if len(shared) < 2 or ratio < min_bullet_overlap:
            if idx not in ungrounded_bullets:
                ungrounded_bullets.append(idx)
            issues.append(
                f"Bullet {idx + 1} has insufficient overlap with '{bullet.source_chunk_id}' "
                f"({len(shared)}/{len(bullet_tokens)} tokens matched)."
            )

        # Catch cross-chunk entity/tech bleed (e.g., attributing ONNX Runtime to Insight Cards)
        other_distinctive: set[str] = set()
        for other_id, other_terms in distinctive_by_chunk.items():
            if other_id != bullet.source_chunk_id:
                other_distinctive |= other_terms

        bullet_distinctive = _extract_distinctive_terms(bullet.text)
        bleed_terms = sorted(
            term
            for term in (bullet_distinctive & other_distinctive)
            if term not in src_tokens and term not in src_lower
        )
        if bleed_terms:
            if idx not in ungrounded_bullets:
                ungrounded_bullets.append(idx)
            issues.append(
                f"Bullet {idx + 1} attributes cross-chunk term(s) {bleed_terms} to "
                f"'{bullet.source_chunk_id}', which does not mention them."
            )

    outreach_corpus = re.sub(
        r"[\s,]+",
        "",
        "\n".join(c.content for c in chunks),
    ).casefold()
    for metric in _extract_metrics(output.outreach_message):
        if metric not in outreach_corpus:
            ungrounded_metrics.append(metric)
            issues.append(
                f"Metric '{metric}' in outreach_message not found in retrieved profile chunks."
            )

    return GroundingReport(
        is_grounded=not issues,
        ungrounded_metrics=ungrounded_metrics,
        ungrounded_bullets=ungrounded_bullets,
        issues=issues,
    )


def generate_tailored_output(
    parsed_jd: ParsedJD,
    fit_result: FitResult,
    chunks: list[RetrievedChunk],
    llm: LLMClient,
) -> TailoredOutput:
    """Generate 3-5 per-chunk grounded résumé bullets and a <=120-word outreach note."""
    if not chunks:
        raise ValueError("Cannot generate tailored output without retrieved profile chunks.")

    chunk_block = "\n\n".join(
        f"chunk_id: {c.chunk_id} | source: {c.source} | section: {c.section}\n{c.content}"
        for c in chunks
    )
    valid_chunk_ids = {c.chunk_id for c in chunks}

    base_prompt = (
        f"Target Role: {parsed_jd.title} at {parsed_jd.company} ({parsed_jd.location})\n"
        f"Matched Skills: {', '.join(fit_result.matched_skills) or 'None'}\n"
        f"Missing Skills (do NOT claim these): {', '.join(fit_result.missing_skills) or 'None'}\n"
        f"Fit Summary: {fit_result.reasoning}\n\n"
        "Retrieved Profile Chunks:\n"
        "---\n"
        f"{chunk_block}\n"
        "---"
    )

    current_prompt = base_prompt
    last_report: GroundingReport | None = None
    skill_total = len(parsed_jd.required_skills) + len(parsed_jd.nice_to_have_skills)
    ctx_mgr = (
        llm.context(
            stage="tailor",
            skill_count=skill_total,
            deterministic_score=fit_result.deterministic_score,
        )
        if isinstance(llm, LLMRouter)
        else nullcontext()
    )

    with ctx_mgr:
        for attempt in range(2):
            output, resp = llm.generate_structured(
                current_prompt,
                TailoredOutput,
                system_prompt=_TAILOR_SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=1024,
            )
            report = verify_groundedness(output, chunks)
            if report.is_grounded:
                bullet_sources = [
                    b.source_chunk_id
                    for b in output.bullets
                    if b.source_chunk_id in valid_chunk_ids
                ]
                cited = list(dict.fromkeys(bullet_sources))
                logger.info(
                    "Generated %d grounded bullets (%d outreach words) via %s/%s",
                    len(output.bullets),
                    len(output.outreach_message.split()),
                    resp.provider,
                    resp.model,
                )
                return output.model_copy(update={"cited_sources": cited})

            last_report = report
            logger.warning(
                "Hallucination guard flagged output on attempt %d/2: %s",
                attempt + 1,
                "; ".join(report.issues),
            )
            if attempt == 0:
                current_prompt = (
                    f"{base_prompt}\n\n"
                    "CRITICAL CORRECTION: Your previous output failed per-chunk attribution:\n"
                    + "\n".join(f"- {issue}" for issue in report.issues)
                    + "\nRewrite all 3-5 bullets so EVERY bullet uses ONLY facts, tools, and "
                    "metrics explicitly present in its own `source_chunk_id`."
                )

        if isinstance(llm, LLMRouter) and llm.can_escalate_guard_failure:
            logger.warning(
                "Escalating tailoring to cloud after local hallucination-guard failure."
            )
            esc_output, esc_resp = llm.generate_structured_cloud_escalation(
                current_prompt,
                TailoredOutput,
                system_prompt=_TAILOR_SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=1024,
                reason="hallucination_guard_failure",
            )
            esc_report = verify_groundedness(esc_output, chunks)
            if esc_report.is_grounded:
                bullet_sources = [
                    b.source_chunk_id
                    for b in esc_output.bullets
                    if b.source_chunk_id in valid_chunk_ids
                ]
                logger.info(
                    "Cloud escalation produced %d grounded bullets via %s/%s",
                    len(esc_output.bullets),
                    esc_resp.provider,
                    esc_resp.model,
                )
                return esc_output.model_copy(
                    update={"cited_sources": list(dict.fromkeys(bullet_sources))}
                )
            last_report = esc_report

    issues_summary = "; ".join(last_report.issues) if last_report else "Unknown grounding error"
    raise HallucinationGuardError(
        f"Tailored output failed hallucination guard after 2 attempts: {issues_summary}"
    )
