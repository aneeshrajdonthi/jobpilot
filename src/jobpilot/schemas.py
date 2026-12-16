"""Core Pydantic v2 data schemas for JobPilot."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceType = Literal["text", "file", "url"]


class ApplicationStatus(StrEnum):
    """Lifecycle states for a tracked job application."""

    SAVED = "saved"
    APPLIED = "applied"
    INTERVIEW = "interview"
    OFFER = "offer"
    REJECTED = "rejected"


class ResumeVariant(StrEnum):
    """The 6 targeted résumé tracks in the candidate profile."""

    AI_ENGINEER = "ai_engineer"
    ML_ENGINEER = "ml_engineer"
    BACKEND_ENGINEER = "backend_engineer"
    DATA_ENGINEER = "data_engineer"
    DATA_SCIENTIST = "data_scientist"
    SDE_1 = "sde_1"


class TaskStatus(StrEnum):
    """Execution states for asynchronous background match tasks."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _clean_text(value: str | None, *, default: str = "") -> str:
    """Normalize whitespace and fall back to default if empty."""
    if value is None:
        return default
    cleaned = " ".join(value.split()).strip()
    return cleaned or default


def _dedupe_skills(skills: list[str]) -> list[str]:
    """Strip, drop blanks, and deduplicate skills case-insensitively."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in skills:
        cleaned = " ".join(raw.split()).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


class JobPosting(BaseModel):
    """Raw ingested job posting prior to structured LLM extraction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(..., min_length=1, description="Origin URL, file path, or 'inline'")
    source_type: SourceType = Field(..., description="How the job posting was ingested")
    raw_text: str = Field(..., min_length=1, description="Extracted plain-text job description")
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    page_title: str | None = Field(default=None, description="Optional HTML <title> hint")


class ParsedJD(BaseModel):
    """Structured representation of a parsed job description."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1, description="Normalized job title")
    company: str = Field(default="Unknown", description="Hiring company name")
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    experience_level: str = Field(default="unknown", description="e.g. entry, mid, senior, staff")
    location: str = Field(default="Unknown", description="Work location or remote policy")
    summary: str = Field(default="", description="Concise 1-2 sentence role summary")

    @field_validator("company", "location", mode="before")
    @classmethod
    def _default_unknown(cls, value: str | None) -> str:
        return _clean_text(value, default="Unknown")

    @field_validator("experience_level", mode="before")
    @classmethod
    def _normalize_experience(cls, value: str | None) -> str:
        return _clean_text(value, default="unknown").lower()

    @field_validator("required_skills", "nice_to_have_skills", mode="before")
    @classmethod
    def _normalize_skills(cls, value: list[str] | None) -> list[str]:
        if value is None:
            return []
        return _dedupe_skills([str(item) for item in value])


class FitResult(BaseModel):
    """Candidate-to-job fit score and skill-gap explanation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    score: float = Field(..., ge=0.0, le=100.0, description="Overall fit score (0-100)")
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=1, description="Short grounded explanation of fit")
    deterministic_score: float | None = Field(default=None, ge=0.0, le=100.0)
    llm_score: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("matched_skills", "missing_skills", mode="before")
    @classmethod
    def _normalize_fit_skills(cls, value: list[str] | None) -> list[str]:
        if value is None:
            return []
        return _dedupe_skills([str(item) for item in value])


class TailoredBullet(BaseModel):
    """Single tailored résumé bullet explicitly attributed to one retrieved chunk."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=1)
    source_chunk_id: str = Field(..., min_length=1)


class TailoredOutput(BaseModel):
    """Tailored résumé bullets and short outreach note grounded in profile facts."""

    model_config = ConfigDict(str_strip_whitespace=True)

    bullets: list[TailoredBullet] = Field(..., min_length=3, max_length=5)
    outreach_message: str = Field(..., min_length=1)
    cited_sources: list[str] = Field(default_factory=list)

    @field_validator("bullets")
    @classmethod
    def _validate_bullets(cls, value: list[TailoredBullet]) -> list[TailoredBullet]:
        cleaned = [
            TailoredBullet(
                text=" ".join(b.text.split()).strip(),
                source_chunk_id=b.source_chunk_id.strip(),
            )
            for b in value
            if b.text.strip() and b.source_chunk_id.strip()
        ]
        if not 3 <= len(cleaned) <= 5:
            raise ValueError("bullets must contain between 3 and 5 non-empty items")
        return cleaned

    @field_validator("outreach_message")
    @classmethod
    def _validate_outreach_length(cls, value: str) -> str:
        cleaned = " ".join(value.split()).strip()
        word_count = len(cleaned.split())
        if word_count == 0:
            raise ValueError("outreach_message must not be empty")
        if word_count > 120:
            raise ValueError(f"outreach_message must be <= 120 words (got {word_count})")
        return cleaned


class JobIngestRequest(BaseModel):
    """API request payload for ``POST /jobs``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    url: str | None = Field(default=None, description="Job posting HTTP(S) URL")
    raw_text: str | None = Field(default=None, description="Pasted job description text")
    source_label: str | None = Field(default=None, description="Optional label for inline text")

    @model_validator(mode="after")
    def _validate_one_input(self) -> JobIngestRequest:
        has_url = bool(self.url and self.url.strip())
        has_text = bool(self.raw_text and self.raw_text.strip())
        if not has_url and not has_text:
            raise ValueError("Provide either 'url' or 'raw_text'.")
        if has_url and has_text:
            raise ValueError("Provide only one of 'url' or 'raw_text', not both.")
        return self


class JobResponse(BaseModel):
    """API representation of a stored job posting."""

    id: int
    source: str
    source_type: str
    raw_text: str
    page_title: str | None = None
    parsed_jd: ParsedJD | None = None
    created_at: datetime


class MatchJobRequest(BaseModel):
    """Optional overrides for ``POST /jobs/{job_id}/match``."""

    backend: Literal["openjarvis", "ollama", "cloud", "router"] | None = None
    model: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class RetrievedChunkSummary(BaseModel):
    """Serialized retrieved profile chunk stored with a match result."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float


class MatchDetailResponse(BaseModel):
    """Full structured output of a completed job match."""

    id: int
    job_id: int
    parsed_jd: ParsedJD
    fit_result: FitResult
    tailored_output: TailoredOutput
    retrieved_chunks: list[RetrievedChunkSummary]
    step_timings: dict[str, float]
    backend_used: str
    model_used: str
    created_at: datetime


class TaskCreatedResponse(BaseModel):
    """``202 Accepted`` response returned by ``POST /jobs/{job_id}/match``."""

    task_id: str
    job_id: int
    status: TaskStatus


class TaskStatusResponse(BaseModel):
    """Status and per-step timings returned by ``GET /tasks/{task_id}``."""

    task_id: str
    job_id: int
    status: TaskStatus
    current_step: str
    progress_pct: int = Field(ge=0, le=100)
    step_timings: dict[str, float] = Field(default_factory=dict)
    match_id: int | None = None
    error_message: str | None = None
    result: MatchDetailResponse | None = None
    created_at: datetime
    updated_at: datetime


class ApplicationCreateRequest(BaseModel):
    """API request payload for ``POST /applications``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    job_id: int = Field(..., ge=1)
    match_id: int | None = Field(default=None, ge=1)
    company: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    job_url: str | None = None
    status: ApplicationStatus = ApplicationStatus.SAVED
    resume_variant: ResumeVariant = ResumeVariant.AI_ENGINEER
    fit_score: float | None = Field(default=None, ge=0.0, le=100.0)
    notes: str = ""


class ApplicationUpdateRequest(BaseModel):
    """API request payload for ``PATCH /applications/{app_id}``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: ApplicationStatus | None = None
    resume_variant: ResumeVariant | None = None
    job_url: str | None = None
    notes: str | None = None


class ApplicationResponse(BaseModel):
    """API representation of a tracked application."""

    id: int
    job_id: int
    match_id: int | None = None
    company: str
    title: str
    job_url: str | None = None
    status: ApplicationStatus
    resume_variant: ResumeVariant
    fit_score: float | None = None
    notes: str
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    """Response returned by ``GET /health``."""

    status: str
    database: str
    vectorstore_ready: bool
