"""Repository layer for job postings, match results, async tasks, and applications."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from jobpilot.db.models import Application, JobPostingRecord, MatchResult, MatchTaskRecord
from jobpilot.rag.store import RetrievedChunk
from jobpilot.schemas import (
    ApplicationCreateRequest,
    ApplicationResponse,
    ApplicationStatus,
    ApplicationUpdateRequest,
    FitResult,
    JobPosting,
    JobResponse,
    MatchDetailResponse,
    ParsedJD,
    ResumeVariant,
    RetrievedChunkSummary,
    TailoredOutput,
    TaskStatus,
    TaskStatusResponse,
)

SortField = Literal["created_at", "updated_at", "fit_score", "company", "title", "status"]
SortOrder = Literal["asc", "desc"]


class JobPilotRepository:
    """CRUD and query operations backed by a SQLAlchemy ``Session``."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # --- Job Postings ---

    def create_job(self, posting: JobPosting) -> JobPostingRecord:
        record = JobPostingRecord(
            source=posting.source,
            source_type=posting.source_type,
            raw_text=posting.raw_text,
            page_title=posting.page_title,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def get_job(self, job_id: int) -> JobPostingRecord | None:
        return self.session.get(JobPostingRecord, job_id)

    def update_job_parsed(self, job_id: int, parsed: ParsedJD) -> JobPostingRecord | None:
        record = self.get_job(job_id)
        if record is None:
            return None
        record.title = parsed.title
        record.company = parsed.company
        record.location = parsed.location
        record.experience_level = parsed.experience_level
        record.parsed_json = parsed.model_dump()
        self.session.commit()
        self.session.refresh(record)
        return record

    @staticmethod
    def to_job_response(record: JobPostingRecord) -> JobResponse:
        parsed = ParsedJD.model_validate(record.parsed_json) if record.parsed_json else None
        return JobResponse(
            id=record.id,
            source=record.source,
            source_type=record.source_type,
            raw_text=record.raw_text,
            page_title=record.page_title,
            parsed_jd=parsed,
            created_at=record.created_at,
        )

    # --- Match Results ---

    def create_match_result(
        self,
        *,
        job_id: int,
        fit: FitResult,
        tailored: TailoredOutput,
        chunks: list[RetrievedChunk],
        step_timings: dict[str, float],
        backend_used: str,
        model_used: str,
    ) -> MatchResult:
        record = MatchResult(
            job_id=job_id,
            score=fit.score,
            deterministic_score=fit.deterministic_score,
            llm_score=fit.llm_score,
            matched_skills=list(fit.matched_skills),
            missing_skills=list(fit.missing_skills),
            reasoning=fit.reasoning,
            bullets_json=[b.model_dump() for b in tailored.bullets],
            outreach_message=tailored.outreach_message,
            cited_sources=list(tailored.cited_sources),
            retrieved_chunks_json=[c.model_dump() for c in chunks],
            step_timings_json=dict(step_timings),
            backend_used=backend_used,
            model_used=model_used,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def get_match_result(self, match_id: int) -> MatchResult | None:
        return self.session.get(MatchResult, match_id)

    def to_match_detail(self, match: MatchResult) -> MatchDetailResponse:
        job = self.get_job(match.job_id)
        if job is None or not job.parsed_json:
            raise ValueError(f"JobPostingRecord {match.job_id} missing parsed_json")
        parsed = ParsedJD.model_validate(job.parsed_json)
        fit = FitResult(
            score=match.score,
            deterministic_score=match.deterministic_score,
            llm_score=match.llm_score,
            matched_skills=list(match.matched_skills),
            missing_skills=list(match.missing_skills),
            reasoning=match.reasoning,
        )
        tailored = TailoredOutput.model_validate(
            {
                "bullets": match.bullets_json,
                "outreach_message": match.outreach_message,
                "cited_sources": match.cited_sources,
            }
        )
        chunks = [RetrievedChunkSummary.model_validate(c) for c in match.retrieved_chunks_json]
        return MatchDetailResponse(
            id=match.id,
            job_id=match.job_id,
            parsed_jd=parsed,
            fit_result=fit,
            tailored_output=tailored,
            retrieved_chunks=chunks,
            step_timings=dict(match.step_timings_json),
            backend_used=match.backend_used,
            model_used=match.model_used,
            created_at=match.created_at,
        )

    # --- Async Match Tasks ---

    def create_task(self, job_id: int) -> MatchTaskRecord:
        task = MatchTaskRecord(
            id=uuid.uuid4().hex,
            job_id=job_id,
            status=TaskStatus.PENDING.value,
            current_step="queued",
            progress_pct=0,
            step_timings_json={},
        )
        self.session.add(task)
        self.session.commit()
        self.session.refresh(task)
        return task

    def get_task(self, task_id: str) -> MatchTaskRecord | None:
        return self.session.get(MatchTaskRecord, task_id)

    def fail_interrupted_tasks(self) -> int:
        """Mark tasks left pending/running by a previous process as failed.

        BackgroundTasks live in the API process; if it stops mid-match, those rows
        would otherwise stay "running" forever and clients would poll indefinitely.
        """
        stale = self.session.scalars(
            select(MatchTaskRecord).where(
                MatchTaskRecord.status.in_([TaskStatus.PENDING.value, TaskStatus.RUNNING.value])
            )
        ).all()
        now = datetime.now(UTC)
        for task in stale:
            task.status = TaskStatus.FAILED.value
            task.current_step = "failed"
            task.error_message = "Interrupted: the API server restarted before this task finished."
            task.updated_at = now
        self.session.commit()
        return len(stale)

    def update_task(
        self,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        current_step: str | None = None,
        progress_pct: int | None = None,
        step_timings: dict[str, float] | None = None,
        match_id: int | None = None,
        error_message: str | None = None,
    ) -> MatchTaskRecord | None:
        task = self.get_task(task_id)
        if task is None:
            return None
        if status is not None:
            task.status = status.value
        if current_step is not None:
            task.current_step = current_step
        if progress_pct is not None:
            task.progress_pct = progress_pct
        if step_timings is not None:
            task.step_timings_json = dict(step_timings)
        if match_id is not None:
            task.match_id = match_id
        if error_message is not None:
            task.error_message = error_message
        task.updated_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(task)
        return task

    def to_task_status_response(self, task: MatchTaskRecord) -> TaskStatusResponse:
        detail: MatchDetailResponse | None = None
        if task.status == TaskStatus.COMPLETED.value and task.match_id is not None:
            match = self.get_match_result(task.match_id)
            if match is not None:
                detail = self.to_match_detail(match)
        return TaskStatusResponse(
            task_id=task.id,
            job_id=task.job_id,
            status=TaskStatus(task.status),
            current_step=task.current_step,
            progress_pct=task.progress_pct,
            step_timings=dict(task.step_timings_json),
            match_id=task.match_id,
            error_message=task.error_message,
            result=detail,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )

    # --- Applications ---

    def create_application(self, payload: ApplicationCreateRequest) -> Application:
        app = Application(
            job_id=payload.job_id,
            match_id=payload.match_id,
            company=payload.company,
            title=payload.title,
            job_url=payload.job_url,
            status=payload.status.value,
            resume_variant=payload.resume_variant.value,
            fit_score=payload.fit_score,
            notes=payload.notes,
        )
        self.session.add(app)
        self.session.commit()
        self.session.refresh(app)
        return app

    def get_application(self, app_id: int) -> Application | None:
        return self.session.get(Application, app_id)

    def list_applications(
        self,
        *,
        status: ApplicationStatus | None = None,
        resume_variant: ResumeVariant | None = None,
        company: str | None = None,
        title: str | None = None,
        sort_by: SortField = "created_at",
        sort_order: SortOrder = "desc",
    ) -> list[Application]:
        stmt = select(Application)
        if status is not None:
            stmt = stmt.where(Application.status == status.value)
        if resume_variant is not None:
            stmt = stmt.where(Application.resume_variant == resume_variant.value)
        if company and company.strip():
            stmt = stmt.where(Application.company.ilike(f"%{company.strip()}%"))
        if title and title.strip():
            stmt = stmt.where(Application.title.ilike(f"%{title.strip()}%"))

        sort_columns = {
            "created_at": Application.created_at,
            "updated_at": Application.updated_at,
            "fit_score": Application.fit_score,
            "company": Application.company,
            "title": Application.title,
            "status": Application.status,
        }
        col = sort_columns[sort_by]
        stmt = stmt.order_by(asc(col) if sort_order == "asc" else desc(col))
        return list(self.session.scalars(stmt).all())

    def update_application(
        self,
        app_id: int,
        payload: ApplicationUpdateRequest,
    ) -> Application | None:
        app = self.get_application(app_id)
        if app is None:
            return None
        if payload.status is not None:
            app.status = payload.status.value
        if payload.resume_variant is not None:
            app.resume_variant = payload.resume_variant.value
        if payload.job_url is not None:
            app.job_url = payload.job_url
        if payload.notes is not None:
            app.notes = payload.notes
        app.updated_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(app)
        return app

    @staticmethod
    def to_application_response(app: Application) -> ApplicationResponse:
        return ApplicationResponse(
            id=app.id,
            job_id=app.job_id,
            match_id=app.match_id,
            company=app.company,
            title=app.title,
            job_url=app.job_url,
            status=ApplicationStatus(app.status),
            resume_variant=ResumeVariant(app.resume_variant),
            fit_score=app.fit_score,
            notes=app.notes,
            created_at=app.created_at,
            updated_at=app.updated_at,
        )
