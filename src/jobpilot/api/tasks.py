"""Background match execution tracking per-step progress and timings."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from sqlalchemy.orm import Session, sessionmaker

from jobpilot.config import Settings
from jobpilot.db.repository import JobPilotRepository
from jobpilot.generation import generate_tailored_output
from jobpilot.ingest import parse_jd
from jobpilot.llm.base import LLMClient
from jobpilot.matching import score_fit
from jobpilot.rag import EmbeddingClient, ProfileRetriever
from jobpilot.schemas import JobPosting, SourceType, TaskStatus

logger = logging.getLogger("jobpilot.api.tasks")

LLMFactory = Callable[[Settings, str | None, str | None], LLMClient]
EmbedderFactory = Callable[[Settings], EmbeddingClient]

# FastAPI runs sync background tasks in a thread pool, so several match requests
# would otherwise hit Ollama at once. On a 4 GB GPU that thrashes VRAM (or loads
# 4B and 8B side by side), making every task slower. Run matches one at a time;
# queued tasks stay "pending" until they get the lock.
_MATCH_LOCK = threading.Lock()


def run_match_background_task(
    *,
    task_id: str,
    job_id: int,
    session_factory: sessionmaker[Session],
    settings: Settings,
    llm_factory: LLMFactory,
    embedder_factory: EmbedderFactory,
    backend_override: str | None = None,
    model_override: str | None = None,
    top_k_override: int | None = None,
) -> None:
    """Run one match pipeline, serialized so only one match uses the GPU at a time."""
    with _MATCH_LOCK:
        _run_match(
            task_id=task_id,
            job_id=job_id,
            session_factory=session_factory,
            settings=settings,
            llm_factory=llm_factory,
            embedder_factory=embedder_factory,
            backend_override=backend_override,
            model_override=model_override,
            top_k_override=top_k_override,
        )


def _run_match(
    *,
    task_id: str,
    job_id: int,
    session_factory: sessionmaker[Session],
    settings: Settings,
    llm_factory: LLMFactory,
    embedder_factory: EmbedderFactory,
    backend_override: str | None = None,
    model_override: str | None = None,
    top_k_override: int | None = None,
) -> None:
    """Execute parse -> retrieve -> score -> tailor in a background task."""
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    with session_factory() as session:
        repo = JobPilotRepository(session)
        try:
            job = repo.get_job(job_id)
            if job is None:
                repo.update_task(
                    task_id,
                    status=TaskStatus.FAILED,
                    current_step="failed",
                    error_message=f"Job {job_id} not found.",
                )
                return

            source_type: SourceType = (
                job.source_type  # type: ignore[assignment]
                if job.source_type in {"text", "file", "url"}
                else "text"
            )
            posting = JobPosting(
                source=job.source,
                source_type=source_type,
                raw_text=job.raw_text,
                page_title=job.page_title,
            )

            llm = llm_factory(settings, backend_override, model_override)
            embedder = embedder_factory(settings)
            top_k = top_k_override if top_k_override is not None else settings.top_k

            # Step 1: Parse JD
            repo.update_task(
                task_id,
                status=TaskStatus.RUNNING,
                current_step="parse",
                progress_pct=10,
                step_timings=timings,
            )
            t0 = time.perf_counter()
            parsed = parse_jd(posting, llm)
            timings["parse_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            repo.update_job_parsed(job_id, parsed)

            # Step 2: Retrieve profile chunks
            repo.update_task(
                task_id,
                current_step="retrieve",
                progress_pct=35,
                step_timings=timings,
            )
            t0 = time.perf_counter()
            retriever = ProfileRetriever(embedder)
            chunks, skill_text = retriever.retrieve_with_skill_context(
                parsed,
                settings.vectorstore_dir,
                top_k=top_k,
            )
            timings["retrieve_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # Step 3: Score fit
            repo.update_task(
                task_id,
                current_step="score",
                progress_pct=60,
                step_timings=timings,
            )
            t0 = time.perf_counter()
            fit = score_fit(parsed, chunks, llm, extra_profile_text=skill_text or None)
            timings["score_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # Step 4: Generate tailored bullets + outreach
            repo.update_task(
                task_id,
                current_step="tailor",
                progress_pct=80,
                step_timings=timings,
            )
            t0 = time.perf_counter()
            tailored = generate_tailored_output(parsed, fit, chunks, llm)
            timings["tailor_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 1)

            match_record = repo.create_match_result(
                job_id=job_id,
                fit=fit,
                tailored=tailored,
                chunks=chunks,
                step_timings=timings,
                backend_used=llm.provider_name,
                model_used=llm.model,
            )
            repo.update_task(
                task_id,
                status=TaskStatus.COMPLETED,
                current_step="done",
                progress_pct=100,
                step_timings=timings,
                match_id=match_record.id,
            )
            logger.info(
                "Task %s completed for job %d (score=%.1f, total_ms=%.1f)",
                task_id,
                job_id,
                fit.score,
                timings["total_ms"],
            )
        except Exception as exc:
            logger.exception("Task %s failed for job %d: %s", task_id, job_id, exc)
            timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 1)
            # A DB error (e.g. while saving the match) leaves the session in a failed
            # transaction; without a rollback the status update below raises too and
            # the task stays "running" forever.
            session.rollback()
            try:
                repo.update_task(
                    task_id,
                    status=TaskStatus.FAILED,
                    current_step="failed",
                    step_timings=timings,
                    error_message=str(exc),
                )
            except Exception:
                logger.exception("Could not record failure for task %s", task_id)
