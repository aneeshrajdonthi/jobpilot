"""FastAPI application exposing JobPilot ingestion, async matching, and tracking."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, status
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from jobpilot.api.tasks import EmbedderFactory, LLMFactory, run_match_background_task
from jobpilot.config import Settings, get_settings
from jobpilot.db import (
    JobPilotRepository,
    SortField,
    SortOrder,
    create_db_engine,
    create_session_factory,
    run_migrations,
)
from jobpilot.ingest import JDIngestionError, fetch_url_jd, ingest_jd
from jobpilot.llm import LLMClient, create_llm_client
from jobpilot.rag import OllamaEmbeddingClient
from jobpilot.schemas import (
    ApplicationCreateRequest,
    ApplicationResponse,
    ApplicationStatus,
    ApplicationUpdateRequest,
    HealthResponse,
    JobIngestRequest,
    JobResponse,
    MatchJobRequest,
    ResumeVariant,
    TaskCreatedResponse,
    TaskStatus,
    TaskStatusResponse,
)

logger = logging.getLogger("jobpilot.api")


def _default_llm_factory(
    settings: Settings,
    backend: str | None,
    model: str | None,
) -> LLMClient:
    return create_llm_client(settings, backend=backend, model=model)


def _default_embedder_factory(settings: Settings) -> OllamaEmbeddingClient:
    return OllamaEmbeddingClient(model=settings.embed_model, host=settings.ollama_host)


def get_db(request: Request) -> Iterator[Session]:
    """Yield a SQLAlchemy ``Session`` from ``app.state.session_factory``."""
    factory: sessionmaker[Session] = request.app.state.session_factory
    with factory() as session:
        yield session


DbSession = Annotated[Session, Depends(get_db)]


def create_app(
    *,
    settings: Settings | None = None,
    session_factory: sessionmaker[Session] | None = None,
    llm_factory: LLMFactory | None = None,
    embedder_factory: EmbedderFactory | None = None,
) -> FastAPI:
    """Create and configure the JobPilot FastAPI application."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.llm_factory = llm_factory or _default_llm_factory
        app.state.embedder_factory = embedder_factory or _default_embedder_factory

        owned_engine = None
        if session_factory is not None:
            app.state.session_factory = session_factory
        else:
            db_url = resolved_settings.resolved_database_url
            run_migrations(db_url)
            owned_engine = create_db_engine(db_url)
            app.state.session_factory = create_session_factory(owned_engine)

        with app.state.session_factory() as startup_session:
            interrupted = JobPilotRepository(startup_session).fail_interrupted_tasks()
        if interrupted:
            logger.warning("Marked %d interrupted match task(s) as failed on startup.", interrupted)

        try:
            yield
        finally:
            if owned_engine is not None:
                owned_engine.dispose()

    app = FastAPI(
        title="JobPilot API",
        version="0.1.0",
        description="Local-first AI job-matching and application-tracking backend.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check(db: DbSession) -> HealthResponse:
        """Check database connectivity and FAISS vector store readiness."""
        db_status = "ok"
        try:
            db.execute(text("SELECT 1"))
        except Exception as exc:
            logger.error("Health check DB query failed: %s", exc)
            db_status = "error"

        cfg: Settings = app.state.settings
        vector_ready = (cfg.vectorstore_dir / "index.faiss").is_file() and (
            cfg.vectorstore_dir / "chunks.json"
        ).is_file()
        overall = "ok" if db_status == "ok" else "degraded"
        return HealthResponse(
            status=overall,
            database=db_status,
            vectorstore_ready=vector_ready,
        )

    @app.post(
        "/jobs",
        response_model=JobResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["jobs"],
    )
    def ingest_job(payload: JobIngestRequest, db: DbSession) -> JobResponse:
        """Ingest a job description from raw text or a URL and persist it."""
        cfg: Settings = app.state.settings
        try:
            if payload.url:
                posting = fetch_url_jd(payload.url, timeout_sec=cfg.ingest_timeout_sec)
            else:
                assert payload.raw_text is not None
                posting = ingest_jd(payload.raw_text, is_text=True)
                if payload.source_label:
                    posting = posting.model_copy(update={"source": payload.source_label})
        except JDIngestionError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        repo = JobPilotRepository(db)
        record = repo.create_job(posting)
        return repo.to_job_response(record)

    @app.get("/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    def get_job(job_id: int, db: DbSession) -> JobResponse:
        """Retrieve a stored job posting by ID."""
        repo = JobPilotRepository(db)
        record = repo.get_job(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return repo.to_job_response(record)

    @app.post(
        "/jobs/{job_id}/match",
        response_model=TaskCreatedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["matching"],
    )
    def start_job_match(
        job_id: int,
        background_tasks: BackgroundTasks,
        db: DbSession,
        payload: MatchJobRequest | None = None,
    ) -> TaskCreatedResponse:
        """Enqueue asynchronous parse -> retrieve -> score -> tailor pipeline for ``job_id``."""
        repo = JobPilotRepository(db)
        if repo.get_job(job_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")

        task = repo.create_task(job_id)
        opts = payload or MatchJobRequest()
        background_tasks.add_task(
            run_match_background_task,
            task_id=task.id,
            job_id=job_id,
            session_factory=app.state.session_factory,
            settings=app.state.settings,
            llm_factory=app.state.llm_factory,
            embedder_factory=app.state.embedder_factory,
            backend_override=opts.backend,
            model_override=opts.model,
            top_k_override=opts.top_k,
        )
        return TaskCreatedResponse(
            task_id=task.id,
            job_id=job_id,
            status=TaskStatus(task.status),
        )

    @app.get("/tasks/{task_id}", response_model=TaskStatusResponse, tags=["matching"])
    def get_task_status(task_id: str, db: DbSession) -> TaskStatusResponse:
        """Poll async match task status, per-step timings, and completed result."""
        repo = JobPilotRepository(db)
        task = repo.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
        return repo.to_task_status_response(task)

    @app.post(
        "/applications",
        response_model=ApplicationResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["applications"],
    )
    def create_application(
        payload: ApplicationCreateRequest,
        db: DbSession,
    ) -> ApplicationResponse:
        """Save a tracked job application."""
        repo = JobPilotRepository(db)
        if repo.get_job(payload.job_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        if payload.match_id is not None and repo.get_match_result(payload.match_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Match result not found.",
            )
        record = repo.create_application(payload)
        return repo.to_application_response(record)

    @app.get("/applications", response_model=list[ApplicationResponse], tags=["applications"])
    def list_applications(
        db: DbSession,
        status_filter: Annotated[ApplicationStatus | None, Query(alias="status")] = None,
        resume_variant: ResumeVariant | None = None,
        company: str | None = None,
        title: str | None = None,
        sort_by: SortField = "created_at",
        sort_order: SortOrder = "desc",
    ) -> list[ApplicationResponse]:
        """List tracked applications with filtering and sorting."""
        repo = JobPilotRepository(db)
        rows = repo.list_applications(
            status=status_filter,
            resume_variant=resume_variant,
            company=company,
            title=title,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        return [repo.to_application_response(row) for row in rows]

    @app.patch(
        "/applications/{app_id}",
        response_model=ApplicationResponse,
        tags=["applications"],
    )
    def update_application(
        app_id: int,
        payload: ApplicationUpdateRequest,
        db: DbSession,
    ) -> ApplicationResponse:
        """Update application status, resume variant, URL, or notes."""
        repo = JobPilotRepository(db)
        updated = repo.update_application(app_id, payload)
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Application not found.",
            )
        return repo.to_application_response(updated)

    return app


app = create_app()
