"""Unit tests for SQLAlchemy models, repository filtering/sorting, and Alembic migrations."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import inspect

from jobpilot.config import Settings
from jobpilot.db import (
    JobPilotRepository,
    create_db_engine,
    create_session_factory,
    init_db,
    run_migrations,
)
from jobpilot.schemas import (
    ApplicationCreateRequest,
    ApplicationStatus,
    ApplicationUpdateRequest,
    JobPosting,
    ParsedJD,
    ResumeVariant,
)


def test_resolved_database_url_uses_data_dir_by_default(tmp_path: Path) -> None:
    """Settings.resolved_database_url defaults to $JOBPILOT_DATA_DIR/jobpilot.db."""
    s_default = Settings.model_construct(data_dir=tmp_path, database_url=None)
    assert s_default.resolved_database_url == f"sqlite:///{(tmp_path / 'jobpilot.db').as_posix()}"

    s_pg = Settings.model_construct(
        data_dir=tmp_path,
        database_url="postgresql+psycopg://user:pw@localhost:5432/jobpilot",
    )
    assert s_pg.resolved_database_url.startswith("postgresql+psycopg://")


def test_alembic_run_migrations_creates_all_tables(tmp_path: Path) -> None:
    """Alembic upgrade head creates job_postings, match_results, applications, match_tasks."""
    db_file = tmp_path / "migrated.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    run_migrations(db_url)

    engine = create_db_engine(db_url)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()

    expected_tables = {
        "job_postings",
        "match_results",
        "applications",
        "match_tasks",
        "alembic_version",
    }
    assert expected_tables <= tables


def test_repository_application_filters_and_sorting(tmp_path: Path) -> None:
    """JobPilotRepository filters by status/variant/company/title and sorts cleanly."""
    db_url = f"sqlite:///{(tmp_path / 'repo.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as session:
            repo = JobPilotRepository(session)
            job = repo.create_job(
                JobPosting(source="inline", source_type="text", raw_text="Python ML Engineer role")
            )
            repo.update_job_parsed(job.id, ParsedJD(title="ML Engineer", company="Acme AI"))

            app1 = repo.create_application(
                ApplicationCreateRequest(
                    job_id=job.id,
                    company="Acme AI",
                    title="ML Engineer",
                    status=ApplicationStatus.SAVED,
                    resume_variant=ResumeVariant.ML_ENGINEER,
                    fit_score=91.5,
                    notes="Strong PyTorch match",
                )
            )
            repo.create_application(
                ApplicationCreateRequest(
                    job_id=job.id,
                    company="Beta Corp",
                    title="Backend SDE-1",
                    status=ApplicationStatus.APPLIED,
                    resume_variant=ResumeVariant.SDE_1,
                    fit_score=76.0,
                )
            )

            ml_only = repo.list_applications(resume_variant=ResumeVariant.ML_ENGINEER)
            assert [a.id for a in ml_only] == [app1.id]

            beta_only = repo.list_applications(company="beta", title="sde")
            assert len(beta_only) == 1
            assert beta_only[0].company == "Beta Corp"

            sorted_asc = repo.list_applications(sort_by="fit_score", sort_order="asc")
            assert [a.fit_score for a in sorted_asc] == [76.0, 91.5]

            updated = repo.update_application(
                app1.id,
                ApplicationUpdateRequest(
                    status=ApplicationStatus.INTERVIEW,
                    notes="Phone screen scheduled",
                ),
            )
            assert updated is not None
            assert updated.status == ApplicationStatus.INTERVIEW.value
            assert updated.notes == "Phone screen scheduled"
    finally:
        engine.dispose()


def test_fail_interrupted_tasks_marks_pending_and_running_as_failed(tmp_path: Path) -> None:
    """Tasks orphaned by a server restart are failed so clients stop polling."""
    from jobpilot.schemas import TaskStatus

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'tasks.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            repo = JobPilotRepository(session)
            job = repo.create_job(
                JobPosting(source="inline", source_type="text", raw_text="SDE role")
            )
            pending = repo.create_task(job.id)
            running = repo.create_task(job.id)
            done = repo.create_task(job.id)
            repo.update_task(running.id, status=TaskStatus.RUNNING)
            repo.update_task(done.id, status=TaskStatus.COMPLETED)

            assert repo.fail_interrupted_tasks() == 2

            for task_id in (pending.id, running.id):
                task = repo.get_task(task_id)
                assert task is not None
                assert task.status == TaskStatus.FAILED.value
                assert task.error_message and "Interrupted" in task.error_message
            done_task = repo.get_task(done.id)
            assert done_task is not None and done_task.status == TaskStatus.COMPLETED.value
    finally:
        engine.dispose()


def test_match_task_records_failure_after_db_error(tmp_path: Path) -> None:
    """A DB error mid-pipeline must still leave the task FAILED, not stuck RUNNING."""
    from unittest.mock import patch

    from sqlalchemy.exc import IntegrityError

    from jobpilot.api.tasks import run_match_background_task
    from jobpilot.schemas import TaskStatus

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'err.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            repo = JobPilotRepository(session)
            job = repo.create_job(
                JobPosting(source="inline", source_type="text", raw_text="SDE role")
            )
            task_id = repo.create_task(job.id).id
            job_id = job.id

        def boom(*_args: object, **_kwargs: object) -> object:
            # Put the session into a failed-transaction state like a real flush error.
            raise IntegrityError("INSERT", {}, Exception("constraint failed"))

        with patch("jobpilot.api.tasks.parse_jd", side_effect=boom):
            run_match_background_task(
                task_id=task_id,
                job_id=job_id,
                session_factory=session_factory,
                settings=Settings.model_construct(top_k=7, vectorstore_dir=tmp_path),
                llm_factory=lambda *_: object(),  # type: ignore[arg-type]
                embedder_factory=lambda *_: object(),  # type: ignore[arg-type]
            )

        with session_factory() as session:
            task = JobPilotRepository(session).get_task(task_id)
            assert task is not None
            assert task.status == TaskStatus.FAILED.value
            assert task.error_message and "constraint failed" in task.error_message
    finally:
        engine.dispose()
