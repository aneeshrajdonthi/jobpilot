# JobPilot — Phase 4 Report

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. What Was Built

### SQLAlchemy 2.x Persistence & Alembic Migrations
- **Database Location:** [src/jobpilot/config.py](src/jobpilot/config.py) resolves `Settings.resolved_database_url` from `JOBPILOT_DATA_DIR` (`E:\jobpilot_data\jobpilot.db`, outside the repo) unless `JOBPILOT_DATABASE_URL` is explicitly set (e.g., to a Postgres DSN).
- **ORM Models ([src/jobpilot/db/models.py](src/jobpilot/db/models.py)):**
  - `JobPostingRecord`: ingested raw job postings + optional parsed JSON fields (`title`, `company`, `location`, `experience_level`, `parsed_json`).
  - `MatchResult`: persisted fit scores (`score`, `deterministic_score`, `llm_score`), matched/missing skills, reasoning, per-chunk cited bullets (`bullets_json`), outreach message, retrieved chunks, and `step_timings_json`.
  - `Application`: tracked applications with `ApplicationStatus` (`saved`, `applied`, `interview`, `offer`, `rejected`) and `ResumeVariant` (`ai_engineer`, `ml_engineer`, `backend_engineer`, `data_engineer`, `data_scientist`, `sde_1`).
  - `MatchTaskRecord`: persistent async task state (`pending`, `running`, `completed`, `failed`), `current_step`, `progress_pct`, `step_timings_json`, and `error_message`.
- **Session & Repository:**
  - [src/jobpilot/db/session.py](src/jobpilot/db/session.py): SQLite WAL + `PRAGMA foreign_keys=ON` + `check_same_thread=False`, plus `run_migrations` helper.
  - [src/jobpilot/db/repository.py](src/jobpilot/db/repository.py): `JobPilotRepository` CRUD, filtering (`status`, `resume_variant`, `company`, `title`), and sorting (`created_at`, `updated_at`, `fit_score`, `company`, `title`, `status`).
- **Alembic Migrations:**
  - [alembic.ini](alembic.ini), [alembic/env.py](alembic/env.py), [alembic/script.py.mako](alembic/script.py.mako), and [alembic/versions/0001_initial_schema.py](alembic/versions/0001_initial_schema.py).

### FastAPI Backend & Async Match Runner
- **[src/jobpilot/api/app.py](src/jobpilot/api/app.py) & [src/jobpilot/api/tasks.py](src/jobpilot/api/tasks.py):**
  - `GET /health`: checks DB connectivity (`SELECT 1`) and FAISS vector store readiness.
  - `POST /jobs` & `GET /jobs/{job_id}`: ingests pasted JD text or HTTP(S) URLs into `JobPostingRecord`.
  - `POST /jobs/{job_id}/match`: enqueues `run_match_background_task` via FastAPI `BackgroundTasks` and returns `202 Accepted` with `task_id`.
  - `GET /tasks/{task_id}`: returns task status, `current_step`, `progress_pct`, `step_timings` (`parse_ms`, `retrieve_ms`, `score_ms`, `tailor_ms`, `total_ms`), and full `MatchDetailResponse` when completed.
  - `POST /applications`, `GET /applications` (filter + sort), `PATCH /applications/{app_id}`.

### Streamlit UI
- **[ui/streamlit_app.py](ui/streamlit_app.py):**
  - **Sidebar:** configurable FastAPI URL (`JOBPILOT_API_URL`) and live `GET /health` check.
  - **Analyze & Match JD tab:** paste JD text or URL, choose backend/model/`top_k`, live polling progress bar across `parse -> retrieve -> score -> tailor` with per-step timings, fit score & skill-gap breakdown, per-chunk cited résumé bullets, outreach draft, and "Save to Application Tracker" form with `ResumeVariant` selection.
  - **Application Tracker tab:** filter by `status`, `resume_variant`, `company`, and `title`, sort dynamically, view summary metrics, and update status/variant/notes inline via `PATCH /applications/{id}`.

### Cloud Key Verification (Gitignored `.env`)
- Stored `GEMINI_API_KEY` in the gitignored `.env` (`JOBPILOT_CLOUD_ENABLED=true`, `JOBPILOT_LLM_BACKEND=openjarvis` kept as local-first default).
- Verified live Gemini API connectivity: `gemini-2.5-flash` succeeded (`200 OK`, `8.3s`, valid JSON `{"ok": true}`), while `gemini-3.8-flash` (`503`), `gemini-flash-latest` (timeout), and `gemini-2.5-flash-lite` (`404`) failed during probing.

---

## 2. Files Added / Modified
- [pyproject.toml](pyproject.toml), [.env.example](.env.example)
- [src/jobpilot/config.py](src/jobpilot/config.py), [src/jobpilot/schemas.py](src/jobpilot/schemas.py)
- [src/jobpilot/db/__init__.py](src/jobpilot/db/__init__.py), [src/jobpilot/db/models.py](src/jobpilot/db/models.py), [src/jobpilot/db/session.py](src/jobpilot/db/session.py), [src/jobpilot/db/repository.py](src/jobpilot/db/repository.py)
- [alembic.ini](alembic.ini), [alembic/env.py](alembic/env.py), [alembic/script.py.mako](alembic/script.py.mako), [alembic/versions/0001_initial_schema.py](alembic/versions/0001_initial_schema.py)
- [src/jobpilot/api/__init__.py](src/jobpilot/api/__init__.py), [src/jobpilot/api/app.py](src/jobpilot/api/app.py), [src/jobpilot/api/tasks.py](src/jobpilot/api/tasks.py)
- [ui/streamlit_app.py](ui/streamlit_app.py)
- [tests/test_db.py](tests/test_db.py), [tests/test_api.py](tests/test_api.py)

---

## 3. Commands to Run

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# 1. Start FastAPI backend (runs Alembic migrations automatically on startup):
uv run uvicorn jobpilot.api.app:app --host 127.0.0.1 --port 8000

# 2. In a second PowerShell terminal, launch the Streamlit UI:
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv run streamlit run ui\streamlit_app.py

# 3. Quality & mocked test suite:
uv run ruff check .
uv run mypy src scripts eval ui tests
uv run pytest -v --cov=src/jobpilot --cov-report=term-missing
```

---

## 4. Verification Results
- `ruff check .` ✅ (`All checks passed!`)
- `mypy src scripts eval ui tests` ✅ (`Success: no issues found in 51 source files`)
- `pytest -v --cov=src/jobpilot --cov-report=term-missing` ✅ (`60 passed, 0 failed`, `89%` coverage across `src/jobpilot/`)

---

## 5. Next Step
Reply **"next phase"** to begin **Phase 5: GitHub Actions CI (`ubuntu-latest` + `windows-latest`, `--cov-fail-under=80`), optional Dockerfile + docker-compose (`api` + `ui`, `host.docker.internal`), and `pre-commit` config**.
