# JobPilot — Phase 5 Report & Full Project Summary (Phases 0–5)

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. Phase 5 Report (Quality, CI, Packaging)

### What Was Built
- **Code Formatting & Review Integration:**
  - Re-read [src/jobpilot/api/tasks.py](src/jobpilot/api/tasks.py), [src/jobpilot/api/app.py](src/jobpilot/api/app.py), [src/jobpilot/db/repository.py](src/jobpilot/db/repository.py), and [tests/test_db.py](tests/test_db.py) (including reviewer fixes: serialized `_MATCH_LOCK` for 4 GB VRAM safety, `session.rollback()` on DB errors, and `fail_interrupted_tasks()` on startup).
  - Ran `uv run ruff format .` across the repository (`11` files reformatted, `50` already formatted).
- **GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):**
  - Matrix over `ubuntu-latest` and `windows-latest` (`fail-fast: false`, Python `3.12`).
  - Steps: `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src scripts eval ui tests`, and `uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80` (100% mocked, no GPU/Ollama/network).
- **Optional Docker Packaging:**
  - [Dockerfile](Dockerfile) (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`, `uv sync --frozen --no-dev`), [.dockerignore](.dockerignore), and [docker-compose.yml](docker-compose.yml) running `api` (FastAPI) + `ui` (Streamlit) and reaching host Ollama via `http://host.docker.internal:11434`.
- **Pre-commit Configuration ([.pre-commit-config.yaml](.pre-commit-config.yaml)):**
  - Standard hygiene hooks (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-toml`, `check-added-large-files`), `ruff` + `ruff-format`, and local `mypy`. Added `pre-commit>=3.7.0` to `[dependency-groups] dev` in [pyproject.toml](pyproject.toml) and updated [uv.lock](uv.lock).

### Verification Results
- `uv sync --locked` ✅
- `uv run pre-commit validate-config .pre-commit-config.yaml` ✅
- YAML parse check (`.github/workflows/ci.yml`, `docker-compose.yml`) ✅
- `uv run ruff check .` ✅ (`All checks passed!`)
- `uv run ruff format --check .` ✅ (`61 files already formatted`)
- `uv run mypy src scripts eval ui tests` ✅ (`Success: no issues found in 51 source files`)
- `uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80` ✅ (`62 passed, 0 failed`, total coverage **`88.97%`** on `src/jobpilot/`)

---

## 2. Complete Architecture & Module Inventory (Phases 0–5)

| Area | Files | Purpose |
|---|---|---|
| **Environment & Setup** | [scripts/setup_windows.ps1](scripts/setup_windows.ps1), [scripts/smoke_test.py](scripts/smoke_test.py) | Windows 11 setup (`OLLAMA_MODELS=E:\ollama\models`, `OPENJARVIS_HOME=E:\openjarvis`), pulls `qwen3.5:4b`, `nomic-embed-text`, and `qwen3:8b`, runs `jarvis init`, and verifies Ollama + OpenJarvis throughput. |
| **Config & Schemas** | [src/jobpilot/config.py](src/jobpilot/config.py), [src/jobpilot/schemas.py](src/jobpilot/schemas.py) | Typed `Settings` (`pydantic-settings`), `JobPosting`, `ParsedJD`, `FitResult`, `TailoredBullet`, `TailoredOutput` (`3–5` bullets, `<=120`-word outreach), `ApplicationStatus`, `ResumeVariant` (6 tracks), and API/task DTOs. |
| **LLM & Routing** | [src/jobpilot/llm/](src/jobpilot/llm/) | `LLMClient` ABC with 1-retry JSON validation (`StructuredOutputError`), `LocalOllamaClient`, `OpenJarvisClient` (`Jarvis.ask_full`), `CloudClient` (OpenAI, Anthropic, Gemini), and rule-based `LLMRouter` with escalation on length, skill count, ambiguous fit, JSON errors, or guard failures. |
| **JD Ingestion & Parsing** | [src/jobpilot/ingest/](src/jobpilot/ingest/) | `ingest_jd` supporting raw text, local files, and HTTP(S) URLs (`httpx` + `beautifulsoup4`/`lxml`) and `parse_jd`. |
| **RAG Pipeline** | [src/jobpilot/rag/](src/jobpilot/rag/) | Markdown heading-aware chunker, `OllamaEmbeddingClient` (`nomic-embed-text`), persistent `FaissVectorStore` (`IndexFlatIP`), and `ProfileRetriever` (excludes `skills_summary.md` from narrative chunks while keeping it for deterministic skill matching). |
| **Fit Scoring & Tailoring** | [src/jobpilot/matching/scorer.py](src/jobpilot/matching/scorer.py), [src/jobpilot/generation/tailor.py](src/jobpilot/generation/tailor.py) | Combined fit formula ($0.55 \cdot S_{\text{det}} + 0.45 \cdot S_{\text{llm}}$) + per-chunk `verify_groundedness` hallucination guard preventing cross-project attribution bleed and fabricated metrics. |
| **CLI** | [src/jobpilot/cli.py](src/jobpilot/cli.py) | `jobpilot parse`, `jobpilot reindex`, and `jobpilot match`. |
| **Evaluation Harness** | [eval/](eval/), [data/eval/](data/eval/) | Human-labeled JSONL schema (`EvalJDItem`), interactive `eval/add_jd.py`, benchmark runner `eval/run_eval.py` (Skill P/R/F1, MAE, Spearman $\rho$, Retrieval Hit, Groundedness, Invalid JSON, Latency, Tok/s, Cloud Share, Cost), and `eval/report.py` (`matplotlib` PNG charts + Markdown table). |
| **Database & Migrations** | [src/jobpilot/db/](src/jobpilot/db/), [alembic/](alembic/), [alembic.ini](alembic.ini) | SQLAlchemy 2.x ORM (`job_postings`, `match_results`, `applications`, `match_tasks`), repository with filters/sorting, SQLite WAL at `E:\jobpilot_data\jobpilot.db`, Alembic migrations. |
| **API & UI** | [src/jobpilot/api/](src/jobpilot/api/), [ui/streamlit_app.py](ui/streamlit_app.py) | FastAPI endpoints (`/health`, `/jobs`, `/jobs/{id}/match` returning `202`, `/tasks/{task_id}`, `/applications`), serialized background worker with per-step timings, and two-tab Streamlit UI with live progress bar. |
| **CI & Packaging** | [.github/workflows/ci.yml](.github/workflows/ci.yml), [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [.pre-commit-config.yaml](.pre-commit-config.yaml) | Cross-platform CI (`ubuntu-latest` + `windows-latest`), optional Docker Compose stack, and pre-commit hooks. |

---

## 3. Useful Commands Reference

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# CLI usage
uv run jobpilot reindex
uv run jobpilot parse path\to\jd.txt
uv run jobpilot match path\to\jd.txt --backend router

# Run FastAPI + Streamlit UI (two terminals)
uv run uvicorn jobpilot.api.app:app --host 127.0.0.1 --port 8000
uv run streamlit run ui\streamlit_app.py

# Add labeled JDs & run full benchmark
uv run python -m eval.add_jd
uv run python -m eval.dataset data\eval\jds.jsonl
$env:JOBPILOT_LLM_TIMEOUT_SEC = "300"
uv run python -m eval.run_eval

# Full quality suite
uv run ruff check .
uv run ruff format --check .
uv run mypy src scripts eval ui tests
uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80
```

---

## 4. Remaining Work Before Final Portfolio Release (Phase 6)

1. **Test live UI flow once:** Start `uvicorn` and `streamlit`, paste a real JD, watch the step-by-step progress bar complete, and save/update an application in `E:\jobpilot_data\jobpilot.db`.
2. **Label 30–50 real JDs & run full benchmark:** Use `uv run python -m eval.add_jd` to build your real evaluation set (~70% SDE-1/ML/AI, ~30% Backend/Data/DS), then run `uv run python -m eval.run_eval` across `4b_local`, `8b_local`, `cloud` (Gemini is configured in `.env`), and `router`. *(Tip: if local `parse` is slow on 4 GB VRAM, try `JARVIS_NUM_CTX=2048` during the parse benchmark.)*
3. **Record a short Streamlit demo GIF** for the README placeholder.
4. **Phase 6 (`README.md`):** Reply **"next phase"** whenever you want me to write the final portfolio-ready `README.md` (either with a `TBD` placeholder Results table now, or after you finish the full 30–50 JD benchmark so real GTX 1650 Ti numbers go straight into the top table).
