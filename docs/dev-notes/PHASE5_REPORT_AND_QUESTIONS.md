# JobPilot — Phase 5 Report & Open Questions for Phase 6

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. What Was Done in Phase 5

### Formatting & Code Review Alignment
- Re-read [src/jobpilot/api/tasks.py](src/jobpilot/api/tasks.py), [src/jobpilot/api/app.py](src/jobpilot/api/app.py), [src/jobpilot/db/repository.py](src/jobpilot/db/repository.py), and [tests/test_db.py](tests/test_db.py) before formatting.
- Ran `uv run ruff format .` across the codebase (`11` files reformatted, `50` already formatted).
- Re-read and verified the 3 follow-up fixes applied during review:
  1. [.pre-commit-config.yaml](.pre-commit-config.yaml): `ruff` and `ruff-format` hooks run via `uv run` (`language: system`) so local pre-commit always matches `ruff==0.17.7` from [uv.lock](uv.lock) and CI.
  2. [docker-compose.yml](docker-compose.yml): defaulted `JOBPILOT_LLM_BACKEND` to `ollama` (which uses `OLLAMA_HOST=http://host.docker.internal:11434`) and set `OPENJARVIS_HOME=/data/openjarvis` instead of Windows `E:\openjarvis`.
  3. [eval/run_eval.py](eval/run_eval.py): writes a trailing newline (`"\n"`) on `eval/results.json` so `end-of-file-fixer` passes after benchmark runs.

### GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml))
- Matrix across `ubuntu-latest` and `windows-latest` (`fail-fast: false`, Python `3.12`).
- Runs `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src scripts eval ui tests`, and `uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80` (all mocked, no GPU/Ollama/network).

### Optional Docker Packaging
- [Dockerfile](Dockerfile): `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` image running `uv sync --frozen --no-dev` and bundling `src/`, `alembic/`, `ui/`, and `data/eval/`.
- [.dockerignore](.dockerignore): excludes `.venv`, `.git`, `.env`, `resumes/`, `data/profile/*.md`, `data/vectorstore/`, and `*.db`.
- [docker-compose.yml](docker-compose.yml): orchestrates `api` (`uvicorn`, `/health` check, persistent `jobpilot_db` volume, `./data` mount) and `ui` (`streamlit`) pointing at host Ollama.

### Pre-commit & Dependencies
- [.pre-commit-config.yaml](.pre-commit-config.yaml): `pre-commit-hooks` (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-toml`, `check-added-large-files`), `ruff`, `ruff-format`, and `mypy`.
- Added `pre-commit>=3.7.0` to `[dependency-groups] dev` in [pyproject.toml](pyproject.toml) and updated [uv.lock](uv.lock).

---

## 2. Verification Results

- `uv sync --locked` ✅
- `uv run pre-commit validate-config .pre-commit-config.yaml` ✅
- YAML parse check (`.github/workflows/ci.yml`, `docker-compose.yml`) ✅
- `uv run ruff check .` ✅ (`All checks passed!`)
- `uv run ruff format --check .` ✅ (`61 files already formatted`)
- `uv run mypy src scripts eval ui tests` ✅ (`Success: no issues found in 51 source files`)
- `uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80` ✅ (`62 passed, 0 failed`, coverage **`88.97%`** on `src/jobpilot/`)

---

## 3. Questions for You Before / During Phase 6

1. **Timing of Phase 6 (`README.md`):**
   - Should I wait until you label your 30–50 real job postings (`uv run python -m eval.add_jd`) and run `uv run python -m eval.run_eval` so the top **"Results"** table and charts reflect your full GTX 1650 Ti + Gemini benchmark, or write `README.md` first with `TBD` placeholders?
2. **Which configs to include in the full benchmark:**
   - Now that `GEMINI_API_KEY` is configured in `.env`, do you want the full benchmark to compare `4b_local` (`qwen3.5:4b`), `8b_local` (`qwen3:8b`), `cloud` (`gemini-2.5-flash`), and `router`, and will you lower `JARVIS_NUM_CTX=2048` if local `parse` latency is high?
3. **GitHub repository URL & LinkedIn link:**
   - What exact GitHub repository URL (e.g. `https://github.com/aneeshrajdonthi/jobpilot`) should be used in clone instructions and CI status badges? (I will leave the LinkedIn URL as a clear placeholder as requested.)
4. **Docker status & non-root hardening:**
   - Do you plan to test `docker compose up --build` locally before Phase 6, and would you like me to add a non-root `USER` to [Dockerfile](Dockerfile) as well?
5. **Demo GIF asset path:**
   - Where do you plan to save your Streamlit demo GIF (e.g. `docs/assets/demo.gif` or `assets/demo.gif`) so I can wire the exact image link/placeholder in `README.md`?
6. **Commit status of current Phase 5 changes:**
   - Note that the latest Phase 5 changes (including the reviewer's fixes) are staged in git and ready for you to commit/push when ready.
