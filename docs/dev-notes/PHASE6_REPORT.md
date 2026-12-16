# JobPilot — Phase 6 Report

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. What Was Built

- **Portfolio-Ready [README.md](../../README.md):**
  - CI status badge pointing to `https://github.com/aneeshrajdonthi/jobpilot` plus Python and OpenJarvis/Ollama badges.
  - One-paragraph pitch summarizing JobPilot's offline-first local matching, RAG retrieval, per-chunk attribution guard, routing, and tracking capabilities.
  - Top **Results** section wrapped in `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` markers with `TBD` placeholders for `4b_local` (`qwen3.5:4b`), `8b_local` (`qwen3:8b`), `cloud` (`gemini-2.5-flash`), and `router`, plus header note `"Benchmark in progress: N=__ human-labeled JDs | Hardware: GTX 1650 Ti 4 GB | Context: JARVIS_NUM_CTX=4096"`.
  - Demo GIF placeholder at `docs/assets/demo.gif` ([docs/assets/.gitkeep](../assets/.gitkeep)).
  - Mermaid architecture diagram (`flowchart TB`), full features list, Windows PowerShell quickstart, experimental Docker note, design decisions & trade-offs, Known Issues, limitations & future work, and placeholder GitHub/LinkedIn links.
  - Verified zero personal résumé content or `.env` secrets appear in `README.md`.
- **Automated README Benchmark Updater ([eval/update_readme.py](../../eval/update_readme.py)):**
  - Reads `eval/results.json` and replaces only the content between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` in `README.md`, displaying hardware (`GTX 1650 Ti 4 GB`), context size (`JARVIS_NUM_CTX=4096`), `N`, dataset coverage, metrics table, and chart embeds.
  - Added unit tests in [tests/test_eval.py](../../tests/test_eval.py) verifying marker replacement and missing-marker failure handling.
- **Docker Non-Root Hardening ([Dockerfile](../../Dockerfile)):**
  - Added non-root `jobpilot` user/group (`uid/gid 10001`), pre-created `/app/data/...` and `/data/...`, ran `chown -R jobpilot:jobpilot /app /data`, and set `USER jobpilot`.
- **Repository Tidiness:**
  - Moved internal phase notes (`ANTIGRAVITY_PROMPT.md`, `PROGRESS_AND_QUESTIONS.md`, `PHASE3_REPORT.md`, `PHASE4_REPORT.md`, `PHASE5_AND_PROJECT_SUMMARY.md`, `PHASE5_REPORT_AND_QUESTIONS.md`) into `docs/dev-notes/`.

---

## 2. How to Run

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# 1. After labeling 30-50 real JDs and running the full benchmark, refresh README.md:
$env:JOBPILOT_LLM_TIMEOUT_SEC = "300"
uv run python -m eval.run_eval
uv run python -m eval.update_readme --hardware "GTX 1650 Ti 4 GB" --ctx 4096

# 2. Verify all quality checks:
uv run ruff check .
uv run ruff format --check .
uv run mypy src scripts eval ui tests
uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80
```

---

## 3. Verification Results

- `uv run ruff check .` ✅ (`All checks passed!`)
- `uv run ruff format --check .` ✅ (`64 files already formatted`)
- `uv run mypy src scripts eval ui tests` ✅ (`Success: no issues found in 52 source files`)
- `uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80` ✅ (`63 passed, 0 failed`, coverage **`88.97%`** on `src/jobpilot/`)
- Privacy check on `README.md` ✅ (no personal résumé entities or `.env` keys present)

---

## 4. Remaining Manual Steps

1. Configured `aneeshrajdonthi` GitHub and LinkedIn links in [README.md](../../README.md).
2. Label 30–50 real JDs with `uv run python -m eval.add_jd`, run `uv run python -m eval.run_eval`, and refresh the README table with `uv run python -m eval.update_readme`.
3. Record a Streamlit walkthrough GIF to `docs/assets/demo.gif`.
4. Commit and push to GitHub to run CI on `ubuntu-latest` and `windows-latest` (and optionally test `docker compose up --build` if Docker Desktop is installed).
