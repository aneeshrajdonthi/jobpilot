# JobPilot — Phase 2 Fixes & Phase 3 Report

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. Phase 2 Fixes Applied

1. **Per-Chunk Attribution & `skills_summary.md` Isolation:**
   - Excluded `skills_summary.md` from narrative RAG retrieval and bullet generation (`exclude_sources` in [src/jobpilot/rag/store.py](src/jobpilot/rag/store.py), `retrieve_with_skill_context` in [src/jobpilot/rag/retriever.py](src/jobpilot/rag/retriever.py)) while keeping it as `extra_profile_text` for deterministic skill-overlap matching in [src/jobpilot/matching/scorer.py](src/jobpilot/matching/scorer.py).
   - Raised `JOBPILOT_TOP_K` default from `5` to `7` in [src/jobpilot/config.py](src/jobpilot/config.py) and [.env.example](.env.example).
   - Added `TailoredBullet(text, source_chunk_id)` in [src/jobpilot/schemas.py](src/jobpilot/schemas.py) and updated `verify_groundedness` in [src/jobpilot/generation/tailor.py](src/jobpilot/generation/tailor.py) to validate each bullet strictly against its cited `source_chunk_id` (detecting both ungrounded metrics and cross-chunk distinctive-term bleed).
   - Added regression test `test_regression_onnx_runtime_cross_chunk_mixup_is_caught` in [tests/test_generation.py](tests/test_generation.py).
   - **Live verification (`jobpilot match` with `qwen3.5:4b`):** `projects_ai_ml.md#3` was retrieved at rank 7 (`0.66`), fit scored `93.2/100` (`det=100.0`, `llm=85.0`), and all 5 generated bullets carried accurate per-chunk `source_chunk_id` citations with zero cross-project bleed.

2. **Known Issues in README:**
   - Added `## Known Issues` to [README.md](README.md) documenting the harmless `Failed to set up rate limiter: No module named 'openjarvis_rust'` warning from PyPI `OpenJarvis`.

3. **Mocked Cloud HTTP Coverage:**
   - Unified [src/jobpilot/llm/cloud.py](src/jobpilot/llm/cloud.py) on `httpx.Client` across OpenAI, Anthropic, and Gemini.
   - Added parameterized `httpx.MockTransport` tests in [tests/test_llm.py](tests/test_llm.py) covering success, invalid JSON (`StructuredOutputError`), `429`/`500` HTTP errors, and timeouts across all 3 providers (`cloud.py` coverage increased to `85%`).

4. **`.gitignore` Verification (`git check-ignore -v`):**
   ```text
   .gitignore:29:data/vectorstore/	data/vectorstore/
   .gitignore:31:data/profile/*	data/profile/resume_work_experience.md
   .gitignore:33:resumes/	resumes/
   .gitignore:26:*.db	test.db
   .gitignore:21:.env	.env
   ```

---

## 2. Phase 3: Local/Cloud Routing & Evaluation Harness

### What Was Built
- **Multi-Provider Cloud & Auto Key Selection:**
  - [src/jobpilot/llm/cloud.py](src/jobpilot/llm/cloud.py) & [src/jobpilot/llm/factory.py](src/jobpilot/llm/factory.py): supports `openai`, `anthropic`, `gemini`, and `auto` provider resolution (`OPENAI_API_KEY` -> `ANTHROPIC_API_KEY` -> `GEMINI_API_KEY`/`GOOGLE_API_KEY`).
  - `create_optional_cloud_client` skips cloud gracefully with a logged warning when no API key is configured.
- **Rule-Based `LLMRouter`:**
  - [src/jobpilot/llm/router.py](src/jobpilot/llm/router.py): configurable via `.env` (`JOBPILOT_ROUTER_MAX_LOCAL_CHARS=6000`, `JOBPILOT_ROUTER_MAX_LOCAL_SKILLS=12`, `JOBPILOT_ROUTER_AMBIGUOUS_FIT_LOW=45.0`, `JOBPILOT_ROUTER_AMBIGUOUS_FIT_HIGH=65.0`, `JOBPILOT_ROUTER_ESCALATE_ON_GUARD_FAILURE=true`).
  - Escalates local -> cloud on long inputs, high skill count, ambiguous deterministic fit scores, `StructuredOutputError`, and `HallucinationGuardError`.
  - Logs every routing decision with stage, target, reason, provider/model, and latency; tracks `cloud_share` and `total_cost_usd`.
- **Comparison Model Pulled:**
  - Pulled `qwen3:8b` (`5.2 GB`) to `E:\ollama\models`.
- **Human-Labeled Evaluation Dataset & Helper (No LLM Labeling):**
  - [eval/dataset.py](eval/dataset.py): `EvalJDItem` Pydantic schema, JSONL loader/validator, and role-distribution summary.
  - [eval/add_jd.py](eval/add_jd.py): interactive terminal CLI taking pasted JDs and human-supplied `target_role`, `expected_fit`, `expected_skills`, and `expected_project_chunks`.
  - [data/eval/jds.jsonl](data/eval/jds.jsonl) (5 synthetic examples: 80% `sde_1`/`ml_engineer`/`ai_engineer`, 20% `data_engineer`), [data/eval/template.jsonl](data/eval/template.jsonl), and [data/eval/README.md](data/eval/README.md).
- **Benchmark Runner & Report Generator:**
  - [eval/run_eval.py](eval/run_eval.py): evaluates `4b_local`, `8b_local`, `cloud` (skipped cleanly if unconfigured), and `router`, recording Skill Precision/Recall/F1, Fit MAE, Spearman $\rho$, Retrieval Hit Rate, Bullet Groundedness Rate, Invalid JSON Rate, Mean/P95 Latency, Tokens/sec, Cloud Share %, and Estimated Cost ($).
  - [eval/report.py](eval/report.py): writes [eval/results.md](eval/results.md) and matplotlib PNG charts ([eval/charts/quality_metrics.png](eval/charts/quality_metrics.png), [eval/charts/latency_throughput.png](eval/charts/latency_throughput.png)).

---

## 3. Commands to Run

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# 1. Add human-labeled JDs (target 30-50) & validate JSONL:
uv run python -m eval.add_jd
uv run python -m eval.dataset data\eval\jds.jsonl

# 2. Run benchmark across 4B, 8B, cloud (if key set), and router:
$env:JOBPILOT_LLM_TIMEOUT_SEC = "300"
uv run python -m eval.run_eval

# 3. Quality & test checks:
uv run ruff check .
uv run mypy src scripts eval tests
uv run pytest -v --cov=src/jobpilot --cov-report=term-missing
```

---

## 4. Verification & Live Results

- **Static & Unit Checks (all mocked, no GPU/network needed):**
  - `ruff check .` ✅
  - `mypy src scripts eval tests` ✅ (`41` source files clean)
  - `pytest -v --cov=src/jobpilot --cov-report=term-missing` ✅ (`51 passed, 0 failed`, coverage `88%` across `src/jobpilot/`)
- **Live Benchmark Verification (`--limit 2 --configs 4b_local cloud router` on GTX 1650 Ti):**
  - `4b_local` (`qwen3.5:4b`): Skill P/R/F1 `0.90 / 0.94 / 0.92`, Retrieval Hit `100.0%`, Grounded `100.0%`, Invalid JSON `0.0%`, Mean Latency `36.87s`, `7.2 tok/s`, Cloud Share `0.0%`.
  - `cloud`: skipped cleanly (`no cloud API key configured in .env`).
  - `router` (`qwen3.5:4b`): Skill P/R/F1 `0.90 / 0.94 / 0.92`, Retrieval Hit `100.0%`, Grounded `100.0%`, Invalid JSON `0.0%`, Mean Latency `40.70s`, `7.1 tok/s`, Cloud Share `0.0%`.
- **Notes on `qwen3:8b` (`8b_local`):**
  - `qwen3:8b` loads at `6.0 GB` (`61%/39% CPU/GPU` split) on 4 GB VRAM and took `163.9s` on a single parse call before a system sleep interrupted the initial full sweep. Set `JOBPILOT_LLM_TIMEOUT_SEC=300` (or higher) when running the full 4-config sweep over all 30–50 JDs.

---

## 5. Next Steps

1. Label your 30–50 JDs via `uv run python -m eval.add_jd` (and optionally add a cloud API key in `.env` with `JOBPILOT_CLOUD_ENABLED=true`), then run `uv run python -m eval.run_eval` for final Phase 6 benchmark charts.
2. Reply **"next phase"** when you are ready for **Phase 4: FastAPI + SQLite/SQLAlchemy/Alembic + Async BackgroundTasks + Streamlit UI**.
