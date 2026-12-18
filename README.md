# JobPilot — Local-First AI Job-Matching & Application Tracking Agent

[![CI](https://github.com/aneeshrajdonthi/jobpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/aneeshrajdonthi/jobpilot/actions/workflows/ci.yml)
![Python 3.11-3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![Local-first](https://img.shields.io/badge/local--first-OpenJarvis%20%2B%20Ollama-green)

**JobPilot** is a local-first AI agent that ingests job descriptions (raw text, files, or URLs), extracts structured requirements into validated Pydantic v2 schemas, retrieves the most relevant project and experience chunks from your personal Markdown résumé corpus using FAISS + local embeddings, computes a transparent deterministic + LLM fit score (0–100), drafts 3–5 per-chunk-attributed résumé bullets and a `<120`-word outreach note protected by a deterministic hallucination guard, and tracks every application lifecycle stage in SQLite/PostgreSQL. Built around [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) and [Ollama](https://ollama.com) to run **offline by default on consumer 4 GB VRAM hardware**, it supports configurable rule-based cloud escalation (OpenAI, Anthropic, or Gemini) and includes a reproducible evaluation harness comparing local 4B, local 8B, cloud, and routed execution.

---

## Results

<!-- RESULTS:START -->
> **Hardware & Context:** `N=30` real public JDs (AI-assisted reference labels) | `GTX 1650 Ti 4 GB` | `JARVIS_NUM_CTX=4096` | `top_k=7`

- **Dataset Coverage:** Total JDs: 30 | Primary targets (SDE-1/ML/AI): 21/30 (70%) | Breakdown: sde_1=7, ml_engineer=7, ai_engineer=7, backend_engineer=3, data_engineer=3, data_scientist=3
- **Last Run:** `2026-12-18T18:16:03.752872+00:00`

| Config | Model | Status | Skill P / R / F1 | Fit MAE | Spearman rho | Retrieval Hit | Grounded | Invalid JSON | Mean Latency | Tok/s | Cloud Share | Est. Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `4b_local` | `qwen3.5:4b` | completed | 0.29 / 0.67 / 0.39 | 18.90 | 0.52 | 72.4% | 90.0% | 0.0% | 128.77s | 2.4 | 0.0% | $0.0000 |
| `8b_local` | — | skipped | — | — | — | — | — | — | — | — | — | — |
| `cloud` | `gemini-2.5-flash` | completed | 0.40 / 0.76 / 0.51 | 16.36 | 0.63 | 73.3% | 100.0% | 0.0% | 3.26s | 79.7 | 100.0% | $0.0390 |
| `router` | `qwen3.5:4b` | completed | 0.33 / 0.70 / 0.44 | 20.37 | 0.54 | 73.3% | 93.3% | 0.0% | 24.12s | 11.2 | 67.0% | $0.0279 |

![Quality & Grounding Metrics](eval/charts/quality_metrics.png)

![Latency, Throughput & Cloud Share](eval/charts/latency_throughput.png)

- `8b_local` skipped: Partial CPU/RAM offload on 4 GB VRAM at JARVIS_NUM_CTX=4096 exceeded 300s per-call timeout across JDs 1-5
<!-- RESULTS:END -->

> After labeling 30–50 real job postings with `eval/add_jd.py` and running `eval/run_eval.py`, refresh the table above automatically:
> ```powershell
> uv run python -m eval.update_readme --hardware "GTX 1650 Ti 4 GB"
> ```

---

## Demo

![JobPilot Streamlit Demo](docs/assets/demo.gif)

*(End-to-end local match and application tracking walkthrough running via OpenJarvis + `qwen3.5:4b`.)*

---

## Architecture

```mermaid
flowchart TB
    User["CLI / Streamlit UI"] --> Ingest["JD Ingestion (Text, File, HTTPX + BS4)"]
    Ingest --> API["FastAPI Backend + BackgroundTasks"]
    API --> Lock["Serialized GPU Lock (_MATCH_LOCK)"]
    Lock --> Parse["1. Parse JD (ParsedJD JSON + 1-Retry)"]
    Parse --> Retrieve["2. Profile RAG (nomic-embed-text + FAISS)"]
    Retrieve --> Score["3. Fit Scorer (0.55 Det + 0.45 LLM)"]
    Score --> Tailor["4. Tailored Bullets + Per-Chunk Guard"]

    Parse --> Router["LLMRouter (Rule-Based Escalation)"]
    Score --> Router
    Tailor --> Router

    Router -->|"Default Local"| Local["OpenJarvis / Ollama (qwen3.5:4b / qwen3:8b)"]
    Router -->|"Length, Ambiguous Fit, JSON/Guard Fail"| Cloud["Optional CloudClient (OpenAI / Anthropic / Gemini)"]

    API --> DB["SQLAlchemy 2.x + Alembic (SQLite / Postgres)"]
```

---

## Features

- **Flexible JD Ingestion:** Accepts pasted text, local `.txt`/`.md` files, or HTTP(S) job URLs (`httpx` + `beautifulsoup4`/`lxml` with timeouts and HTML cleanup).
- **Strict Structured Outputs:** Every LLM stage (`ParsedJD`, `_LLMFitJudgement`, `TailoredOutput`) requests JSON, validates via Pydantic v2, retries once with error feedback on malformed output, and fails clearly via `StructuredOutputError`.
- **Section-Aware Profile RAG:** Indexes `data/profile/*.md` into a persistent cosine-similarity `FaissVectorStore` using `nomic-embed-text`, keeping `skills_summary.md` isolated for deterministic skill matching so keyword summaries never pollute narrative project retrieval.
- **Hybrid Fit Scoring:** Combines boundary-safe, alias-aware deterministic skill overlap ($S_{\text{det}}$) with LLM judgement ($S_{\text{llm}}$):
  $$S_{\text{fit}} = \text{round}\big(\text{clamp}(0.55 \cdot S_{\text{det}} + 0.45 \cdot S_{\text{llm}},\, 0,\, 100),\, 1\big)$$
- **Per-Chunk Hallucination Guard:** Every generated résumé bullet must cite a single `source_chunk_id`; `verify_groundedness` verifies all metrics and distinctive technical terms against **that specific chunk** to catch fabricated stats and cross-project attribution bleed.
- **Rule-Based Local/Cloud Routing:** `LLMRouter` logs every routing decision (`stage`, `target`, `reason`, `latency`, `cost_usd`) and escalates to cloud when JD length, skill count, ambiguous fit scores (`45–65`), JSON failures, or guard failures cross `.env` thresholds.
- **Async API & Tracker UI:** FastAPI `POST /jobs/{id}/match` returns `202 Accepted` with a `task_id` polled via `GET /tasks/{task_id}` (live step timings for `parse`, `retrieve`, `score`, `tailor`), backed by SQLAlchemy 2.x + Alembic (`saved`, `applied`, `interview`, `offer`, `rejected` + 6 `ResumeVariant` tracks) and a two-tab Streamlit UI.
- **Non-Circular Evaluation Harness:** Human-labeled JSONL schema (`eval/add_jd.py` + `eval/dataset.py`) and benchmark suite (`eval/run_eval.py`, `eval/report.py`) measuring Skill P/R/F1, Fit MAE, Spearman $\rho$, Retrieval Hit Rate, Groundedness Rate, Invalid JSON Rate, Latency, Tokens/sec, Cloud Share, and Cost.

---

## Windows Quickstart (PowerShell)

### 1. Prerequisites & Setup
```powershell
git clone https://github.com/aneeshrajdonthi/jobpilot.git
cd jobpilot

# Checks Python (3.11-3.13), uv, Ollama, nvidia-smi; sets E:\ storage;
# pulls qwen3.5:4b & nomic-embed-text; runs uv sync and jarvis init:
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1

# Optional: pull 8B comparison model to E:\ollama\models
$env:OLLAMA_MODELS = "E:\ollama\models"
ollama pull qwen3:8b

# Verify local Ollama + OpenJarvis inference
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv run python .\scripts\smoke_test.py
```

### 2. Index Your Profile & Run the CLI
1. Copy `data\profile.example.md` to `data\profile\resume.md` (all `data\profile\*.md` files are gitignored) and add your résumé / project notes.
2. Index and match:
```powershell
uv run jobpilot reindex
uv run jobpilot parse path\to\jd.txt
uv run jobpilot match path\to\jd.txt
# Or enable rule-based cloud routing (after setting an API key + JOBPILOT_CLOUD_ENABLED=true in .env):
uv run jobpilot match path\to\jd.txt --backend router
```

### 3. Launch FastAPI + Streamlit UI
Open two PowerShell terminals:
```powershell
# Terminal 1 — FastAPI backend (runs Alembic migrations automatically on startup)
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv run uvicorn jobpilot.api.app:app --host 127.0.0.1 --port 8000
```
```powershell
# Terminal 2 — Streamlit UI
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv run streamlit run ui\streamlit_app.py
```
API docs are available at `http://127.0.0.1:8000/docs` and the Streamlit app at `http://localhost:8501`.

### 4. Run the Evaluation Benchmark
```powershell
# Interactively paste & human-label real JDs (target 30-50, no LLM labeling):
uv run python -m eval.add_jd
uv run python -m eval.dataset data\eval\jds.jsonl

# Run 4b_local, 8b_local, cloud, and router benchmarks (keep JARVIS_NUM_CTX=4096):
$env:JOBPILOT_LLM_TIMEOUT_SEC = "300"
uv run python -m eval.run_eval
uv run python -m eval.update_readme --hardware "GTX 1650 Ti 4 GB"
```

### 5. Quality Checks & Tests (Mocked, Offline)
```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src scripts eval ui tests
uv run pytest -v --cov=src/jobpilot --cov-report=term-missing --cov-fail-under=80
```

### 6. Docker (Optional, Experimental)
> **Note:** Docker support is **optional and experimental** (not yet verified on a live Docker Desktop build). Ollama must be running on the host machine.

```powershell
docker compose up --build
```
The `api` container defaults to `JOBPILOT_LLM_BACKEND=ollama` with `OLLAMA_HOST=http://host.docker.internal:11434` and runs as a non-root `jobpilot` user.

---

## Design Decisions & Trade-offs

- **Local-First via OpenJarvis + Ollama:** Privacy-sensitive résumé and application data stays offline by default. Setting `OLLAMA_MODELS=E:\ollama\models`, `OPENJARVIS_HOME=E:\openjarvis`, and `JARVIS_NUM_CTX=4096` preserves limited `C:` space while keeping `qwen3.5:4b` responsive on 4 GB VRAM.
- **Rule-Based Routing (`LLMRouter`):** Instead of sending every request to paid cloud APIs or training a separate router upfront, interpretable thresholds (`input_chars`, `skill_count`, `ambiguous_fit`, plus automatic escalation on `StructuredOutputError` / `HallucinationGuardError`) keep routine matches free/local while catching edge cases.
- **Per-Chunk Grounding & `skills_summary.md` Isolation:** Early testing showed keyword-dense skill inventories outranking narrative project chunks and small 4B models blending tools across unrelated projects. Isolating `skills_summary.md` to deterministic overlap scoring and requiring per-bullet `source_chunk_id` attribution with cross-chunk bleed detection catches cross-project hallucinations before they reach the output (failures are retried, escalated, or rejected); the eval's groundedness rate measures how often generation passes the guard.
- **Reference & Human-Labeling Harness:** To avoid circular self-grading, `eval/add_jd.py` supports manual human-labeled JSONL ground truth; the current `N=30` benchmark evaluates real public Greenhouse job postings against curated AI-assisted reference labels (and `eval/add_jd.py` can swap in pure human annotations at any time).
- **Serialized GPU Task Queue:** Because FastAPI `BackgroundTasks` uses a thread pool, concurrent requests would load `4B` and `8B` models simultaneously and thrash 4 GB VRAM. Serializing execution behind `_MATCH_LOCK`, rolling back failed DB transactions, and failing interrupted tasks on startup keeps local inference predictable without requiring Redis/Celery.

---

## Known Issues

- **OpenJarvis rate-limiter warning:** On Windows wheels installed from PyPI (`OpenJarvis>=1.0.4`), OpenJarvis may log `Failed to set up rate limiter: No module named 'openjarvis_rust'`. This is harmless and inference proceeds normally without the optional Rust extension.
- **8B model offload on 4 GB VRAM:** `qwen3:8b` partially offloads to CPU/RAM (`~6.0 GB` in memory), resulting in high per-call latency; increase `JOBPILOT_LLM_TIMEOUT_SEC` (e.g. `300`) when benchmarking `8b_local`.

---

## Limitations & Future Work

- **Single-Node Concurrency:** `_MATCH_LOCK` serializes matches within one `uvicorn` process; scaling to multi-worker deployments would require an external task queue.
- **Database Migration Target:** Defaults to SQLite (WAL mode) at `E:\jobpilot_data\jobpilot.db`; swapping to PostgreSQL via `JOBPILOT_DATABASE_URL` works with SQLAlchemy/Alembic, though live Postgres testing is left for deployment.
- **Future Enhancements:** Browser extension for 1-click JD capture, PDF résumé export formatted directly from selected bullets, and calibration tuning of router thresholds using the 30–50 JD evaluation dataset.

---

## Links

- **Repository:** https://github.com/aneeshrajdonthi/jobpilot
- **LinkedIn:** https://www.linkedin.com/in/aneeshrajdonthi
