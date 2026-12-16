# Project Prompt: JobPilot — Local-First AI Job-Matching Agent

> Paste everything below the line into your coding agent. Work one phase at a time.

---

## ROLE
You are a senior software engineer with ML and AI engineering experience. You are building a portfolio project that must look production-quality to recruiters hiring for **SDE, ML Engineer and AI Engineer** roles. Write clean, typed, tested and documented code. Do not cut corners or leave TODO stubs unless I ask.

## PROJECT SUMMARY
**JobPilot** is a local-first AI agent that:
1. Ingests job descriptions (pasted text or a URL).
2. Parses them into structured data (title, company, required skills, nice-to-have skills, experience level, location).
3. Retrieves the most relevant parts of my résumé and project notes (RAG).
4. Scores how well I fit (0–100) with a short explanation of matched and missing skills.
5. Drafts 3–5 tailored résumé bullets and a short outreach message.
6. Tracks every application in a database (status: saved / applied / interview / offer / rejected).

It runs **offline by default** through **OpenJarvis** with local models served by **Ollama**. Hard tasks can optionally go to a cloud LLM API (local/cloud routing).

## MY MACHINE (design for this, do not assume more)
- OS: **Windows 11** (native, PowerShell). Docker is optional and must not be required to run locally.
- CPU: Intel i7-1165G7 (4 cores / 8 threads), RAM: 16 GB
- GPU: **NVIDIA GTX 1650 Ti, 4 GB VRAM**
- Disk: **C: has only ~35 GB free.** Store Ollama models and large data on **E:** (set `OLLAMA_MODELS=E:\ollama\models`).
- Default model: `qwen3.5:4b` (fits fully in VRAM). Optional comparison model: `qwen3:8b` (partial CPU offload, slow).
- Never pick models above about 8B parameters.

## TECH STACK
- Python 3.11+, managed with **uv**
- **OpenJarvis** as the agent framework (https://github.com/open-jarvis/OpenJarvis, docs: https://open-jarvis.github.io/OpenJarvis/)
- Ollama for local inference
- FastAPI (backend API) + Pydantic v2 (schemas)
- SQLite with SQLAlchemy 2.x (designed so Postgres can be swapped in)
- Embeddings and vector store: a small local embedding model via Ollama (e.g. `nomic-embed-text`) + ChromaDB or FAISS
- Streamlit for a simple UI
- pytest + pytest-cov, ruff (lint + format), mypy (type checks)
- GitHub Actions CI; Dockerfile + docker-compose.yml as an optional extra

## CRITICAL RULES
1. **Do not invent OpenJarvis APIs.** Before writing code that uses OpenJarvis, read its actual README and docs (and source if needed) and use only functions and classes that really exist. If something is unclear, tell me and stop. Do not guess.
2. Put all LLM calls behind one interface (`LLMClient` with `LocalOllamaClient`, `OpenJarvisClient` and an optional `CloudClient`) so models and engines can be swapped and **mocked in tests**.
3. Tests must not need a GPU, Ollama or network access. Mock the LLM layer.
4. Config comes from `.env` with a `.env.example`. Never hardcode secrets. Commit no API keys.
5. Use structured output: ask the LLM for JSON, validate with Pydantic, retry once on invalid JSON, then fail clearly.
6. Log with the `logging` module, not print.
7. After every phase: run `ruff check`, `mypy` and `pytest`, fix every failure, then **stop and give me a short report**: what you built, the commands to run it, test results, and any open issues. Wait for me to say "next phase".

## TARGET FOLDER STRUCTURE
```
jobpilot/
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
├── docker-compose.yml          (optional, Phase 5)
├── Dockerfile                  (optional, Phase 5)
├── .github/workflows/ci.yml
├── data/
│   ├── profile/                # my resume.md + project notes (user-provided)
│   └── eval/                   # labeled job postings for evaluation
├── src/jobpilot/
│   ├── __init__.py
│   ├── config.py               # settings via pydantic-settings
│   ├── llm/                    # LLMClient interface, ollama/openjarvis/cloud clients, router
│   ├── ingest/                 # JD fetch (URL) + parse into structured schema
│   ├── rag/                    # chunking, embeddings, vector store, retriever
│   ├── matching/               # fit scoring + explanation
│   ├── generation/             # tailored bullets + outreach message
│   ├── db/                     # SQLAlchemy models, session, repository
│   ├── api/                    # FastAPI app + routers
│   └── schemas.py              # Pydantic models
├── ui/streamlit_app.py
├── eval/
│   ├── run_eval.py             # benchmark harness
│   └── report.py               # makes charts + markdown table
└── tests/
    ├── conftest.py             # fixtures, mocked LLM
    └── test_*.py
```

## PHASES

### Phase 0: Environment setup (write instructions and scripts, do not run installs without asking me)
- `scripts/setup_windows.ps1`: checks Python, uv, Ollama and `nvidia-smi`; sets `OLLAMA_MODELS` to E:; pulls `qwen3.5:4b` and `nomic-embed-text`.
- Steps to install OpenJarvis as its docs describe (`uv sync`, `jarvis init`).
- A `scripts/smoke_test.py` that sends one prompt through Ollama and through OpenJarvis and prints the reply and tokens/sec.
- **Done when:** the smoke test works on my machine.

### Phase 1: Core pipeline (CLI only)
- Pydantic schemas: `JobPosting`, `ParsedJD`, `FitResult`, `TailoredOutput`.
- JD ingestion: plain text, and URL fetch with `httpx` + `selectolax`/BeautifulSoup (timeouts, user-agent, error handling).
- JD parser using the LLM with JSON output + validation.
- CLI: `uv run jobpilot parse <file-or-url>` prints the parsed JD.
- Tests with a mocked LLM.

### Phase 2: RAG + matching + generation
- Chunk and embed `data/profile/*.md`, persist the vector store, add a `reindex` command.
- Retriever returns the top-k profile chunks for a parsed JD.
- Fit scorer: combines a deterministic skill-overlap score with an LLM judgement, and returns score, matched skills, missing skills and reasoning. Document the formula.
- Generator: 3–5 tailored résumé bullets (must use only facts from my retrieved profile, never invent experience) + an outreach note under 120 words.
- CLI: `uv run jobpilot match <jd>`.
- Tests: retrieval ranking, score formula edge cases, hallucination guard (bullets reference only provided facts).

### Phase 3: Local/cloud routing + evaluation harness (the ML part)
- `LLMRouter`: rule-based routing (e.g. long or complex inputs or low-confidence outputs go to the cloud if enabled; otherwise local). Make it configurable and log every decision.
- `data/eval/`: a format for 30–50 labeled JDs (`expected_fit` 0–100, `expected_skills`). Create 5 synthetic examples and give me a template to fill in the rest.
- `eval/run_eval.py`: runs configs (4B local, 8B local, cloud, router) and records skill-extraction precision/recall/F1, fit-score MAE and Spearman correlation, latency, tokens/sec, invalid-JSON rate, estimated cloud cost.
- `eval/report.py`: writes `eval/results.md` + PNG charts with matplotlib.

### Phase 4: Backend + persistence + UI (the SDE part)
- SQLAlchemy models: `Application`, `JobPostingRecord`, `MatchResult`.
- FastAPI endpoints: `POST /jobs` (ingest), `POST /jobs/{id}/match`, `GET /applications`, `PATCH /applications/{id}` (status), `GET /health`.
- Error handling, request validation, OpenAPI docs.
- Streamlit UI: paste a JD, see score + skills + bullets, save to tracker, view the application table.
- API tests with FastAPI `TestClient` and a temporary SQLite database.

### Phase 5: Quality, CI, packaging
- GitHub Actions: ruff, mypy, pytest with coverage (target ≥ 80% on `src/`), on Windows and Ubuntu.
- Optional Dockerfile + docker-compose (API + UI; Ollama runs on the host).
- `pre-commit` config.

### Phase 6: README (portfolio-ready)
- One-paragraph pitch, a mermaid architecture diagram, a features list.
- Quickstart for Windows (copy-paste PowerShell).
- **Benchmark section** with the real numbers and charts from Phase 3, run on my GTX 1650 Ti.
- Design decisions and trade-offs (why local-first, why routing, how hallucination is controlled).
- Limitations and future work.
- Placeholder for a demo GIF.

## OUTPUT FORMAT FOR EACH PHASE REPORT
```
## Phase N report
- Built: ...
- Files changed: ...
- How to run: <PowerShell commands>
- Checks: ruff ✅/❌, mypy ✅/❌, pytest X passed / Y failed, coverage Z%
- Assumptions made: ...
- Open issues / questions for me: ...
```

Start with **Phase 0**. First read the OpenJarvis README and docs, summarize the real install steps and the API you will use in 10 lines or fewer, then continue.
