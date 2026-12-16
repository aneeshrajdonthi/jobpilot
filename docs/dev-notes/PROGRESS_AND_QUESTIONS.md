# JobPilot — Progress Summary (Phases 0–2) & Questions for Upcoming Phases

> Generated on 2026-12-16 for workspace `E:\<project>\OpenJarvis`.

---

## 1. Completed Phases Summary

### Environment Verified (Windows 11)
- **OS / Shell:** Windows 11 native PowerShell
- **GPU:** `NVIDIA GeForce GTX 1650 Ti with Max-Q Design` (4096 MiB VRAM)
- **Python / Tooling:** Python `3.12.2`, `uv 0.13.15`, `ollama 0.40.22`, `OpenJarvis 1.0.4`
- **Storage Layout:** `OLLAMA_MODELS=E:\ollama\models`, `OPENJARVIS_HOME=E:\openjarvis`, `JOBPILOT_DATA_DIR=E:\jobpilot_data`

---

### Phase 0: Environment Setup & Smoke Test
- **Built:**
  - [scripts/setup_windows.ps1](scripts/setup_windows.ps1): verifies Python (3.11–3.13), `uv`, `ollama`, and `nvidia-smi`; configures `E:\` paths for Ollama models and OpenJarvis state; pulls `qwen3.5:4b` and `nomic-embed-text`; runs `uv sync`; and initializes OpenJarvis (`uv run jarvis init --engine ollama --no-download --host http://127.0.0.1:11434`).
  - [scripts/smoke_test.py](scripts/smoke_test.py): sends a prompt through direct Ollama (`/api/chat`) and OpenJarvis (`Jarvis.ask_full(..., context=False)`), reporting reply and tokens/sec via `logging`.
  - Project base: [pyproject.toml](pyproject.toml), [.env.example](.env.example), [.gitignore](.gitignore), [README.md](README.md), [src/jobpilot/__init__.py](src/jobpilot/__init__.py), [tests/test_smoke.py](tests/test_smoke.py).
- **Key Hardware/OS Findings Solved:**
  - Defaulted `OLLAMA_HOST=http://127.0.0.1:11434` to avoid Windows IPv6 (`::1`) `localhost` connection timeouts against Ollama.
  - Set `JARVIS_NUM_CTX=4096` (vs OpenJarvis's `16384` default) and `think=False` on direct Ollama calls so `qwen3.5:4b` stays responsive on 4 GB VRAM (`50%/50% CPU/GPU` split).
- **Live Smoke Test Results (`qwen3.5:4b`):**
  - Direct Ollama: `26` tokens in `3.02s` (`12.16 tok/s`)
  - OpenJarvis SDK: `25` tokens in `3.42s` (`7.31 tok/s`)
- **Checks:** `ruff` ✅, `mypy` ✅, `pytest` ✅ (`4 passed`).

---

### Phase 1: Core Pipeline (CLI Only)
- **Built:**
  - [src/jobpilot/config.py](src/jobpilot/config.py): typed `Settings` via `pydantic-settings` reading `.env`.
  - [src/jobpilot/schemas.py](src/jobpilot/schemas.py): Pydantic v2 models `JobPosting`, `ParsedJD`, `FitResult`, and `TailoredOutput` (with skill deduplication, bullet count `3–5`, and outreach `<= 120` words).
  - [src/jobpilot/llm/](src/jobpilot/llm/): unified `LLMClient` interface (`base.py`) with 1-retry structured JSON validation (`generate_structured` -> `StructuredOutputError`), `LocalOllamaClient` (`ollama.py`), `OpenJarvisClient` (`openjarvis_client.py`), optional `CloudClient` (`cloud.py` for OpenAI/Anthropic), and `create_llm_client` (`factory.py`).
  - [src/jobpilot/ingest/](src/jobpilot/ingest/): `ingest_jd` supporting raw `--text`, local files, and HTTP(S) URLs (`httpx` + `beautifulsoup4`/`lxml`), plus `parse_jd`.
  - [src/jobpilot/cli.py](src/jobpilot/cli.py): `uv run jobpilot parse <file-or-url>` (`--text`, `--backend`, `--model`, `--json`).
  - Mocked tests: [tests/conftest.py](tests/conftest.py), [tests/test_schemas.py](tests/test_schemas.py), [tests/test_llm.py](tests/test_llm.py), [tests/test_ingest.py](tests/test_ingest.py), [tests/test_cli.py](tests/test_cli.py).
- **Live Parse Check (`qwen3.5:4b`):**
  - `uv run jobpilot parse "..." --text --backend ollama --json` parsed `"Senior ML Engineer"` at `"Acme AI"` (`5` required, `2` nice-to-have skills) in `25.86s`.
- **Checks:** `ruff` ✅, `mypy` ✅, `pytest` ✅ (`22 passed`).

---

### Phase 2: RAG + Matching + Generation
- **Built:**
  - Distilled all 6 PDF résumés in `resumes/` into 4 factual markdown files under `data/profile/` (`resume_work_experience.md`, `projects_ai_ml.md`, `projects_backend_data_sde.md`, `skills_summary.md`, all gitignored) plus committed [data/profile.example.md](data/profile.example.md).
  - [src/jobpilot/rag/](src/jobpilot/rag/):
    - `chunker.py`: markdown heading-aware overlapping chunker (`ProfileChunk`, `chunk_markdown`, `load_profile_chunks`).
    - `embeddings.py`: `EmbeddingClient` + `OllamaEmbeddingClient` (`nomic-embed-text` via `/api/embed` with `/api/embeddings` fallback).
    - `store.py`: persistent `FaissVectorStore` (`IndexFlatIP` on L2-normalized vectors -> `data/vectorstore/index.faiss` + `chunks.json`).
    - `retriever.py`: `ProfileRetriever` (`reindex`, `retrieve_for_jd`, `retrieve_query`).
  - [src/jobpilot/matching/scorer.py](src/jobpilot/matching/scorer.py):
    - Deterministic skill-overlap score $S_{\text{det}} = 100 \times (0.80 r + 0.20 n)$ (falling back to $100r$, $100n$, or neutral $50.0$ when no skills are listed), with boundary-safe alias matching (`C++`, `Java` vs `JavaScript`, `R` vs `React`).
    - Combined fit score $S_{\text{fit}} = \text{round}(\text{clamp}(0.55 \cdot S_{\text{det}} + 0.45 \cdot S_{\text{llm}},\, 0,\, 100),\, 1)$ (or $S_{\text{llm}}$ when no skills are listed).
  - [src/jobpilot/generation/tailor.py](src/jobpilot/generation/tailor.py):
    - Generates 3–5 tailored résumé bullets + `<120`-word outreach note.
    - Deterministic hallucination guard (`verify_groundedness`) checks numeric/metric grounding and domain-token overlap against retrieved chunks, retrying once before raising `HallucinationGuardError`.
  - CLI subcommands in [src/jobpilot/cli.py](src/jobpilot/cli.py): `uv run jobpilot reindex` and `uv run jobpilot match <jd>`.
  - Mocked tests: [tests/test_rag.py](tests/test_rag.py), [tests/test_matching.py](tests/test_matching.py), [tests/test_generation.py](tests/test_generation.py), [tests/test_cli.py](tests/test_cli.py).
- **Live Reindex & Match (`nomic-embed-text` + `qwen3.5:4b`):**
  - `uv run jobpilot reindex`: indexed `4` markdown files into `20` chunks (`dim=768`) in `data/vectorstore/`.
  - `uv run jobpilot match ...`: scored `92.7/100` (`det=93.3`, `llm=92.0`), retrieved top-5 chunks, and generated 3 grounded bullets + 72-word outreach message.
- **Checks:** `ruff` ✅ (`All checks passed!`), `mypy` ✅ (`33` source files clean), `pytest` ✅ (`34 passed, 0 failed`, `85%` coverage on `src/jobpilot/`).

---

## 2. Open Observations & Questions From Phases 0–2

1. **Chunk attribution with `skills_summary.md`:**
   - During the live `qwen3.5:4b` run, `skills_summary.md` ranked ahead of `projects_ai_ml.md` in top-5 retrieval. Because `skills_summary.md` lists technologies without project narratives, `qwen3.5:4b` blended `ONNX Runtime` into the Northwind Systems Insight Cards bullet instead of citing the *Sample Defect Classifier* project.
   - **Question:** Should we raise default `JOBPILOT_TOP_K` from `5` to `7–8`, exclude `skills_summary.md` from bullet generation (keeping it only for deterministic skill matching), or leave it as-is for Phase 3 benchmarking so the eval harness measures it objectively?
2. **OpenJarvis Rust extension warning:**
   - The PyPI `OpenJarvis 1.0.4` wheel logs `Failed to set up rate limiter: No module named 'openjarvis_rust'` when calling `Jarvis`, though inference runs normally. No action required unless you want to build `openjarvis_rust` from source with Rust.
3. **Cloud client unit test coverage:**
   - `src/jobpilot/llm/cloud.py` currently has `25%` coverage (only key validation & factory guard tested so far). Should we add mocked OpenAI/Anthropic HTTP tests in Phase 3 so `cloud.py` is thoroughly covered too?

---

## 3. Questions & Decisions Needed for Future Phases (Phases 3–6)

### Phase 3: Local/Cloud Routing + Evaluation Harness
1. **Cloud API provider for live benchmarks:**
   - Do you have an `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or Gemini API key you want to use in `.env` for the Phase 3 cloud comparison run, or should the cloud eval config support skipping gracefully / using whichever key is configured?
2. **Pulling `qwen3:8b` for comparison:**
   - Do you want to pull `qwen3:8b` (~5 GB to `E:\ollama\models`) to run real `4B vs 8B` GTX 1650 Ti comparison numbers in `eval/run_eval.py`? (Note: `qwen3:8b` will partially offload to system RAM/CPU on 4 GB VRAM and run noticeably slower than `qwen3.5:4b`.)
3. **Routing rules (`LLMRouter`):**
   - What default thresholds do you want for escalating local -> cloud (when `JOBPILOT_CLOUD_ENABLED=true`)? Proposed defaults:
     - Long/dense JD input (`len(raw_text) > 6000` chars or `> 12` listed skills)
     - High-stakes / ambiguous fit (`45 <= det_score <= 65`) or local structured-output/hallucination-guard retry failure
     - Configurable via `.env` (`JOBPILOT_ROUTER_MAX_LOCAL_CHARS`, etc.)
4. **Evaluation dataset composition (`data/eval/`):**
   - Should the 5 synthetic examples + template for the 30–50 labeled JDs span all 6 of your target tracks (`AI Engineer`, `ML Engineer`, `Backend Engineer`, `Data Engineer`, `Data Scientist`, `SDE-1`)?
   - Do you want to label the remaining 25–45 real JDs yourself after I provide the JSON/JSONL schema and validator, or should I help structure a helper script to import pasted JDs into the eval dataset?

### Phase 4: Backend (FastAPI) + Persistence (SQLite/SQLAlchemy) + UI (Streamlit)
5. **Database path:**
   - Keep default SQLite at `./data/jobpilot.db` (already on `E:\<project>\OpenJarvis\data\`) or `E:\jobpilot_data\jobpilot.db`?
6. **Extra application tracker fields:**
   - Beyond `status` (`saved` / `applied` / `interview` / `offer` / `rejected`), `job_url`, `notes`, and timestamps, would you like `resume_variant` (e.g., which of your 6 target tracks you applied with) or `company` / `title` filters in the API and Streamlit table?
7. **Latency UX in API/UI:**
   - On GTX 1650 Ti with `qwen3.5:4b`, a full `parse -> score -> tailor` pipeline makes 3 LLM calls (~30–60s total). Should `POST /jobs/{id}/match` run synchronously with clear progress/spinner in Streamlit, or also expose step timings in the response?

### Phase 5: Quality, CI, Packaging
8. **CI matrix & coverage threshold:**
   - Confirm enforcing `--cov-fail-under=80` across both `ubuntu-latest` and `windows-latest` in `.github/workflows/ci.yml` (all mocked, no Ollama/GPU in CI).
9. **Docker target:**
   - Confirm optional `Dockerfile` + `docker-compose.yml` running `api` (FastAPI) + `ui` (Streamlit) and pointing `OLLAMA_HOST` to `http://host.docker.internal:11434`.

### Phase 6: Portfolio-Ready README
10. **Links & branding:**
    - Should the README include your GitHub (`github.com/aneeshrajdonthi`) and LinkedIn links, and do you plan to record a terminal/Streamlit demo GIF to drop into the placeholder?

---

*Reply with your preferences (or simply **"next phase"** to proceed to Phase 3 with the proposed defaults).*
