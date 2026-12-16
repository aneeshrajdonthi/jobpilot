"""API integration tests using FastAPI TestClient and a temporary SQLite database."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jobpilot.api import create_app
from jobpilot.config import Settings
from jobpilot.db import create_db_engine, create_session_factory, init_db
from jobpilot.rag import ProfileRetriever
from tests.conftest import FakeEmbeddingClient, FakeLLMClient


@pytest.fixture
def api_setup(tmp_path: Path) -> tuple[TestClient, Path, list[FakeLLMClient]]:
    """Build an isolated FastAPI TestClient with temp SQLite DB and mocked LLM/embedder."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "projects.md").write_text(
        "# Projects\n"
        "## Defect Classifier\n"
        "Fine-tuned PyTorch ResNet-18 on 1,800 images to 98.40% accuracy, served via FastAPI "
        "and ONNX Runtime in Docker at p50 59 ms.\n",
        encoding="utf-8",
    )
    store_dir = tmp_path / "vectorstore"
    embedder = FakeEmbeddingClient()
    ProfileRetriever(embedder).reindex(profile_dir, store_dir)

    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    parsed_json = json.dumps(
        {
            "title": "ML Engineer",
            "company": "Acme AI",
            "required_skills": ["PyTorch", "FastAPI", "Docker"],
            "nice_to_have_skills": ["ONNX"],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Deploy PyTorch models with FastAPI and ONNX.",
        }
    )
    fit_json = json.dumps(
        {
            "llm_score": 90.0,
            "semantic_matched_skills": [],
            "reasoning": "Strong match with Defect Classifier project.",
        }
    )
    tailored_json = json.dumps(
        {
            "bullets": [
                {
                    "text": "Fine-tuned PyTorch ResNet-18 on 1,800 images to 98.40% accuracy.",
                    "source_chunk_id": "projects.md#0",
                },
                {
                    "text": "Served PyTorch ResNet-18 via FastAPI and ONNX Runtime at p50 59 ms.",
                    "source_chunk_id": "projects.md#0",
                },
                {
                    "text": "Containerized FastAPI and ONNX Runtime inference in Docker.",
                    "source_chunk_id": "projects.md#0",
                },
            ],
            "outreach_message": (
                "Hi Acme AI, I fine-tuned PyTorch ResNet-18 (98.40% accuracy) and served it "
                "via FastAPI and ONNX Runtime in Docker."
            ),
        }
    )
    created_clients: list[FakeLLMClient] = []

    def llm_factory(_settings: Settings, _backend: str | None, _model: str | None) -> FakeLLMClient:
        client = FakeLLMClient([parsed_json, fit_json, tailored_json], model="fake-4b")
        created_clients.append(client)
        return client

    settings = Settings.model_construct(
        ollama_host="http://127.0.0.1:11434",
        llm_backend="ollama",
        default_model="qwen3.5:4b",
        embed_model="nomic-embed-text",
        vectorstore_dir=store_dir,
        data_dir=tmp_path,
        top_k=7,
    )
    app = create_app(
        settings=settings,
        session_factory=session_factory,
        llm_factory=llm_factory,
        embedder_factory=lambda _s: embedder,
    )
    return TestClient(app), store_dir, created_clients


def test_health_and_job_ingestion_validation(
    api_setup: tuple[TestClient, Path, list[FakeLLMClient]],
) -> None:
    """GET /health and POST /jobs validate inputs and persist postings."""
    client, _, _ = api_setup
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "database": "ok",
            "vectorstore_ready": True,
        }

        bad = client.post("/jobs", json={"raw_text": "   "})
        assert bad.status_code == 422

        created = client.post(
            "/jobs",
            json={"raw_text": "ML Engineer at Acme AI. Required: PyTorch, FastAPI, Docker."},
        )
        assert created.status_code == 201
        job_data = created.json()
        assert job_data["source_type"] == "text"

        fetched = client.get(f"/jobs/{job_data['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == job_data["id"]

        missing = client.get("/jobs/9999")
        assert missing.status_code == 404


def test_async_match_task_and_application_tracker_crud(
    api_setup: tuple[TestClient, Path, list[FakeLLMClient]],
) -> None:
    """POST /jobs/{id}/match returns 202, GET /tasks/{id} returns timings & match, tracker CRUD."""
    client, _, _ = api_setup
    with client:
        # 404 for unknown job
        assert client.post("/jobs/999/match").status_code == 404
        assert client.get("/tasks/unknown-task").status_code == 404

        job_resp = client.post(
            "/jobs",
            json={"raw_text": "ML Engineer at Acme AI. Required: PyTorch, FastAPI, Docker, ONNX."},
        )
        job_id = job_resp.json()["id"]

        match_resp = client.post(f"/jobs/{job_id}/match", json={"backend": "ollama"})
        assert match_resp.status_code == 202
        task_id = match_resp.json()["task_id"]

        task_state = client.get(f"/tasks/{task_id}")
        assert task_state.status_code == 200
        payload = task_state.json()
        assert payload["status"] == "completed"
        assert payload["current_step"] == "done"
        assert payload["progress_pct"] == 100
        assert set(payload["step_timings"].keys()) >= {
            "parse_ms",
            "retrieve_ms",
            "score_ms",
            "tailor_ms",
            "total_ms",
        }
        result = payload["result"]
        assert result["parsed_jd"]["title"] == "ML Engineer"
        assert result["fit_result"]["score"] > 90.0
        assert len(result["tailored_output"]["bullets"]) == 3

        # Save two applications and test filtering / sorting / patching
        app1 = client.post(
            "/applications",
            json={
                "job_id": job_id,
                "match_id": result["id"],
                "company": "Acme AI",
                "title": "ML Engineer",
                "status": "saved",
                "resume_variant": "ml_engineer",
                "fit_score": result["fit_result"]["score"],
                "notes": "Matched well",
            },
        )
        assert app1.status_code == 201
        app1_id = app1.json()["id"]

        app2 = client.post(
            "/applications",
            json={
                "job_id": job_id,
                "company": "Beta Systems",
                "title": "SDE-1",
                "status": "applied",
                "resume_variant": "sde_1",
                "fit_score": 72.0,
            },
        )
        assert app2.status_code == 201

        filtered = client.get(
            "/applications",
            params={"status": "saved", "resume_variant": "ml_engineer", "company": "acme"},
        )
        assert filtered.status_code == 200
        assert len(filtered.json()) == 1
        assert filtered.json()[0]["id"] == app1_id

        sorted_apps = client.get(
            "/applications",
            params={"sort_by": "fit_score", "sort_order": "asc"},
        )
        assert [a["fit_score"] for a in sorted_apps.json()] == [72.0, result["fit_result"]["score"]]

        patched = client.patch(
            f"/applications/{app1_id}",
            json={"status": "interview", "notes": "Tech screen Friday"},
        )
        assert patched.status_code == 200
        assert patched.json()["status"] == "interview"
        assert patched.json()["notes"] == "Tech screen Friday"

        assert client.patch("/applications/9999", json={"status": "offer"}).status_code == 404


def test_async_match_task_records_failure_when_vectorstore_missing(
    tmp_path: Path,
) -> None:
    """When vectorstore is missing, async task transitions cleanly to failed status."""
    db_url = f"sqlite:///{(tmp_path / 'fail.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    parsed_json = json.dumps(
        {
            "title": "ML Engineer",
            "company": "Acme",
            "required_skills": ["Python"],
            "nice_to_have_skills": [],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Build ML systems.",
        }
    )
    settings = Settings.model_construct(
        vectorstore_dir=tmp_path / "missing_vectorstore",
        data_dir=tmp_path,
        top_k=7,
    )
    app = create_app(
        settings=settings,
        session_factory=session_factory,
        llm_factory=lambda _s, _b, _m: FakeLLMClient([parsed_json]),
        embedder_factory=lambda _s: FakeEmbeddingClient(),
    )

    with TestClient(app) as client:
        job_id = client.post("/jobs", json={"raw_text": "ML Engineer Python"}).json()["id"]
        task_id = client.post(f"/jobs/{job_id}/match").json()["task_id"]
        state = client.get(f"/tasks/{task_id}").json()
        assert state["status"] == "failed"
        assert state["current_step"] == "failed"
        assert "Vector store not found" in state["error_message"]
