"""Unit tests for the JobPilot CLI (`parse`, `reindex`, `match`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jobpilot import cli
from jobpilot.config import Settings
from tests.conftest import FakeEmbeddingClient, FakeLLMClient


def test_cli_parse_file_outputs_json_and_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    test_settings: Settings,
) -> None:
    """`jobpilot parse` prints human-readable output and valid JSON with --json."""
    jd_file = tmp_path / "sample_jd.txt"
    jd_file.write_text("AI Engineer at OpenCorp\nSkills: Python, FastAPI", encoding="utf-8")

    payload = json.dumps(
        {
            "title": "AI Engineer",
            "company": "OpenCorp",
            "required_skills": ["Python", "FastAPI"],
            "nice_to_have_skills": [],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Develop AI agent backends.",
        }
    )

    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    monkeypatch.setattr(
        cli,
        "create_llm_client",
        lambda *args, **kwargs: FakeLLMClient([payload, payload]),
    )

    exit_code = cli.main(["parse", str(jd_file)])
    assert exit_code == 0
    out_text = capsys.readouterr().out
    assert "Title:            AI Engineer" in out_text
    assert "Company:          OpenCorp" in out_text

    exit_code_json = cli.main(["parse", str(jd_file), "--json"])
    assert exit_code_json == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["title"] == "AI Engineer"
    assert out_json["required_skills"] == ["Python", "FastAPI"]


def test_cli_parse_returns_nonzero_for_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    """`jobpilot parse` exits with code 1 when the input file does not exist."""
    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    exit_code = cli.main(["parse", str(tmp_path / "missing.txt")])
    assert exit_code == 1


def test_cli_reindex_and_match_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    test_settings: Settings,
) -> None:
    """`jobpilot reindex` builds FAISS store and `jobpilot match` runs full pipeline."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "resume.md").write_text(
        "# Experience\n"
        "## AI Engineer | Northwind Systems\n"
        "Built AWS Bedrock and OpenSearch RAG pipelines in Python and FastAPI "
        "for 3,000 employees across campuses with Docker.\n",
        encoding="utf-8",
    )
    store_dir = tmp_path / "vectorstore"

    jd_file = tmp_path / "jd.txt"
    jd_file.write_text(
        "AI Engineer at Acme\nRequired: Python, FastAPI, RAG\nNice: Docker",
        encoding="utf-8",
    )

    parsed_json = json.dumps(
        {
            "title": "AI Engineer",
            "company": "Acme",
            "required_skills": ["Python", "FastAPI", "RAG"],
            "nice_to_have_skills": ["Docker"],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Build RAG services in Python and FastAPI.",
        }
    )
    fit_json = json.dumps(
        {
            "llm_score": 88.0,
            "semantic_matched_skills": ["RAG"],
            "reasoning": (
                "Strong Python, FastAPI, and OpenSearch RAG experience at Northwind Systems."
            ),
        }
    )
    tailored_json = json.dumps(
        {
            "bullets": [
                {
                    "text": (
                        "Built AWS Bedrock and OpenSearch RAG pipelines in Python and FastAPI "
                        "at Northwind Systems."
                    ),
                    "source_chunk_id": "resume.md#0",
                },
                {
                    "text": (
                        "Delivered AWS Bedrock and Python FastAPI services for 3,000 employees "
                        "across campuses."
                    ),
                    "source_chunk_id": "resume.md#0",
                },
                {
                    "text": "Containerized Python and FastAPI RAG pipelines using Docker.",
                    "source_chunk_id": "resume.md#0",
                },
            ],
            "outreach_message": (
                "Hi Acme team, at Northwind Systems I built AWS Bedrock and OpenSearch RAG "
                "pipelines in Python and FastAPI and would love to discuss the AI Engineer role."
            ),
            "cited_sources": ["resume.md#0"],
        }
    )

    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    monkeypatch.setattr(cli, "create_embedding_client", lambda *a, **kw: FakeEmbeddingClient())
    monkeypatch.setattr(
        cli,
        "create_llm_client",
        lambda *a, **kw: FakeLLMClient([parsed_json, fit_json, tailored_json]),
    )

    rc_reindex = cli.main(
        ["reindex", "--profile-dir", str(profile_dir), "--store-dir", str(store_dir)]
    )
    assert rc_reindex == 0
    assert "Indexed 1 file(s)" in capsys.readouterr().out

    rc_match = cli.main(["match", str(jd_file), "--store-dir", str(store_dir), "--json"])
    assert rc_match == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["parsed_jd"]["title"] == "AI Engineer"
    assert payload["fit_result"]["score"] > 0
    assert len(payload["tailored_output"]["bullets"]) == 3
