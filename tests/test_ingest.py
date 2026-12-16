"""Unit tests for JD ingestion (text, file, URL) and structured JD parser."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from jobpilot.ingest import (
    JDIngestionError,
    extract_text_from_html,
    fetch_url_jd,
    ingest_jd,
    is_url,
    parse_jd,
)
from jobpilot.schemas import JobPosting
from tests.conftest import FakeLLMClient


def test_is_url_accepts_only_http_https() -> None:
    """is_url accepts http/https URLs and rejects file paths or other schemes."""
    assert is_url("https://example.com/jobs/123")
    assert is_url("http://localhost:8080/jd")
    assert not is_url("ftp://example.com/jd")
    assert not is_url("data/jd.txt")


def test_extract_text_from_html_strips_scripts_and_prefers_main() -> None:
    """HTML extraction keeps job content, captures <title>, and drops scripts/styles."""
    html = """
    <html>
      <head>
        <title>ML Engineer - Acme</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("tracking");</script>
      </head>
      <body>
        <nav>Home | About</nav>
        <main>
          <h1>ML Engineer</h1>
          <p>Build production LLM and RAG pipelines using Python, PyTorch, and FastAPI.</p>
          <p>Location: Remote. 3+ years of software or ML engineering experience required.</p>
        </main>
      </body>
    </html>
    """
    text, title = extract_text_from_html(html)
    assert title == "ML Engineer - Acme"
    assert "ML Engineer" in text
    assert "FastAPI" in text
    assert "tracking" not in text
    assert "display: none" not in text


def test_fetch_url_jd_parses_html_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_url_jd fetches HTML over HTTP and extracts JobPosting."""
    mock_resp = MagicMock()
    mock_resp.url = "https://jobs.example.com/ml"
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.text = (
        "<html><head><title>AI Engineer</title></head>"
        "<body><main><p>We need Python, SQL, and Docker expertise for AI systems.</p></main></body>"
        "</html>"
    )
    mock_resp.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.get.return_value = mock_resp
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=mock_client))

    posting = fetch_url_jd("https://jobs.example.com/ml")
    assert posting.source_type == "url"
    assert posting.page_title == "AI Engineer"
    assert "Python, SQL, and Docker" in posting.raw_text


def test_fetch_url_jd_handles_timeout_and_http_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fetch_url_jd raises JDIngestionError cleanly on timeout or HTTP error."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.get.side_effect = httpx.TimeoutException("timed out")
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=mock_client))

    with pytest.raises(JDIngestionError, match="Timed out"):
        fetch_url_jd("https://jobs.example.com/slow", timeout_sec=5.0)


def test_ingest_jd_from_file_text_and_missing_source(tmp_path: Path) -> None:
    """ingest_jd loads local files, raw inline text, and rejects missing files."""
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text("Backend Engineer\nSkills: Python, FastAPI, SQL", encoding="utf-8")

    file_posting = ingest_jd(str(jd_file))
    assert file_posting.source_type == "file"
    assert "FastAPI" in file_posting.raw_text

    text_posting = ingest_jd("Looking for Data Engineer with Spark and Python", is_text=True)
    assert text_posting.source_type == "text"
    assert text_posting.source == "inline"

    with pytest.raises(JDIngestionError, match="neither a valid http"):
        ingest_jd(str(tmp_path / "does_not_exist.txt"))


def test_parse_jd_returns_structured_schema(sample_jd_text: str) -> None:
    """parse_jd sends prompt to LLMClient and returns validated ParsedJD."""
    expected_json = json.dumps(
        {
            "title": "Senior Machine Learning Engineer",
            "company": "Acme AI",
            "required_skills": ["Python", "PyTorch", "FastAPI", "Docker", "SQL"],
            "nice_to_have_skills": ["Kubernetes", "vLLM", "Ollama"],
            "experience_level": "senior",
            "location": "Bengaluru / Hybrid",
            "summary": "Build production RAG and LLM pipelines.",
        }
    )
    fake_llm = FakeLLMClient([expected_json])
    posting = JobPosting(source="jd.txt", source_type="file", raw_text=sample_jd_text)

    parsed = parse_jd(posting, fake_llm)

    assert parsed.title == "Senior Machine Learning Engineer"
    assert parsed.company == "Acme AI"
    assert "PyTorch" in parsed.required_skills
    assert "Ollama" in parsed.nice_to_have_skills
    assert parsed.experience_level == "senior"
