"""Unit tests for Phase 0 smoke test (mocked Ollama and OpenJarvis, no GPU/network)."""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

import smoke_test


def test_run_ollama_smoke_parses_reply_and_tokens_per_sec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ollama smoke test computes tokens/sec from eval_count and eval_duration."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": "Local-first AI runs models on your own device."},
        "eval_count": 20,
        "eval_duration": 500_000_000,  # 0.5 seconds -> 40.0 tok/s
    }
    mock_response.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_response

    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=mock_client))

    result = smoke_test.run_ollama_smoke(
        prompt="Hello",
        model="qwen3.5:4b",
        host="http://localhost:11434",
    )

    assert result.backend == "ollama"
    assert result.model == "qwen3.5:4b"
    assert result.reply == "Local-first AI runs models on your own device."
    assert result.completion_tokens == 20
    assert result.tokens_per_sec == pytest.approx(40.0)
    mock_client.post.assert_called_once()


def test_run_openjarvis_smoke_uses_jarvis_context_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenJarvis smoke test uses Jarvis.ask_full and extracts usage."""
    mock_jarvis = MagicMock()
    mock_jarvis.__enter__.return_value = mock_jarvis
    mock_jarvis.__exit__.return_value = None
    mock_jarvis.ask_full.return_value = {
        "content": "Local-first AI keeps data private.",
        "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        "model": "qwen3.5:4b",
        "engine": "ollama",
    }

    fake_openjarvis = ModuleType("openjarvis")
    fake_jarvis_cls = MagicMock(return_value=mock_jarvis)
    fake_openjarvis.Jarvis = fake_jarvis_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openjarvis", fake_openjarvis)

    result = smoke_test.run_openjarvis_smoke(prompt="Hello", model="qwen3.5:4b")

    assert result.backend == "openjarvis"
    assert result.model == "qwen3.5:4b"
    assert result.reply == "Local-first AI keeps data private."
    assert result.completion_tokens == 15
    assert result.tokens_per_sec >= 0.0
    fake_jarvis_cls.assert_called_once_with(engine_key="ollama", model="qwen3.5:4b")
    mock_jarvis.ask_full.assert_called_once_with(
        "Hello",
        context=False,
        temperature=0.2,
        max_tokens=512,
    )


def test_main_succeeds_with_mocked_backends(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify main returns 0 and logs both backend results when backends succeed."""
    ollama_res = smoke_test.SmokeResult(
        backend="ollama",
        model="qwen3.5:4b",
        reply="Ollama ok",
        completion_tokens=12,
        elapsed_sec=0.5,
        tokens_per_sec=24.0,
    )
    jarvis_res = smoke_test.SmokeResult(
        backend="openjarvis",
        model="qwen3.5:4b",
        reply="Jarvis ok",
        completion_tokens=10,
        elapsed_sec=0.5,
        tokens_per_sec=20.0,
    )

    monkeypatch.setattr(smoke_test, "run_ollama_smoke", lambda *a, **kw: ollama_res)
    monkeypatch.setattr(smoke_test, "run_openjarvis_smoke", lambda *a, **kw: jarvis_res)

    with caplog.at_level(logging.INFO):
        exit_code = smoke_test.main(["--model", "qwen3.5:4b"])

    assert exit_code == 0
    assert "Ollama ok" in caplog.text
    assert "Jarvis ok" in caplog.text


def test_main_returns_nonzero_on_ollama_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify main returns 1 when Ollama connection fails."""

    def _fail(*args: Any, **kwargs: Any) -> smoke_test.SmokeResult:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(smoke_test, "run_ollama_smoke", _fail)

    exit_code = smoke_test.main(["--model", "qwen3.5:4b"])
    assert exit_code == 1
