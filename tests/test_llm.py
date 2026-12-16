"""Unit tests for LLMClient, structured JSON retry, and local/cloud backends."""

from __future__ import annotations

import json
import logging
import sys
from types import ModuleType
from unittest.mock import MagicMock

import httpx
import pytest

from jobpilot.config import Settings
from jobpilot.llm import (
    CloudClient,
    LocalOllamaClient,
    OpenJarvisClient,
    StructuredOutputError,
    create_llm_client,
    create_optional_cloud_client,
    extract_json_object,
)
from jobpilot.schemas import ParsedJD
from tests.conftest import FakeLLMClient


def test_extract_json_object_handles_think_tags_and_fences() -> None:
    """extract_json_object strips <think> blocks and markdown code fences."""
    raw = (
        "<think>reasoning about json</think>\n"
        "```json\n"
        '{"title": "AI Engineer", "company": "Acme"}\n'
        "```"
    )
    assert extract_json_object(raw) == {"title": "AI Engineer", "company": "Acme"}


def test_generate_structured_retries_once_and_recovers() -> None:
    """generate_structured retries once when the first response is invalid JSON."""
    valid_payload = json.dumps(
        {
            "title": "ML Engineer",
            "company": "Acme AI",
            "required_skills": ["Python", "PyTorch"],
            "nice_to_have_skills": ["Docker"],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Build ML systems.",
        }
    )
    fake = FakeLLMClient(["not valid json {{{", valid_payload])

    parsed, resp = fake.generate_structured("Extract JD", ParsedJD)

    assert parsed.title == "ML Engineer"
    assert parsed.required_skills == ["Python", "PyTorch"]
    assert resp.provider == "fake"
    assert len(fake.calls) == 2
    assert "not valid JSON" in fake.calls[1]["prompt"]


def test_generate_structured_raises_after_two_failures() -> None:
    """generate_structured raises StructuredOutputError if retry also fails."""
    fake = FakeLLMClient(['{"missing_title": true}', "still broken"])

    with pytest.raises(StructuredOutputError, match="after 2 attempts"):
        fake.generate_structured("Extract JD", ParsedJD)

    assert len(fake.calls) == 2


def test_local_ollama_client_parses_chat_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalOllamaClient sends /api/chat payload and computes tokens/sec."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "message": {"content": '{"title": "SDE"}'},
        "prompt_eval_count": 30,
        "eval_count": 15,
        "eval_duration": 500_000_000,
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=mock_client))

    client = LocalOllamaClient(model="qwen3.5:4b", host="http://127.0.0.1:11434")
    res = client.generate("Parse this", system_prompt="Be concise", json_mode=True)

    assert res.content == '{"title": "SDE"}'
    assert res.provider == "ollama"
    assert res.prompt_tokens == 30
    assert res.completion_tokens == 15
    assert res.tokens_per_sec == pytest.approx(30.0)

    posted_json = mock_client.post.call_args.kwargs["json"]
    assert posted_json["format"] == "json"
    assert posted_json["think"] is False
    assert posted_json["messages"][0]["role"] == "system"


def test_openjarvis_client_uses_jarvis_ask_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenJarvisClient delegates to openjarvis.Jarvis.ask_full(context=False)."""
    mock_jarvis = MagicMock()
    mock_jarvis.__enter__.return_value = mock_jarvis
    mock_jarvis.__exit__.return_value = None
    mock_jarvis.ask_full.return_value = {
        "content": "hello world",
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
        "model": "qwen3.5:4b",
    }
    fake_mod = ModuleType("openjarvis")
    fake_cls = MagicMock(return_value=mock_jarvis)
    fake_mod.Jarvis = fake_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openjarvis", fake_mod)

    client = OpenJarvisClient(model="qwen3.5:4b")
    res = client.generate("Say hi", system_prompt="System", json_mode=True)

    assert res.content == "hello world"
    assert res.provider == "openjarvis"
    assert res.completion_tokens == 8
    query_sent = mock_jarvis.ask_full.call_args.args[0]
    assert "System" in query_sent
    assert "/no_think" in query_sent
    assert mock_jarvis.ask_full.call_args.kwargs["context"] is False


def test_cloud_client_requires_api_key_and_factory_guards_cloud(
    test_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CloudClient requires an API key, and optional factory warns cleanly when missing."""
    with pytest.raises(ValueError, match="API key is required"):
        CloudClient(provider="openai", api_key=None)

    with pytest.raises(ValueError, match="JOBPILOT_CLOUD_ENABLED is false"):
        create_llm_client(test_settings, backend="cloud")

    cloud_on_no_key = test_settings.model_copy(update={"cloud_enabled": True})
    with caplog.at_level(logging.WARNING):
        assert create_optional_cloud_client(cloud_on_no_key) is None
    assert "no API key is configured" in caplog.text

    ollama_client = create_llm_client(test_settings, backend="ollama")
    assert isinstance(ollama_client, LocalOllamaClient)

    jarvis_client = create_llm_client(test_settings, backend="openjarvis")
    assert isinstance(jarvis_client, OpenJarvisClient)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_cloud_client_success_across_all_providers(provider: str) -> None:
    """Mocked httpx.MockTransport verifies success paths for OpenAI, Anthropic, and Gemini."""

    def handler(request: httpx.Request) -> httpx.Response:
        if provider == "openai":
            assert request.url.path == "/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer test-key"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"title": "SDE"}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        if provider == "anthropic":
            assert request.url.path == "/v1/messages"
            assert request.headers["x-api-key"] == "test-key"
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"title": "SDE"}'}],
                    "usage": {"input_tokens": 22, "output_tokens": 12},
                },
            )
        assert ":generateContent" in request.url.path
        assert request.headers["x-goog-api-key"] == "test-key"
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"title": "SDE"}'}]}}],
                "usageMetadata": {"promptTokenCount": 18, "candidatesTokenCount": 9},
            },
        )

    client = CloudClient(
        provider=provider,  # type: ignore[arg-type]
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    res = client.generate("Extract JD", system_prompt="Return JSON", json_mode=True)
    assert res.content == '{"title": "SDE"}'
    assert res.provider == f"cloud:{provider}"
    assert res.prompt_tokens > 0
    assert res.completion_tokens > 0


def test_anthropic_payload_omits_sampling_params_and_uses_current_model() -> None:
    """Current Claude models 400 on `temperature`; payload must omit it and keep headroom."""
    import json as _json

    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(_json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "{}"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    client = CloudClient(
        provider="anthropic",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    client.generate("hi", temperature=0.7, max_tokens=768)

    assert client.model == "claude-opus-5-5"
    assert "temperature" not in seen
    assert "top_p" not in seen
    assert seen["max_tokens"] == 16000
    assert seen["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_cloud_client_handles_invalid_json_http_errors_and_timeouts(provider: str) -> None:
    """CloudClient structured retry fails on invalid JSON and propagates HTTP/timeout errors."""

    def invalid_json_handler(request: httpx.Request) -> httpx.Response:
        if provider == "openai":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "not-json"}}]},
            )
        if provider == "anthropic":
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "not-json"}]},
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]},
        )

    bad_json_client = CloudClient(
        provider=provider,  # type: ignore[arg-type]
        api_key="test-key",
        transport=httpx.MockTransport(invalid_json_handler),
    )
    with pytest.raises(StructuredOutputError, match="after 2 attempts"):
        bad_json_client.generate_structured("Parse", ParsedJD)

    def error_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate_limited"})

    http_err_client = CloudClient(
        provider=provider,  # type: ignore[arg-type]
        api_key="test-key",
        transport=httpx.MockTransport(error_429),
    )
    with pytest.raises(httpx.HTTPStatusError):
        http_err_client.generate("Parse")

    def error_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    server_err_client = CloudClient(
        provider=provider,  # type: ignore[arg-type]
        api_key="test-key",
        transport=httpx.MockTransport(error_500),
    )
    with pytest.raises(httpx.HTTPStatusError):
        server_err_client.generate("Parse")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = CloudClient(
        provider=provider,  # type: ignore[arg-type]
        api_key="test-key",
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(httpx.TimeoutException):
        timeout_client.generate("Parse")
