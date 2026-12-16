"""Optional cloud LLM backend supporting OpenAI, Anthropic, and Gemini."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

import httpx

from jobpilot.config import Settings
from jobpilot.llm.base import LLMClient, LLMResponse

logger = logging.getLogger(__name__)

CloudProvider = Literal["openai", "anthropic", "gemini"]

DEFAULT_CLOUD_MODELS: dict[CloudProvider, str] = {
    "openai": "gpt-4o-mini",
    # Override with JOBPILOT_CLOUD_MODEL (e.g. claude-haiku-5-5 for a cheaper tier).
    "anthropic": "claude-opus-5-5",
    "gemini": "gemini-2.5-flash",
}


def resolve_cloud_credentials(settings: Settings) -> tuple[CloudProvider, str, str] | None:
    """Resolve ``(provider, model, api_key)`` from Settings, or return None if unconfigured."""
    keys: dict[CloudProvider, str] = {}
    if settings.openai_api_key and settings.openai_api_key.get_secret_value().strip():
        keys["openai"] = settings.openai_api_key.get_secret_value().strip()
    if settings.anthropic_api_key and settings.anthropic_api_key.get_secret_value().strip():
        keys["anthropic"] = settings.anthropic_api_key.get_secret_value().strip()
    if settings.gemini_api_key and settings.gemini_api_key.get_secret_value().strip():
        keys["gemini"] = settings.gemini_api_key.get_secret_value().strip()

    chosen: CloudProvider | None = None
    if settings.cloud_provider == "auto":
        for candidate in ("openai", "anthropic", "gemini"):
            if candidate in keys:
                chosen = candidate
                break
    elif settings.cloud_provider in keys:
        chosen = settings.cloud_provider

    if chosen is None:
        return None

    model = settings.cloud_model.strip() or DEFAULT_CLOUD_MODELS[chosen]
    return chosen, model, keys[chosen]


class CloudClient(LLMClient):
    """Optional cloud API backend supporting OpenAI, Anthropic, and Gemini over HTTP."""

    provider_name = "cloud"

    def __init__(
        self,
        model: str | None = None,
        *,
        provider: CloudProvider = "openai",
        api_key: str | None = None,
        timeout_sec: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_model = model or DEFAULT_CLOUD_MODELS[provider]
        super().__init__(model=resolved_model)
        if not api_key or not api_key.strip():
            raise ValueError(
                f"API key is required for CloudClient (provider={provider}). "
                "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY in .env."
            )
        self.cloud_provider: CloudProvider = provider
        self.api_key = api_key.strip()
        self.timeout_sec = timeout_sec
        self._transport = transport

    def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], float]:
        """Execute a POST request and return parsed JSON + elapsed milliseconds."""
        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from {self.cloud_provider}, got {type(data)}")
        return data, elapsed_ms

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Invoke the configured cloud API and return normalized metrics."""
        if self.cloud_provider == "openai":
            return self._generate_openai(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        if self.cloud_provider == "anthropic":
            return self._generate_anthropic(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self._generate_gemini(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def _build_response(
        self,
        *,
        content: str,
        prompt_tokens: int,
        completion_tokens: int,
        elapsed_ms: float,
    ) -> LLMResponse:
        tps = (
            completion_tokens / (elapsed_ms / 1000.0)
            if completion_tokens > 0 and elapsed_ms > 0
            else 0.0
        )
        return LLMResponse(
            content=content.strip(),
            model=self.model,
            provider=f"cloud:{self.cloud_provider}",
            prompt_tokens=max(0, prompt_tokens),
            completion_tokens=max(0, completion_tokens),
            latency_ms=elapsed_ms,
            tokens_per_sec=tps,
        )

    def _generate_openai(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        data, elapsed_ms = self._post_json(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
        )
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content", ""))
        usage = data.get("usage") or {}
        return self._build_response(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            elapsed_ms=elapsed_ms,
        )

    def _generate_anthropic(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        # Current Claude models reject sampling params (temperature/top_p) with a 400,
        # so `temperature` is intentionally not sent. Thinking is always on for them and
        # its tokens count toward max_tokens, so keep a floor high enough that the JSON
        # answer is not truncated. Low effort suits these extraction/scoring calls.
        del temperature
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, 16000),
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        data, elapsed_ms = self._post_json(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            payload=payload,
        )
        blocks = data.get("content") or []
        text_parts = [str(b.get("text", "")) for b in blocks if b.get("type") == "text"]
        usage = data.get("usage") or {}
        return self._build_response(
            content="\n".join(text_parts),
            prompt_tokens=int(usage.get("input_tokens", 0) or 0),
            completion_tokens=int(usage.get("output_tokens", 0) or 0),
            elapsed_ms=elapsed_ms,
        )

    def _generate_gemini(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        data, elapsed_ms = self._post_json(
            url,
            headers={
                "x-goog-api-key": self.api_key,
                "content-type": "application/json",
            },
            payload=payload,
        )
        candidates = data.get("candidates") or []
        text_parts: list[str] = []
        if candidates:
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            text_parts = [str(p.get("text", "")) for p in parts if "text" in p]
        usage = data.get("usageMetadata") or {}
        return self._build_response(
            content="\n".join(text_parts),
            prompt_tokens=int(usage.get("promptTokenCount", 0) or 0),
            completion_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
            elapsed_ms=elapsed_ms,
        )
