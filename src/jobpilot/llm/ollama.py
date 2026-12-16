"""Direct Ollama HTTP backend implementing LLMClient."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from jobpilot.llm.base import LLMClient, LLMResponse

logger = logging.getLogger(__name__)


class LocalOllamaClient(LLMClient):
    """LLMClient calling Ollama's native ``/api/chat`` endpoint over HTTP."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str = "qwen3.5:4b",
        *,
        host: str = "http://127.0.0.1:11434",
        timeout_sec: float = 180.0,
        num_ctx: int = 4096,
        think: bool = False,
    ) -> None:
        super().__init__(model=model)
        self.host = host.rstrip("/")
        self.timeout_sec = timeout_sec
        self.num_ctx = num_ctx
        self.think = think

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request to Ollama and return normalized metrics."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"

        url = f"{self.host}/api/chat"
        logger.debug("Calling Ollama /api/chat (model=%s, json_mode=%s)", self.model, json_mode)

        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        content = str((data.get("message") or {}).get("content", "")).strip()
        prompt_tokens = int(data.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(data.get("eval_count", 0) or 0)
        eval_duration_ns = int(data.get("eval_duration", 0) or 0)

        if completion_tokens > 0 and eval_duration_ns > 0:
            tps = completion_tokens / (eval_duration_ns / 1_000_000_000)
        elif completion_tokens > 0 and elapsed_ms > 0:
            tps = completion_tokens / (elapsed_ms / 1000.0)
        else:
            tps = 0.0

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
            tokens_per_sec=tps,
        )
