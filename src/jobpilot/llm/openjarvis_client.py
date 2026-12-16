"""OpenJarvis SDK backend implementing LLMClient."""

from __future__ import annotations

import logging
import os
import time

from jobpilot.llm.base import LLMClient, LLMResponse

logger = logging.getLogger(__name__)


class OpenJarvisClient(LLMClient):
    """LLMClient backed by the OpenJarvis ``Jarvis`` Python SDK."""

    provider_name = "openjarvis"

    def __init__(
        self,
        model: str = "qwen3.5:4b",
        *,
        engine_key: str = "ollama",
        config_path: str | None = None,
        openjarvis_home: str | None = None,
        num_ctx: int | None = None,
    ) -> None:
        super().__init__(model=model)
        self.engine_key = engine_key
        self.config_path = config_path
        self.openjarvis_home = openjarvis_home
        self.num_ctx = num_ctx

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Run inference through ``openjarvis.Jarvis.ask_full``."""
        if self.openjarvis_home:
            os.environ.setdefault("OPENJARVIS_HOME", self.openjarvis_home)
        if self.num_ctx is not None:
            os.environ.setdefault("JARVIS_NUM_CTX", str(self.num_ctx))

        from openjarvis import Jarvis

        # OpenJarvis Jarvis.ask_full takes a single query string; prepend system instructions
        # and /no_think hint when json_mode is requested so Qwen3/3.5 outputs clean JSON.
        parts: list[str] = []
        if system_prompt:
            parts.append(system_prompt.strip())
        if json_mode:
            parts.append("/no_think")
        parts.append(prompt)
        combined_query = "\n\n".join(parts)

        logger.debug(
            "Calling OpenJarvis Jarvis.ask_full (engine=%s, model=%s)",
            self.engine_key,
            self.model,
        )

        start = time.perf_counter()
        with Jarvis(
            config_path=self.config_path,
            engine_key=self.engine_key,
            model=self.model,
        ) as jarvis:
            result = jarvis.ask_full(
                combined_query,
                context=False,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        content = str(result.get("content", "")).strip()
        usage = result.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        tps = (
            completion_tokens / (elapsed_ms / 1000.0)
            if completion_tokens > 0 and elapsed_ms > 0
            else 0.0
        )

        return LLMResponse(
            content=content,
            model=str(result.get("model", self.model)),
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
            tokens_per_sec=tps,
        )
