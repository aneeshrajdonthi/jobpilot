"""Abstract LLM interface, response schema, and structured-output retry logic."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


class StructuredOutputError(RuntimeError):
    """Raised when an LLM fails to produce valid structured JSON after retry."""


class LLMResponse(BaseModel):
    """Normalized response returned by every LLMClient backend."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)


def extract_json_object(raw_text: str) -> Any:
    """Extract and decode a JSON object or array from raw LLM text.

    Handles optional ``<think>...</think>`` tags and markdown code fences.
    Raises ``json.JSONDecodeError`` if no valid JSON payload can be decoded.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(cleaned):
            if ch in "{[":
                try:
                    parsed, end_idx = decoder.raw_decode(cleaned, idx)
                    trailing = cleaned[end_idx:].strip()
                    if not trailing or not trailing.startswith((",", "}")):
                        return parsed
                except json.JSONDecodeError:
                    continue
        raise


class LLMClient(ABC):
    """Unified interface for local (Ollama, OpenJarvis) and cloud LLM backends."""

    provider_name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a text completion for the given prompt."""

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[T, LLMResponse]:
        """Request JSON matching ``response_model``, retrying once on invalid output.

        Returns both the validated Pydantic model instance and the ``LLMResponse``
        from the successful call. Raises ``StructuredOutputError`` if both attempts fail.
        """
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        structured_system = (
            f"{system_prompt.strip()}\n\n" if system_prompt else ""
        ) + (
            "Respond ONLY with valid JSON conforming to this JSON Schema. "
            "Do not include prose or markdown fences.\n"
            f"JSON Schema:\n{schema_json}"
        )

        last_error: Exception | None = None
        current_prompt = prompt

        for attempt in range(2):
            response = self.generate(
                current_prompt,
                system_prompt=structured_system,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            try:
                payload = extract_json_object(response.content)
                validated = response_model.model_validate(payload)
                return validated, response
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "Structured output validation failed (attempt %d/2, %s/%s): %s",
                    attempt + 1,
                    self.provider_name,
                    self.model,
                    exc,
                )
                if attempt == 0:
                    current_prompt = (
                        f"{prompt}\n\n"
                        "Your previous response was not valid JSON matching the schema.\n"
                        f"Error: {exc}\n"
                        f"Previous output:\n{response.content}\n\n"
                        "Return ONLY corrected, valid JSON matching the schema."
                    )

        raise StructuredOutputError(
            f"Failed to parse {response_model.__name__} JSON from {self.provider_name}/"
            f"{self.model} after 2 attempts: {last_error}"
        )
