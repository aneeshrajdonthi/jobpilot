"""Rule-based local/cloud LLM router with decision logging and escalation."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import BaseModel

from jobpilot.config import Settings
from jobpilot.llm.base import LLMClient, LLMResponse, StructuredOutputError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for cost estimation in eval reports.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate API dollar cost for a call; local inference returns 0.0."""
    if not provider.startswith("cloud"):
        return 0.0
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Configurable rule thresholds for ``LLMRouter``."""

    max_local_chars: int = 6000
    max_local_skills: int = 12
    ambiguous_fit_low: float = 45.0
    ambiguous_fit_high: float = 65.0
    escalate_on_guard_failure: bool = True

    @classmethod
    def from_settings(cls, settings: Settings) -> RouterConfig:
        """Build ``RouterConfig`` from ``Settings``."""
        return cls(
            max_local_chars=settings.router_max_local_chars,
            max_local_skills=settings.router_max_local_skills,
            ambiguous_fit_low=settings.router_ambiguous_fit_low,
            ambiguous_fit_high=settings.router_ambiguous_fit_high,
            escalate_on_guard_failure=settings.router_escalate_on_guard_failure,
        )


@dataclass(frozen=True, slots=True)
class RoutingContext:
    """Optional metadata supplied by callers to inform routing rules."""

    stage: str = "general"
    input_chars: int | None = None
    skill_count: int | None = None
    deterministic_score: float | None = None


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Audit record of a single routing choice and its outcome metrics."""

    stage: str
    target: Literal["local", "cloud"]
    reason: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class LLMRouter(LLMClient):
    """Rule-based router dispatching between local and optional cloud ``LLMClient``."""

    provider_name = "router"

    def __init__(
        self,
        local_client: LLMClient,
        cloud_client: LLMClient | None = None,
        *,
        config: RouterConfig | None = None,
    ) -> None:
        super().__init__(model=local_client.model)
        self.local_client = local_client
        self.cloud_client = cloud_client
        self.config = config or RouterConfig()
        self.decisions: list[RoutingDecision] = []
        self.structured_calls = 0
        self.structured_failures = 0
        self._context = RoutingContext()

    @property
    def can_escalate_guard_failure(self) -> bool:
        """Return True when cloud escalation on hallucination-guard failure is possible."""
        return self.config.escalate_on_guard_failure and self.cloud_client is not None

    @property
    def total_calls(self) -> int:
        return len(self.decisions)

    @property
    def cloud_calls(self) -> int:
        return sum(1 for d in self.decisions if d.target == "cloud")

    @property
    def local_calls(self) -> int:
        return sum(1 for d in self.decisions if d.target == "local")

    @property
    def cloud_share(self) -> float:
        """Fraction of routed LLM calls executed on cloud (0.0 to 1.0)."""
        return (self.cloud_calls / self.total_calls) if self.total_calls else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(d.cost_usd for d in self.decisions)

    def reset_metrics(self) -> None:
        """Clear accumulated routing decision history."""
        self.decisions.clear()
        self.structured_calls = 0
        self.structured_failures = 0

    @contextmanager
    def context(
        self,
        *,
        stage: str,
        input_chars: int | None = None,
        skill_count: int | None = None,
        deterministic_score: float | None = None,
    ) -> Iterator[None]:
        """Temporarily set routing metadata for calls inside a pipeline stage."""
        prev = self._context
        self._context = RoutingContext(
            stage=stage,
            input_chars=input_chars,
            skill_count=skill_count,
            deterministic_score=deterministic_score,
        )
        try:
            yield
        finally:
            self._context = prev

    def decide_target(self, prompt: str) -> tuple[Literal["local", "cloud"], str]:
        """Evaluate routing rules and return ``(target, reason)``."""
        ctx = self._context
        # The length rule is about the *job description*, not the assembled prompt.
        # Score/tailor prompts embed top-k profile chunks (~4-6k chars), so measuring
        # len(prompt) there would escalate nearly every call. Only fall back to the
        # raw prompt length for un-staged ("general") calls.
        effective_chars: int | None
        if ctx.input_chars is not None:
            effective_chars = ctx.input_chars
        elif ctx.stage == "general":
            effective_chars = len(prompt)
        else:
            effective_chars = None

        escalation_reason: str | None = None
        if effective_chars is not None and effective_chars > self.config.max_local_chars:
            escalation_reason = (
                f"input_chars({effective_chars})>{self.config.max_local_chars}"
            )
        elif ctx.skill_count is not None and ctx.skill_count > self.config.max_local_skills:
            escalation_reason = (
                f"skill_count({ctx.skill_count})>{self.config.max_local_skills}"
            )
        elif (
            ctx.deterministic_score is not None
            and self.config.ambiguous_fit_low
            <= ctx.deterministic_score
            <= self.config.ambiguous_fit_high
        ):
            escalation_reason = (
                f"ambiguous_fit({ctx.deterministic_score:.1f} in "
                f"[{self.config.ambiguous_fit_low:.0f},{self.config.ambiguous_fit_high:.0f}])"
            )

        if escalation_reason is None:
            return "local", "default_local"

        if self.cloud_client is not None:
            return "cloud", escalation_reason

        return "local", f"{escalation_reason}_cloud_unavailable"

    def _record_decision(
        self,
        *,
        stage: str,
        target: Literal["local", "cloud"],
        reason: str,
        response: LLMResponse,
    ) -> None:
        cost = estimate_cost_usd(
            response.provider,
            response.model,
            response.prompt_tokens,
            response.completion_tokens,
        )
        decision = RoutingDecision(
            stage=stage,
            target=target,
            reason=reason,
            model=response.model,
            provider=response.provider,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms,
            cost_usd=cost,
        )
        self.decisions.append(decision)
        logger.info(
            "Router decision | stage=%s target=%s reason=%s provider=%s model=%s latency=%.0fms",
            stage,
            target,
            reason,
            response.provider,
            response.model,
            response.latency_ms,
        )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Route a plain text generation call to local or cloud."""
        target, reason = self.decide_target(prompt)
        client = (
            self.cloud_client
            if (target == "cloud" and self.cloud_client is not None)
            else self.local_client
        )
        resp = client.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        self._record_decision(
            stage=self._context.stage,
            target=target,
            reason=reason,
            response=resp,
        )
        return resp

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[T, LLMResponse]:
        """Route a structured JSON call, escalating to cloud on local JSON failure."""
        target, reason = self.decide_target(prompt)
        stage = self._context.stage
        self.structured_calls += 1

        if target == "cloud" and self.cloud_client is not None:
            try:
                parsed, resp = self.cloud_client.generate_structured(
                    prompt,
                    response_model,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except StructuredOutputError:
                self.structured_failures += 1
                raise
            self._record_decision(stage=stage, target="cloud", reason=reason, response=resp)
            return parsed, resp

        try:
            parsed, resp = self.local_client.generate_structured(
                prompt,
                response_model,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_decision(stage=stage, target="local", reason=reason, response=resp)
            return parsed, resp
        except StructuredOutputError as exc:
            # Count the local JSON failure even if cloud rescues it: the eval's
            # invalid-JSON rate measures how often the local model breaks.
            self.structured_failures += 1
            if self.cloud_client is None:
                logger.warning(
                    "Router local structured output failed (stage=%s) and cloud is unavailable.",
                    stage,
                )
                raise
            logger.warning(
                "Router escalating stage=%s to cloud after local StructuredOutputError: %s",
                stage,
                exc,
            )
            parsed, resp = self.cloud_client.generate_structured(
                prompt,
                response_model,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_decision(
                stage=stage,
                target="cloud",
                reason="local_structured_output_failure",
                response=resp,
            )
            return parsed, resp

    def generate_structured_cloud_escalation(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        reason: str = "hallucination_guard_failure",
    ) -> tuple[T, LLMResponse]:
        """Force a cloud escalation call (e.g., after local hallucination-guard failure)."""
        if self.cloud_client is None:
            raise RuntimeError("Cloud escalation requested, but cloud_client is not configured.")
        parsed, resp = self.cloud_client.generate_structured(
            prompt,
            response_model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._record_decision(
            stage=self._context.stage,
            target="cloud",
            reason=reason,
            response=resp,
        )
        return parsed, resp
