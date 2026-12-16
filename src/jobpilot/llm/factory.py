"""Factory helpers for constructing configured LLMClient instances."""

from __future__ import annotations

import logging

from jobpilot.config import Settings
from jobpilot.llm.base import LLMClient
from jobpilot.llm.cloud import CloudClient, resolve_cloud_credentials
from jobpilot.llm.ollama import LocalOllamaClient
from jobpilot.llm.openjarvis_client import OpenJarvisClient
from jobpilot.llm.router import LLMRouter, RouterConfig

logger = logging.getLogger(__name__)


def create_optional_cloud_client(
    settings: Settings,
    *,
    model: str | None = None,
) -> CloudClient | None:
    """Create a ``CloudClient`` if cloud is enabled and an API key is configured.

    Returns ``None`` (with a logged warning) when no key is set so callers can
    skip cloud benchmarks or fall back to local inference gracefully.
    """
    if not settings.cloud_enabled:
        logger.debug("Cloud client not created because JOBPILOT_CLOUD_ENABLED is false.")
        return None
    resolved = resolve_cloud_credentials(settings)
    if resolved is None:
        logger.warning(
            "Cloud inference enabled (provider=%s), but no API key is configured "
            "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY). Skipping cloud.",
            settings.cloud_provider,
        )
        return None
    provider, default_model, api_key = resolved
    return CloudClient(model=model or default_model, provider=provider, api_key=api_key)


def create_llm_client(
    settings: Settings,
    *,
    backend: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """Instantiate an ``LLMClient`` from settings and optional CLI/API overrides."""
    selected = (backend or settings.llm_backend).lower()
    selected_model = model or settings.default_model

    if selected == "ollama":
        return LocalOllamaClient(
            model=selected_model,
            host=settings.ollama_host,
            timeout_sec=settings.llm_timeout_sec,
            num_ctx=settings.jarvis_num_ctx,
        )
    if selected == "openjarvis":
        return OpenJarvisClient(
            model=selected_model,
            engine_key="ollama",
            openjarvis_home=str(settings.openjarvis_home),
            num_ctx=settings.jarvis_num_ctx,
        )
    if selected == "cloud":
        if not settings.cloud_enabled:
            raise ValueError(
                "Cloud backend requested, but JOBPILOT_CLOUD_ENABLED is false. "
                "Enable JOBPILOT_CLOUD_ENABLED=true in .env to allow cloud API calls."
            )
        client = create_optional_cloud_client(settings, model=model)
        if client is None:
            raise ValueError(
                "Cloud backend requested, but no API key is configured "
                "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY)."
            )
        return client
    if selected == "router":
        local_client = create_llm_client(settings, backend="openjarvis", model=model)
        cloud_client = create_optional_cloud_client(settings)
        return LLMRouter(
            local_client=local_client,
            cloud_client=cloud_client,
            config=RouterConfig.from_settings(settings),
        )

    raise ValueError(
        f"Unsupported LLM backend '{selected}'. Choose openjarvis, ollama, cloud, or router."
    )
