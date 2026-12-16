"""LLM client abstractions and local/cloud backends."""

from jobpilot.llm.base import LLMClient, LLMResponse, StructuredOutputError, extract_json_object
from jobpilot.llm.cloud import CloudClient, CloudProvider, resolve_cloud_credentials
from jobpilot.llm.factory import create_llm_client, create_optional_cloud_client
from jobpilot.llm.ollama import LocalOllamaClient
from jobpilot.llm.openjarvis_client import OpenJarvisClient
from jobpilot.llm.router import (
    MODEL_PRICING_PER_1M,
    LLMRouter,
    RouterConfig,
    RoutingContext,
    RoutingDecision,
    estimate_cost_usd,
)

__all__ = [
    "CloudClient",
    "CloudProvider",
    "LLMClient",
    "LLMResponse",
    "LLMRouter",
    "LocalOllamaClient",
    "MODEL_PRICING_PER_1M",
    "OpenJarvisClient",
    "RouterConfig",
    "RoutingContext",
    "RoutingDecision",
    "StructuredOutputError",
    "create_llm_client",
    "create_optional_cloud_client",
    "estimate_cost_usd",
    "extract_json_object",
    "resolve_cloud_credentials",
]
