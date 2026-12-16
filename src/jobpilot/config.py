"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed JobPilot runtime settings sourced from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage paths
    ollama_models: Path = Field(default=Path(r"E:\ollama\models"), alias="OLLAMA_MODELS")
    openjarvis_home: Path = Field(default=Path(r"E:\openjarvis"), alias="OPENJARVIS_HOME")
    data_dir: Path = Field(default=Path(r"E:\jobpilot_data"), alias="JOBPILOT_DATA_DIR")
    profile_dir: Path = Field(default=Path("data/profile"), alias="JOBPILOT_PROFILE_DIR")
    vectorstore_dir: Path = Field(
        default=Path("data/vectorstore"),
        alias="JOBPILOT_VECTORSTORE_DIR",
    )
    top_k: int = Field(default=7, ge=1, le=20, alias="JOBPILOT_TOP_K")

    # Local inference
    ollama_host: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_HOST")
    llm_backend: Literal["openjarvis", "ollama", "cloud", "router"] = Field(
        default="openjarvis",
        alias="JOBPILOT_LLM_BACKEND",
    )
    default_model: str = Field(default="qwen3.5:4b", alias="JOBPILOT_DEFAULT_MODEL")
    comparison_model: str = Field(default="qwen3:8b", alias="JOBPILOT_COMPARISON_MODEL")
    embed_model: str = Field(default="nomic-embed-text", alias="JOBPILOT_EMBED_MODEL")
    llm_timeout_sec: float = Field(default=180.0, gt=0.0, alias="JOBPILOT_LLM_TIMEOUT_SEC")
    jarvis_num_ctx: int = Field(default=4096, ge=512, alias="JARVIS_NUM_CTX")

    # HTTP ingestion
    ingest_timeout_sec: float = Field(default=15.0, gt=0.0, alias="JOBPILOT_INGEST_TIMEOUT_SEC")

    # Database & API
    database_url: str | None = Field(default=None, alias="JOBPILOT_DATABASE_URL")
    api_url: str = Field(default="http://127.0.0.1:8000", alias="JOBPILOT_API_URL")

    # Optional cloud routing
    cloud_enabled: bool = Field(default=False, alias="JOBPILOT_CLOUD_ENABLED")
    cloud_provider: Literal["auto", "openai", "anthropic", "gemini"] = Field(
        default="auto",
        alias="JOBPILOT_CLOUD_PROVIDER",
    )
    cloud_model: str = Field(default="", alias="JOBPILOT_CLOUD_MODEL")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )

    # Rule-based local/cloud router thresholds
    router_max_local_chars: int = Field(
        default=6000,
        ge=500,
        alias="JOBPILOT_ROUTER_MAX_LOCAL_CHARS",
    )
    router_max_local_skills: int = Field(
        default=12,
        ge=1,
        alias="JOBPILOT_ROUTER_MAX_LOCAL_SKILLS",
    )
    router_ambiguous_fit_low: float = Field(
        default=45.0,
        ge=0.0,
        le=100.0,
        alias="JOBPILOT_ROUTER_AMBIGUOUS_FIT_LOW",
    )
    router_ambiguous_fit_high: float = Field(
        default=65.0,
        ge=0.0,
        le=100.0,
        alias="JOBPILOT_ROUTER_AMBIGUOUS_FIT_HIGH",
    )
    router_escalate_on_guard_failure: bool = Field(
        default=True,
        alias="JOBPILOT_ROUTER_ESCALATE_ON_GUARD_FAILURE",
    )

    @property
    def resolved_database_url(self) -> str:
        """Return explicit database URL or default to ``$JOBPILOT_DATA_DIR/jobpilot.db``."""
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        return f"sqlite:///{(self.data_dir / 'jobpilot.db').as_posix()}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance loaded from .env and environment."""
    return Settings()
