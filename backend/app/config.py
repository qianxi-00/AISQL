"""Centralized configuration loaded from project root .env via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent

_PLACEHOLDER_VALUES = {
    "",
    "your-api-key-here",
    "your-db-password",
    "your_db_name",
    "readonly_user",
}


class Settings(BaseSettings):
    """Application settings. All runtime config comes through this class."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: str = Field(default="dev", alias="APP_ENV")
    debug_trace: bool = Field(default=True, alias="DEBUG_TRACE")
    mask_pii: bool = Field(default=False, alias="MASK_PII")
    backend_port: int = Field(default=8100, alias="BACKEND_PORT")

    # Target Business Database
    db_dialect: Literal["mysql", "dm", "kingbase", "postgresql"] = Field(
        default="mysql", alias="DB_DIALECT"
    )
    db_host: str = Field(default="", alias="DB_HOST")
    db_port: int = Field(default=3306, alias="DB_PORT")
    db_user: str = Field(default="", alias="DB_USER")
    db_password: str = Field(default="", alias="DB_PASSWORD")
    db_name: str = Field(default="", alias="DB_NAME")
    db_query_timeout_sec: int = Field(default=15, ge=1, le=120, alias="DB_QUERY_TIMEOUT_SEC")
    sql_max_limit: int = Field(default=1000, ge=1, le=10000, alias="SQL_MAX_LIMIT")

    # OpenAI-compatible LLM (dual-tier: fast non-thinking vs deep reasoning)
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")
    llm_fast_model: str = Field(default="", alias="LLM_FAST_MODEL")
    llm_reasoning_model: str = Field(default="", alias="LLM_REASONING_MODEL")
    llm_reasoning_effort: Literal["low", "medium", "high", "max"] = Field(
        default="high", alias="LLM_REASONING_EFFORT"
    )
    llm_timeout_sec: float = Field(default=45.0, ge=5.0, le=180.0, alias="LLM_TIMEOUT_SEC")
    llm_fast_timeout_sec: float = Field(default=30.0, ge=5.0, le=180.0, alias="LLM_FAST_TIMEOUT_SEC")
    llm_reasoning_timeout_sec: float = Field(
        default=90.0, ge=10.0, le=300.0, alias="LLM_REASONING_TIMEOUT_SEC"
    )
    enable_dual_candidate_sql: bool = Field(default=True, alias="ENABLE_DUAL_CANDIDATE_SQL")

    # Optional Embedding Service
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    embedding_model: str = Field(default="", alias="EMBEDDING_MODEL")

    # Local SQLite Session Storage & Semantic Directory
    session_db_path: str = Field(
        default=str(BACKEND_ROOT / "data" / "sessions.db"),
        alias="SESSION_DB_PATH",
    )
    semantic_dir: str = Field(
        default=str(PROJECT_ROOT / "semantic"),
        alias="SEMANTIC_DIR",
    )
    datasource_name: str = Field(default="gz_correction", alias="DATASOURCE_NAME")

    @property
    def llm_configured(self) -> bool:
        key = self.llm_api_key.strip()
        return bool(key) and key.lower() not in _PLACEHOLDER_VALUES and bool(self.llm_base_url.strip())

    @property
    def resolved_fast_model(self) -> str:
        return self.llm_fast_model.strip() or self.llm_model.strip() or "deepseek-chat"

    @property
    def resolved_reasoning_model(self) -> str:
        return self.llm_reasoning_model.strip() or self.llm_model.strip() or "deepseek-chat"

    @property
    def embedding_configured(self) -> bool:
        key = self.embedding_api_key.strip()
        return (
            bool(self.embedding_base_url.strip())
            and bool(key)
            and key.lower() not in _PLACEHOLDER_VALUES
            and bool(self.embedding_model.strip())
        )

    @property
    def db_configured(self) -> bool:
        return (
            bool(self.db_host.strip())
            and bool(self.db_user.strip())
            and bool(self.db_name.strip())
            and self.db_name.strip().lower() not in _PLACEHOLDER_VALUES
            and self.db_password.strip().lower() != "your-db-password"
        )

    @property
    def resolved_session_db_path(self) -> Path:
        raw = self.session_db_path.strip()
        if not raw:
            return BACKEND_ROOT / "data" / "sessions.db"
        p = Path(raw)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    @property
    def resolved_semantic_dir(self) -> Path:
        raw = self.semantic_dir.strip()
        if not raw:
            p = PROJECT_ROOT / "semantic"
        else:
            p = Path(raw)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
        if p.exists():
            return p
        # Container fallback when app is mounted/copied at /app/semantic
        alt = BACKEND_ROOT / "semantic"
        if alt.exists():
            return alt
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
