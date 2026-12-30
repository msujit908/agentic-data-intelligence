"""Application configuration management using Pydantic Settings and YAML defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml_defaults(config_path: Path = Path("configs/default.yaml")) -> dict[str, Any]:
    """Load default non-secret configuration values from YAML if present."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Agentic Data Intelligence")
    app_version: str = Field(default="0.1.0")
    app_env: Literal["development", "staging", "production"] = Field(default="development")
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)

    # Database
    db_type: Literal["sqlite", "duckdb", "postgresql"] = Field(default="sqlite")
    db_path: str = Field(default="datasets/sample_sales.db")
    db_host: str | None = Field(default=None)
    db_port: int | None = Field(default=None)
    db_name: str | None = Field(default=None)
    db_user: str | None = Field(default=None)
    db_password: str | None = Field(default=None, repr=False)

    # Safety & Execution Limits
    max_query_rows: int = Field(default=500, ge=1, le=10000)
    query_timeout_seconds: int = Field(default=15, ge=1, le=300)
    max_sql_retries: int = Field(default=3, ge=0, le=10)

    # LLM
    llm_provider: Literal["mock", "huggingface", "openai", "anthropic", "ollama"] = Field(
        default="mock"
    )
    llm_model_name: str = Field(default="Qwen/Qwen2.5-3B-Instruct")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_device: str = Field(default="auto")
    llm_api_key: str | None = Field(default=None, repr=False)

    # RAG
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    vector_store_type: Literal["faiss", "qdrant"] = Field(default="faiss")
    top_k_retrieval: int = Field(default=8, ge=1, le=50)
    rerank_top_k: int = Field(default=4, ge=1, le=20)

    # Tracking
    mlflow_tracking_uri: str = Field(default="mlruns")

    def get_database_url(self) -> str:
        """Build a SQLAlchemy-compatible database URL without exposing credentials in logs."""
        if self.db_type == "sqlite":
            return f"sqlite:///{Path(self.db_path).as_posix()}"
        if self.db_type == "duckdb":
            return f"duckdb:///{Path(self.db_path).as_posix()}"
        host = self.db_host or "localhost"
        port = self.db_port or 5432
        name = self.db_name or "analytics"
        user = self.db_user or "readonly_user"
        password = self.db_password or ""
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    yaml_cfg = _load_yaml_defaults()
    app_cfg = yaml_cfg.get("app", {})
    db_cfg = yaml_cfg.get("database", {})
    llm_cfg = yaml_cfg.get("llm", {})
    rag_cfg = yaml_cfg.get("rag", {})
    agents_cfg = yaml_cfg.get("agents", {})

    defaults: dict[str, Any] = {}
    if "name" in app_cfg:
        defaults["app_name"] = app_cfg["name"]
    if "version" in app_cfg:
        defaults["app_version"] = app_cfg["version"]
    if "environment" in app_cfg:
        defaults["app_env"] = app_cfg["environment"]
    if "log_level" in app_cfg:
        defaults["log_level"] = app_cfg["log_level"]
    if "type" in db_cfg:
        defaults["db_type"] = db_cfg["type"]
    if "path" in db_cfg:
        defaults["db_path"] = db_cfg["path"]
    if "max_query_rows" in db_cfg:
        defaults["max_query_rows"] = db_cfg["max_query_rows"]
    if "query_timeout_seconds" in db_cfg:
        defaults["query_timeout_seconds"] = db_cfg["query_timeout_seconds"]
    if "max_sql_retries" in agents_cfg:
        defaults["max_sql_retries"] = agents_cfg["max_sql_retries"]
    if "provider" in llm_cfg:
        defaults["llm_provider"] = llm_cfg["provider"]
    if "model_name" in llm_cfg:
        defaults["llm_model_name"] = llm_cfg["model_name"]
    if "temperature" in llm_cfg:
        defaults["llm_temperature"] = llm_cfg["temperature"]
    if "max_tokens" in llm_cfg:
        defaults["llm_max_tokens"] = llm_cfg["max_tokens"]
    if "device" in llm_cfg:
        defaults["llm_device"] = llm_cfg["device"]
    if "embedding_model" in rag_cfg:
        defaults["embedding_model"] = rag_cfg["embedding_model"]
    if "vector_store" in rag_cfg:
        defaults["vector_store_type"] = rag_cfg["vector_store"]
    if "top_k_retrieval" in rag_cfg:
        defaults["top_k_retrieval"] = rag_cfg["top_k_retrieval"]
    if "rerank_top_k" in rag_cfg:
        defaults["rerank_top_k"] = rag_cfg["rerank_top_k"]

    return Settings(**defaults)
