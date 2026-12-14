"""Application settings loaded from environment variables."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the FAX backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FAX Backend"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    cors_origins: list[str] = ["*"]

    database_url: str = "postgresql+asyncpg://fax:fax_dev_password@localhost:5432/fax"

    # Collector configuration
    sources_file: str = "sources.yaml"
    collect_interval_minutes: int = Field(default=30, ge=1)
    collect_timeout_seconds: float = Field(default=15.0, ge=1.0)

    # Understanding layer (embeddings, clustering, watchlist, candidate funnel)
    watchlist_file: str = "watchlist.yaml"
    cluster_similarity_threshold: float = Field(default=0.82, ge=0.0, le=1.0)
    cluster_time_window_hours: int = Field(default=48, ge=1)
    candidate_funnel_limit: int = Field(default=60, ge=1)
    candidate_window_hours: int = Field(default=36, ge=1)

    # Judgment layer (ranking, anomaly detection, batch sizes)
    ranking_file: str = "ranking.yaml"
    finnhub_anomaly_pct: float = Field(default=3.0, ge=0.1)
    finnhub_rate_limit_rpm: int = Field(default=30, ge=1)

    # LLM routing & models (all model IDs must be configured via env, never hardcoded)
    llm_provider: str = "gemini"
    llm_fallback_provider: str = ""
    llm_cheap_model: str = "gemini-3.5-flash-lite"
    llm_mid_model: str = "gemini-3.5-flash-lite"
    llm_strong_model: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = Field(default=1536, ge=1)

    llm_fallback_cheap_model: str = ""
    llm_fallback_mid_model: str = ""
    llm_fallback_strong_model: str = ""
    llm_fallback_embedding_model: str = ""

    # Pricing, budgets & throttling
    llm_pricing_file: str = "llm_pricing.yaml"
    daily_budget_usd: float = Field(default=0.50, ge=0.0)
    monthly_budget_usd: float = Field(default=5.00, ge=0.0)
    llm_rate_limit_rpm: int = Field(default=10, ge=1)
    llm_max_retries: int = Field(default=3, ge=0)

    # Backend-only third-party API keys (SecretStr prevents accidental logging)
    openai_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    finnhub_api_key: SecretStr = SecretStr("")
    news_api_key: SecretStr = SecretStr("")
    gnews_api_key: SecretStr = SecretStr("")
    alpha_vantage_api_key: SecretStr = SecretStr("")


settings = Settings()
