"""Centralized configuration for RouteWise AI loaded from environment variables.

Design notes:
- Defaults are intentionally 100% local, zero-cost, and zero-credential so anyone
  can clone the repository and run the application immediately.
- Docker services (PostgreSQL, Redis Stack, Weaviate, optional LiteLLM) and
  local LLMs (Ollama) can be toggled via `.env` without changing application code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Logging
    # By default (`log_to_file=None`), rotating file logging to `logs/routewise.log` is
    # enabled automatically in local runs (`app_env == "local"`) and disabled in hosted
    # container deployments (`app_env != "local"`), while stdout logging stays on everywhere.
    app_env: str = "local"
    log_level: str = "INFO"
    log_to_file: bool | None = None
    log_file_path: str = "logs/routewise.log"
    log_file_max_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    log_file_backup_count: int = Field(default=3, ge=1, le=20)
    # Selected operational/audit event logging to PostgreSQL/SQLite (`application_logs` table)
    db_event_logging_enabled: bool = True
    db_event_log_retention_days: int = Field(default=30, ge=1, le=3650)
    db_event_log_connect_timeout_seconds: int = Field(default=2, ge=1, le=10)
    db_event_log_queue_maxsize: int = Field(default=500, ge=10, le=10000)
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    cors_allow_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    cors_allow_origin_regex: str = r"^https://.*\.streamlit\.app$"

    # Storage: sqlite (zero-Docker quickstart) or postgresql (Neon / Docker Compose)
    storage_backend: Literal["sqlite", "postgresql"] = "sqlite"
    sqlite_db_path: str = ".routewise_local/routewise.db"
    database_url: str = (
        "postgresql://routewise_app:change_me_local_app_pw@localhost:5432/routewise"
    )
    shipment_readonly_database_url: str = (
        "postgresql://routewise_readonly:change_me_local_ro_pw@localhost:5432/routewise"
    )
    # SQLAlchemy connection pooling (used when STORAGE_BACKEND=postgresql)
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=5, ge=0, le=50)
    db_pool_timeout_seconds: int = Field(default=15, ge=1, le=60)
    db_pool_recycle_seconds: int = Field(default=300, ge=30, le=3600)

    # Vector store & RAG ("database" uses PostgreSQL pgvector + tsvector / SQLite; "local" uses JSON)
    vector_store_backend: Literal["database", "postgresql", "local"] = "database"
    local_vector_index_path: str = ".routewise_local/vector_index.json"

    embedding_provider: Literal["hashing", "sentence_transformers", "ollama"] = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_hybrid_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_min_relevance_score: float = Field(default=0.34, ge=0.0, le=1.0)
    rag_enable_cross_encoder_rerank: bool = False
    rag_cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Optional OCR / VLM extensions (clearly disabled by default)
    enable_paddle_ocr: bool = False
    enable_vlm_extraction: bool = False

    # PDF-based Question Answering & Report Generation
    pdf_upload_max_files: int = Field(default=5, ge=1, le=20)
    pdf_upload_max_mb: int = Field(default=20, ge=1, le=100)
    pdf_upload_max_total_mb: int = Field(default=100, ge=1, le=500)
    pdf_upload_max_pages: int = Field(default=100, ge=1, le=500)
    pdf_qa_max_questions: int = Field(default=100, ge=1, le=200)
    pdf_qa_max_concurrency: int = Field(default=3, ge=1, le=10)
    pdf_qa_enable_ocr_fallback: bool = True

    # Semantic Cache (default: persistent database table with source-aware tiered TTLs)
    # - Compliance-SOP-only answers: 90 days (invalidated on PDF SHA-256 change)
    # - Shipment-status answers: 15 minutes (also invalidated immediately by DB trigger)
    # - Weather answers: 10 minutes
    # - Web-search answers: 0 (bypass caching by default for volatile breaking advisories)
    cache_backend: Literal["database", "postgresql", "memory", "redis"] = "database"
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = Field(default=0.90, ge=0.5, le=0.999)
    semantic_cache_ttl_seconds: int = Field(default=90 * 86400, ge=1)
    semantic_cache_shipment_ttl_seconds: int = Field(default=900, ge=0)
    semantic_cache_weather_ttl_seconds: int = Field(default=600, ge=0)
    semantic_cache_web_search_ttl_seconds: int = Field(default=0, ge=0)
    semantic_cache_cleanup_interval_seconds: int = Field(default=300, ge=1)

    # LLM Gateway (demo = offline mock default; groq = optional free-tier hosted LLM)
    llm_provider: Literal["demo", "groq", "ollama", "litellm", "openai_compatible"] = "demo"
    llm_model: str = "llama3.2:3b"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "not-needed-for-local-ollama"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=700, ge=64, le=4096)
    llm_timeout_seconds: float = Field(default=30.0, ge=1.0)

    # Optional Groq free-tier hosted LLM (OpenAI-compatible endpoint, no local model download)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_enable_native_tool_calling: bool = True
    # Optional LLM fallback models (comma-separated, tried in order on provider errors)
    llm_fallback_models: str = ""
    # Provider-aware sliding-window request and token throttling (0 = disabled)
    llm_rate_limit_rpm: int = Field(default=30, ge=0, le=10000)
    llm_rate_limit_tpm: int = Field(default=20000, ge=0, le=10_000_000)

    # Orchestrator execution budget, retries, circuit breaker, and durable checkpoints
    max_agent_steps: int = Field(default=5, ge=1, le=12)
    max_tool_calls: int = Field(default=5, ge=1, le=15)
    max_tool_retries: int = Field(default=2, ge=0, le=5)
    retry_base_delay_seconds: float = Field(default=0.2, ge=0.01, le=5.0)
    retry_max_delay_seconds: float = Field(default=2.0, ge=0.05, le=15.0)
    tool_timeout_seconds: float = Field(default=8.0, ge=0.5, le=60.0)
    max_request_time_seconds: float = Field(default=45.0, ge=2.0, le=300.0)
    max_request_tokens: int = Field(default=4000, ge=256, le=64000)
    max_request_cost_usd: float = Field(default=0.05, ge=0.001, le=10.0)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    circuit_breaker_cooldown_seconds: float = Field(default=30.0, ge=0.5, le=600.0)
    durable_checkpoints_enabled: bool = True

    # Traffic management: concurrency control, bounded queue, backpressure, load shedding
    traffic_control_enabled: bool = True
    traffic_max_concurrent_requests: int = Field(default=16, ge=1, le=500)
    traffic_max_queue_size: int = Field(default=32, ge=0, le=1000)
    traffic_max_queue_wait_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    traffic_distributed_pg_locks_enabled: bool = False
    traffic_distributed_max_slots: int = Field(default=32, ge=1, le=500)
    semantic_cache_singleflight_timeout_seconds: float = Field(default=10.0, ge=0.5, le=60.0)

    # External tools (mock by default)
    weather_provider: Literal["mock", "mcp", "open_meteo", "openweathermap"] = "mock"
    openweather_api_key: str = ""
    web_search_provider: Literal["mock", "tavily"] = "mock"
    tavily_api_key: str = ""

    # Optional LangSmith tracing (Developer free plan: 5,000 base traces/month)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "routewise-ai-local"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_scrub_pii: bool = True
    langsmith_hide_inputs: bool = False
    langsmith_hide_outputs: bool = False

    # Prometheus metrics & optional Grafana Cloud Free HTTPS push
    metrics_enabled: bool = True
    metrics_bearer_token: str = ""
    grafana_cloud_push_url: str = ""
    grafana_cloud_instance_id: str = ""
    grafana_cloud_api_token: str = ""
    grafana_push_interval_seconds: int = Field(default=30, ge=5, le=300)

    # Human-in-the-loop thresholds & reviewer email notification
    hitl_high_value_usd: float = 250000.0
    hitl_min_rag_confidence: float = 0.30
    reviewer_email: str = ""
    # simulated = local outbox file; smtp = Gmail App Password (works locally, but
    # Render FREE web services block outbound SMTP ports 25/465/587);
    # resend = HTTPS email API on port 443 (works on Render free tier).
    email_provider: Literal["simulated", "smtp", "resend"] = "simulated"
    resend_api_key: str = ""
    resend_from_email: str = "RouteWise AI <onboarding@resend.dev>"
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_use_tls: bool = True
    frontend_base_url: str = "http://127.0.0.1:8501"
    simulated_email_log_path: str = ".routewise_local/simulated_emails.jsonl"

    # JWT Authentication & Demo Users (local + hosted demo; NOT enterprise SSO)
    local_auth_required: bool = True
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=120, ge=1, le=10080)
    local_session_ttl_hours: int = Field(default=12, ge=1, le=168)
    # Optional JSON map {"admin": "...", "user1": "...", "user2": "...", "user3": "...", "user4": "..."}
    # set via hosting platform secrets for online deployments (never committed to Git).
    demo_user_passwords_json: str = ""
    # Optional JSON map {"reviewer2": "strong-password", ...} to authorize additional
    # trusted human reviewers (role="reviewer") without sharing the administrator password.
    extra_reviewers_json: str = ""
    local_creds_json_path: str = ".routewise_local/local_dev_credentials.json"
    local_creds_txt_path: str = ".routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt"
    local_jwt_secret_path: str = ".routewise_local/jwt_dev_secret.key"

    def resolved_local_jwt_secret_path(self) -> Path:
        p = Path(self.local_jwt_secret_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def effective_log_to_file(self) -> bool:
        if self.log_to_file is not None:
            return bool(self.log_to_file)
        return self.app_env.strip().lower() == "local"

    def resolved_log_file_path(self) -> Path:
        p = Path(self.log_file_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def parsed_cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    def resolved_local_creds_json_path(self) -> Path:
        p = Path(self.local_creds_json_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolved_local_creds_txt_path(self) -> Path:
        p = Path(self.local_creds_txt_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolved_simulated_email_path(self) -> Path:
        p = Path(self.simulated_email_log_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolved_sqlite_path(self) -> Path:
        p = Path(self.sqlite_db_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolved_vector_index_path(self) -> Path:
        p = Path(self.local_vector_index_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def compliance_docs_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "compliance_docs"

    @property
    def sample_shipments_path(self) -> Path:
        return PROJECT_ROOT / "data" / "shipments" / "sample_shipments.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
