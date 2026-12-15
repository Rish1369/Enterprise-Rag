"""Application configuration driven by environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central Pydantic v2 settings for CodeSense Enterprise v3.0."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CodeSense Enterprise"
    app_version: str = "3.0.0"
    environment: Literal["development", "testing", "staging", "production"] = "development"
    log_level: str = "INFO"

    # Server & CORS
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # PostgreSQL + pgvector Database Configuration
    database_url: str = "postgresql://codesense:codesense@localhost:5432/codesense"
    auto_sqlite_fallback: bool = True
    sqlite_fallback_path: str = "storage/codesense_dev.sqlite3"
    db_pool_min_size: int = Field(default=2, ge=1, le=50)
    db_pool_max_size: int = Field(default=10, ge=1, le=100)

    # Plugin Backends
    vector_backend: Literal["pgvector", "qdrant"] = "pgvector"
    graph_backend: Literal["networkx", "neo4j"] = "networkx"
    keyword_backend: Literal["bm25", "pg_tsvector"] = "bm25"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=32, le=4096)
    # fastembed = real ONNX model (downloads ~130MB once); hash = deterministic offline feature hashing
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"

    # Async Ingestion Pipeline
    # thread = bounded background ThreadPoolExecutor; inline = run synchronously (tests / debugging)
    ingestion_executor: Literal["thread", "inline"] = "thread"
    ingestion_max_workers: int = Field(default=2, ge=1, le=16)
    max_upload_mb: int = Field(default=20, ge=1, le=500)
    max_repo_files: int = Field(default=5000, ge=1, le=100000)
    max_file_kb: int = Field(default=512, ge=1, le=10240)
    max_source_total_mb: int = Field(default=200, ge=1, le=10240)
    git_clone_depth: int = Field(default=1, ge=0, le=1000)
    allowed_git_hosts: str = "github.com"
    # Allows ingesting local filesystem git repos / file:// URLs. Keep false in any shared deployment.
    allow_local_repo_paths: bool = False

    # JWT Authentication & Demo Seeding
    jwt_secret_key: str = "codesense-enterprise-dev-secret-key-change-in-prod-32bytes"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=5, le=10080)
    seed_demo_data: bool = True
    demo_tenant_slug: str = "default"
    demo_tenant_name: str = "CodeSense Default Workspace"
    demo_admin_email: str = "admin@codesense.dev"
    demo_admin_password: str = "admin123"

    # Sliding-Window Rate Limiter
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=60, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Local tenant artifact storage (for cloned repos / uploaded files / graph snapshots)
    storage_root: str = "storage"

    # Optional LLM Provider Credentials
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    huggingfacehub_api_token: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # Phase 3: Retrieval, Semantic Cache, Context & Memory
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=1)
    reranker_enabled: bool = True
    reranker_model: str = "ms-marco-TinyBERT-L-2-v2"
    stm_window_turns: int = Field(default=6, ge=1, le=50)
    stm_compaction_threshold: int = Field(default=10, ge=2, le=200)
    ltm_max_items: int = Field(default=8, ge=1, le=50)
    default_top_k: int = Field(default=5, ge=1, le=30)

    # Phase 4: Resilient LLM Gateway, Guardrails & Observability
    llm_fallback_chain: str = "gemini,groq,openai,anthropic,huggingface,ollama,local_synthesizer"
    llm_circuit_failure_threshold: int = Field(default=3, ge=1, le=20)
    llm_circuit_cooldown_seconds: int = Field(default=60, ge=1, le=3600)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    guardrails_enabled: bool = True
    guardrail_block_injections: bool = True
    guardrail_redact_pii: bool = True
    guardrail_redact_secrets: bool = True
    metrics_enabled: bool = True

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_git_host_list(self) -> List[str]:
        return [h.strip().lower() for h in self.allowed_git_hosts.split(",") if h.strip()]

    @property
    def llm_fallback_list(self) -> List[str]:
        return [p.strip().lower() for p in self.llm_fallback_chain.split(",") if p.strip()]

    @property
    def storage_path(self) -> Path:
        return Path(self.storage_root)

    def get_tenant_storage_dir(self, tenant_id: str) -> Path:
        """Return isolated filesystem directory for a given tenant."""
        return self.storage_path / "tenants" / tenant_id


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
