"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, List, Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed application settings."""

    app_name: str = "RAG Document Intelligence System"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: Annotated[List[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    max_upload_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    upload_chunk_size_bytes: int = 64 * 1024  # 64 KB
    allowed_extensions: Annotated[List[str], NoDecode] = [
        ".pdf",
        ".docx",
        ".pptx",
        ".txt",
        ".csv",
        ".xlsx",
        ".xls",
    ]
    storage_dir: Path = ROOT_DIR / "storage"
    default_chunk_size_tokens: int = 350
    default_chunk_overlap_tokens: int = 50
    min_chunk_size_tokens: int = 50
    max_chunk_size_tokens: int = 2000
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    embedding_batch_size: int = 32
    embedding_device: str = "cpu"
    bge_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    qdrant_path: Path = Path("qdrant")
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_collection_name: str = "documind_chunks"
    qdrant_vector_size: int = 384
    qdrant_upsert_batch_size: int = 64
    default_top_k: int = 5
    max_top_k: int = 50
    default_min_score: Optional[float] = None
    default_search_mode: str = "semantic"
    rrf_k: int = 60
    hybrid_candidate_multiplier: int = 4
    hybrid_max_keyword_candidates: int = 100
    hybrid_semantic_weight: float = 1.0
    hybrid_keyword_weight: float = 1.0
    deduplicate_enabled_default: bool = False
    near_duplicate_threshold: float = 0.85
    reranker_enabled_default: bool = False
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    reranker_max_candidates: int = 20
    context_selection_enabled_default: bool = False
    metadata_aware_retrieval_default: bool = True
    max_context_chunks: int = 5
    max_context_tokens: int = 1500
    max_context_chars: int = 6000
    default_llm_provider: str = "gemini"
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 1024
    llm_timeout_seconds: float = 30.0
    retrieval_confidence_threshold: Optional[float] = None
    conversation_history_window: int = 6
    max_history_tokens: int = 500
    max_history_chars: int = 2000
    followup_rewriting_enabled_default: bool = True
    database_url: str = "postgresql+psycopg://documind:documind@localhost:5432/documind"
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    auth_cookie_name: str = "documind_access_token"
    auth_csrf_cookie_name: str = "documind_csrf_token"
    auth_cookie_secure: bool = False
    auth_cookie_samesite: str = "lax"

    @property
    def documents_dir(self) -> Path:
        """Directory where uploaded document binaries are stored."""
        return self.resolved_storage_dir / "documents"

    @property
    def extractions_dir(self) -> Path:
        """Directory where extracted document JSON results are stored."""
        return self.resolved_storage_dir / "extractions"

    @property
    def chunks_dir(self) -> Path:
        """Directory where chunked document JSON results are stored."""
        return self.resolved_storage_dir / "chunks"

    @property
    def embeddings_dir(self) -> Path:
        """Directory where document chunk embeddings are stored."""
        return self.resolved_storage_dir / "embeddings"

    @property
    def conversations_dir(self) -> Path:
        """Directory where persistent conversation metadata and messages are stored."""
        return self.resolved_storage_dir / "conversations"

    @property
    def evaluations_dir(self) -> Path:
        """Directory where RAG evaluation reports are persisted."""
        return self.resolved_storage_dir / "evaluations"

    @property
    def intelligence_dir(self) -> Path:
        """Directory where Module 1 Document Intelligence representations are persisted."""
        return self.resolved_storage_dir / "intelligence"

    @property
    def resolved_qdrant_path(self) -> Path:
        """Resolve qdrant_path against resolved_storage_dir if relative."""
        if self.qdrant_path.is_absolute():
            return self.qdrant_path
        return (self.resolved_storage_dir / self.qdrant_path).resolve()

    @property
    def metadata_file(self) -> Path:
        """Path to the local JSON metadata store."""
        return self.resolved_storage_dir / "documents_metadata.json"

    @property
    def resolved_storage_dir(self) -> Path:
        """Resolve relative storage_dir against BACKEND_DIR."""
        if self.storage_dir.is_absolute():
            return self.storage_dir
        return (BACKEND_DIR / self.storage_dir).resolve()

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_production(self) -> bool:
        """Return True when running in production environment."""
        return (self.environment or "").strip().lower() == "production"

    @field_validator("environment", mode="before")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        """Normalize and validate ENVIRONMENT."""
        normalized = str(value).strip().lower()
        if normalized not in {"development", "test", "staging", "production"}:
            raise ValueError("environment must be 'development', 'test', 'staging', or 'production'.")
        return normalized

    @field_validator("auth_cookie_samesite", mode="before")
    @classmethod
    def validate_auth_cookie_samesite(cls, value: str) -> str:
        """Normalize SameSite cookie attribute."""
        normalized = str(value).strip().lower()
        if normalized not in {"lax", "strict", "none"}:
            raise ValueError("auth_cookie_samesite must be 'lax', 'strict', or 'none'.")
        return normalized

    @field_validator("qdrant_url", mode="before")
    @classmethod
    def validate_qdrant_url(cls, value: Optional[str]) -> Optional[str]:
        """Normalize and validate optional QDRANT_URL."""
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        lowered = cleaned.lower()
        if not (lowered.startswith("http://") or lowered.startswith("https://")):
            raise ValueError("qdrant_url must start with 'http://' or 'https://'.")
        return cleaned.rstrip("/")

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def normalize_qdrant_api_key(cls, value: Optional[str]) -> Optional[str]:
        """Normalize optional QDRANT_API_KEY without exposing its value."""
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Enforce strict security invariants when ENVIRONMENT=production."""
        if self.qdrant_api_key and not self.qdrant_url:
            raise ValueError("QDRANT_API_KEY cannot be configured without QDRANT_URL.")

        if self.auth_cookie_samesite == "none" and not self.auth_cookie_secure:
            raise ValueError("AUTH_COOKIE_SECURE must be true when AUTH_COOKIE_SAMESITE='none'.")

        if not self.is_production:
            return self

        if self.debug:
            raise ValueError("DEBUG must be false when ENVIRONMENT=production.")
        if not self.auth_cookie_secure:
            raise ValueError("AUTH_COOKIE_SECURE must be true when ENVIRONMENT=production.")
        if len((self.jwt_secret_key or "").strip()) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters when ENVIRONMENT=production.")
        if not self.cors_origins or any("*" in origin for origin in self.cors_origins):
            raise ValueError(
                "CORS_ORIGINS must explicitly list allowed origins without wildcards when ENVIRONMENT=production."
            )
        if not self.qdrant_url:
            raise ValueError("QDRANT_URL must be configured when ENVIRONMENT=production.")
        return self

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def parse_allowed_extensions(cls, value: str | List[str]) -> List[str]:
        """Normalize allowed extensions to lowercase with leading dot."""
        items = (
            [ext.strip() for ext in value.split(",") if ext.strip()]
            if isinstance(value, str)
            else list(value)
        )
        return [ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in items]

    @field_validator("embedding_device", mode="before")
    @classmethod
    def validate_embedding_device(cls, value: str) -> str:
        """Ensure device is one of the supported runtime targets."""
        normalized = str(value).strip().lower()
        if normalized not in {"cpu", "cuda"}:
            raise ValueError("embedding_device must be 'cpu' or 'cuda'.")
        return normalized

    @field_validator(
        "embedding_dimensions",
        "embedding_batch_size",
        "qdrant_vector_size",
        "qdrant_upsert_batch_size",
        "default_top_k",
        "max_top_k",
        "rrf_k",
        "hybrid_candidate_multiplier",
        "hybrid_max_keyword_candidates",
        "reranker_max_candidates",
        "max_context_chunks",
        "max_context_tokens",
        "max_context_chars",
        "llm_max_output_tokens",
        "conversation_history_window",
        "max_history_tokens",
        "max_history_chars",
        "access_token_expire_minutes",
    )
    @classmethod
    def validate_positive_embedding_ints(cls, value: int) -> int:
        """Ensure vector dimensions, batch sizes, and retrieval limits are positive integers."""
        if value <= 0:
            raise ValueError("Dimensions, batch sizes, and retrieval limits must be > 0.")
        return value

    @field_validator("jwt_algorithm", mode="before")
    @classmethod
    def validate_jwt_algorithm(cls, value: str) -> str:
        """Allow only safe explicit JWT signing algorithms."""
        normalized = str(value).strip().upper()
        if normalized not in {"HS256", "HS384", "HS512"}:
            raise ValueError("jwt_algorithm must be HS256, HS384, or HS512.")
        return normalized

    @field_validator("default_llm_provider", mode="before")
    @classmethod
    def validate_default_llm_provider(cls, value: str) -> str:
        """Ensure default_llm_provider is 'gemini' or 'ollama'."""
        normalized = str(value).strip().lower()
        if normalized not in {"gemini", "ollama"}:
            raise ValueError("default_llm_provider must be 'gemini' or 'ollama'.")
        return normalized

    @field_validator("llm_temperature")
    @classmethod
    def validate_llm_temperature(cls, value: float) -> float:
        """Ensure llm_temperature is between 0.0 and 2.0."""
        if not 0.0 <= value <= 2.0:
            raise ValueError("llm_temperature must be between 0.0 and 2.0.")
        return value

    @field_validator("llm_timeout_seconds")
    @classmethod
    def validate_llm_timeout_seconds(cls, value: float) -> float:
        """Ensure llm_timeout_seconds is greater than 0."""
        if value <= 0.0:
            raise ValueError("llm_timeout_seconds must be greater than 0.")
        return value

    @field_validator("retrieval_confidence_threshold", mode="before")
    @classmethod
    def validate_retrieval_confidence_threshold(
        cls, value: Optional[float | str]
    ) -> Optional[float]:
        """Ensure retrieval_confidence_threshold is None or within [-1.0, 1.0]."""
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            value = float(stripped)
        if value < -1.0 or value > 1.0:
            raise ValueError(
                "retrieval_confidence_threshold must be between -1.0 and 1.0."
            )
        return float(value)

    @field_validator("default_search_mode", mode="before")
    @classmethod
    def validate_default_search_mode(cls, value: str) -> str:
        """Ensure default_search_mode is semantic, keyword, or hybrid."""
        normalized = str(value).strip().lower()
        if normalized not in {"semantic", "keyword", "hybrid"}:
            raise ValueError("default_search_mode must be 'semantic', 'keyword', or 'hybrid'.")
        return normalized

    @field_validator("default_min_score")
    @classmethod
    def validate_default_min_score(cls, value: Optional[float]) -> Optional[float]:
        """Ensure default_min_score is within cosine similarity bounds [-1.0, 1.0]."""
        if value is not None and (value < -1.0 or value > 1.0):
            raise ValueError("default_min_score must be between -1.0 and 1.0.")
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | List[str]) -> List[str]:
        """Allow comma-separated CORS origins in environment variables."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
