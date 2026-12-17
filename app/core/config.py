"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import field_validator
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
        ".txt",
        ".csv",
    ]
    storage_dir: Path = ROOT_DIR / "storage"

    @property
    def documents_dir(self) -> Path:
        """Directory where uploaded document binaries are stored."""
        return self.resolved_storage_dir / "documents"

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
