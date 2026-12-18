"""Repository for persisting per-document embeddings as JSON files."""

import json
import os
import threading
from pathlib import Path
from typing import Optional, Protocol

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.embedding import DocumentEmbeddingSet, EmbeddingRecord


class EmbeddingRepository(Protocol):
    """Interface for embedding persistence (swappable for Qdrant/PostgreSQL later)."""

    def save(self, embedding_set: DocumentEmbeddingSet) -> DocumentEmbeddingSet: ...
    def get_by_document_id(self, document_id: str) -> Optional[DocumentEmbeddingSet]: ...
    def get_by_chunk_id(self, chunk_id: str) -> Optional[EmbeddingRecord]: ...
    def delete_by_document_id(self, document_id: str) -> bool: ...


class JsonEmbeddingRepository:
    """Stores each document's generated embeddings in its own JSON file."""

    def __init__(self, embeddings_dir: Path) -> None:
        self._embeddings_dir = embeddings_dir.resolve()
        self._lock = threading.Lock()

    def _file_for_document(self, document_id: str) -> Path:
        target = (self._embeddings_dir / f"{document_id}.json").resolve()
        if self._embeddings_dir not in target.parents:
            raise AppError(
                code="INVALID_STORAGE_PATH",
                message="Invalid embedding storage path.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return target

    def save(self, embedding_set: DocumentEmbeddingSet) -> DocumentEmbeddingSet:
        with self._lock:
            try:
                self._embeddings_dir.mkdir(parents=True, exist_ok=True)
                target = self._file_for_document(embedding_set.document_id)
                temp_file = target.with_suffix(".json.tmp")
                serialized = json.dumps(
                    embedding_set.model_dump(mode="json", exclude_none=True),
                    indent=2,
                    ensure_ascii=False,
                )
                temp_file.write_text(serialized, encoding="utf-8")
                os.replace(temp_file, target)
                return embedding_set
            except AppError:
                raise
            except OSError as exc:
                raise AppError(
                    code="EMBEDDING_STORAGE_ERROR",
                    message="Failed to persist document embeddings.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

    def get_by_document_id(self, document_id: str) -> Optional[DocumentEmbeddingSet]:
        with self._lock:
            target = self._file_for_document(document_id)
            if not target.exists():
                return None
            try:
                raw = target.read_text(encoding="utf-8")
                data = json.loads(raw)
                return DocumentEmbeddingSet.model_validate(data)
            except Exception as exc:
                raise AppError(
                    code="EMBEDDING_STORAGE_ERROR",
                    message="Stored embedding data is corrupted or unreadable.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

    def get_by_chunk_id(self, chunk_id: str) -> Optional[EmbeddingRecord]:
        with self._lock:
            if not self._embeddings_dir.exists():
                return None
            for file_path in self._embeddings_dir.glob("*.json"):
                try:
                    raw = file_path.read_text(encoding="utf-8")
                    data = json.loads(raw)
                    embedding_set = DocumentEmbeddingSet.model_validate(data)
                except Exception:
                    continue
                for record in embedding_set.embeddings:
                    if record.chunk_id == chunk_id:
                        return record
            return None

    def delete_by_document_id(self, document_id: str) -> bool:
        with self._lock:
            target = self._file_for_document(document_id)
            if not target.exists():
                return False
            try:
                target.unlink()
                return True
            except OSError as exc:
                raise AppError(
                    code="EMBEDDING_STORAGE_ERROR",
                    message="Failed to remove stored embedding data.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc
