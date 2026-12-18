"""Repository for persisting per-document chunks as JSON files."""

import json
import os
import threading
from pathlib import Path
from typing import Optional, Protocol

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.chunk import ChunkingResult


class ChunkRepository(Protocol):
    """Interface for chunk persistence (swappable for PostgreSQL/Qdrant later)."""

    def save(self, result: ChunkingResult) -> ChunkingResult: ...
    def get_by_document_id(self, document_id: str) -> Optional[ChunkingResult]: ...
    def delete_by_document_id(self, document_id: str) -> bool: ...


class JsonChunkRepository:
    """Stores each document's generated chunks in its own JSON file."""

    def __init__(self, chunks_dir: Path) -> None:
        self._chunks_dir = chunks_dir.resolve()
        self._lock = threading.Lock()

    def _file_for_document(self, document_id: str) -> Path:
        target = (self._chunks_dir / f"{document_id}.json").resolve()
        if self._chunks_dir not in target.parents:
            raise AppError(
                code="INVALID_STORAGE_PATH",
                message="Invalid chunk storage path.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return target

    def save(self, result: ChunkingResult) -> ChunkingResult:
        with self._lock:
            try:
                self._chunks_dir.mkdir(parents=True, exist_ok=True)
                target = self._file_for_document(result.document_id)
                temp_file = target.with_suffix(".json.tmp")
                serialized = json.dumps(
                    result.model_dump(mode="json", exclude_none=True),
                    indent=2,
                    ensure_ascii=False,
                )
                temp_file.write_text(serialized, encoding="utf-8")
                os.replace(temp_file, target)
                return result
            except AppError:
                raise
            except OSError as exc:
                raise AppError(
                    code="CHUNK_STORAGE_ERROR",
                    message="Failed to persist document chunks.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

    def get_by_document_id(self, document_id: str) -> Optional[ChunkingResult]:
        with self._lock:
            target = self._file_for_document(document_id)
            if not target.exists():
                return None
            try:
                raw = target.read_text(encoding="utf-8")
                data = json.loads(raw)
                return ChunkingResult.model_validate(data)
            except Exception as exc:
                raise AppError(
                    code="CHUNK_STORAGE_ERROR",
                    message="Stored chunk data is corrupted or unreadable.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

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
                    code="CHUNK_STORAGE_ERROR",
                    message="Failed to remove stored chunk data.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc
