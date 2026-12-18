"""Repository for persisting per-document extraction results as JSON files."""

import json
import os
import threading
from pathlib import Path
from typing import Optional, Protocol

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.extraction import ExtractionResult


class ExtractionRepository(Protocol):
    """Interface for extraction persistence (swappable for PostgreSQL later)."""

    def save(self, result: ExtractionResult) -> ExtractionResult: ...
    def get_by_document_id(self, document_id: str) -> Optional[ExtractionResult]: ...
    def delete_by_document_id(self, document_id: str) -> bool: ...


class JsonExtractionRepository:
    """Stores each document's extraction output in its own JSON file."""

    def __init__(self, extractions_dir: Path) -> None:
        self._extractions_dir = extractions_dir.resolve()
        self._lock = threading.Lock()

    def _file_for_document(self, document_id: str) -> Path:
        target = (self._extractions_dir / f"{document_id}.json").resolve()
        if self._extractions_dir not in target.parents:
            raise AppError(
                code="INVALID_STORAGE_PATH",
                message="Invalid extraction storage path.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return target

    def save(self, result: ExtractionResult) -> ExtractionResult:
        with self._lock:
            try:
                self._extractions_dir.mkdir(parents=True, exist_ok=True)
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
                    code="EXTRACTION_STORAGE_ERROR",
                    message="Failed to persist document extraction result.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

    def get_by_document_id(self, document_id: str) -> Optional[ExtractionResult]:
        with self._lock:
            target = self._file_for_document(document_id)
            if not target.exists():
                return None
            try:
                raw = target.read_text(encoding="utf-8")
                data = json.loads(raw)
                return ExtractionResult.model_validate(data)
            except Exception as exc:
                raise AppError(
                    code="EXTRACTION_STORAGE_ERROR",
                    message="Stored extraction result is corrupted or unreadable.",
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
                    code="EXTRACTION_STORAGE_ERROR",
                    message="Failed to remove stored extraction result.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc
