"""Document metadata persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Optional, Protocol

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata


class DocumentRepository(Protocol):
    """Repository interface so JSON storage can be swapped for PostgreSQL later."""

    def create(self, document: DocumentMetadata) -> DocumentMetadata: ...
    def list_all(self) -> List[DocumentMetadata]: ...
    def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]: ...
    def update_status(
        self, document_id: str, processing_status: str
    ) -> Optional[DocumentMetadata]: ...
    def delete(self, document_id: str) -> bool: ...


class JsonDocumentRepository:
    """Thread-safe local JSON file repository for document metadata."""

    def __init__(self, metadata_file: Path) -> None:
        self._metadata_file = metadata_file
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> List[DocumentMetadata]:
        if not self._metadata_file.exists():
            return []

        try:
            raw_text = self._metadata_file.read_text(encoding="utf-8")
            if not raw_text.strip():
                return []
            data = json.loads(raw_text)
            if not isinstance(data, list):
                raise ValueError("Metadata root must be a JSON array.")
            return [DocumentMetadata.model_validate(item) for item in data]
        except Exception as exc:
            raise AppError(
                code="METADATA_STORAGE_ERROR",
                message="Document metadata storage is corrupted or unreadable.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def _write_all_unlocked(self, records: List[DocumentMetadata]) -> None:
        try:
            self._metadata_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self._metadata_file.with_suffix(".json.tmp")
            serialized = json.dumps(
                [record.model_dump(mode="json") for record in records],
                indent=2,
            )
            temp_file.write_text(serialized, encoding="utf-8")
            os.replace(temp_file, self._metadata_file)
        except OSError as exc:
            raise AppError(
                code="METADATA_STORAGE_ERROR",
                message="Failed to persist document metadata.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def create(self, document: DocumentMetadata) -> DocumentMetadata:
        with self._lock:
            records = self._read_all_unlocked()
            records.append(document)
            self._write_all_unlocked(records)
            return document

    def list_all(self) -> List[DocumentMetadata]:
        with self._lock:
            records = self._read_all_unlocked()
            return sorted(records, key=lambda d: d.upload_timestamp, reverse=True)

    def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]:
        with self._lock:
            records = self._read_all_unlocked()
            return next((d for d in records if d.document_id == document_id), None)

    def update_status(
        self, document_id: str, processing_status: str
    ) -> Optional[DocumentMetadata]:
        with self._lock:
            records = self._read_all_unlocked()
            for idx, record in enumerate(records):
                if record.document_id == document_id:
                    updated = record.model_copy(
                        update={"processing_status": processing_status}
                    )
                    records[idx] = updated
                    self._write_all_unlocked(records)
                    return updated
            return None

    def delete(self, document_id: str) -> bool:
        with self._lock:
            records = self._read_all_unlocked()
            remaining = [d for d in records if d.document_id != document_id]
            if len(remaining) == len(records):
                return False
            self._write_all_unlocked(remaining)
            return True
