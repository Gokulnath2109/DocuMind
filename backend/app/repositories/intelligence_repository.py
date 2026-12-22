"""Atomic JSON persistence for Module 1 Document Intelligence representations."""

import json
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.document_intelligence import StructuredDocument


class JsonDocumentIntelligenceRepository:
    """Thread-safe JSON store for per-document StructuredDocument artifacts."""

    def __init__(self, intelligence_dir: Path) -> None:
        self._dir = intelligence_dir
        self._lock = threading.Lock()

    def _file_for(self, document_id: str) -> Path:
        return self._dir / f"{document_id}.json"

    def save(self, doc: StructuredDocument) -> StructuredDocument:
        path = self._file_for(doc.document_id)
        with self._lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temp_file = path.with_suffix(".json.tmp")
                temp_file.write_text(
                    json.dumps(doc.model_dump(mode="json"), indent=2),
                    encoding="utf-8",
                )
                os.replace(temp_file, path)
            except OSError as exc:
                raise AppError(
                    code="INTELLIGENCE_STORAGE_ERROR",
                    message="Failed to persist document intelligence artifact.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc
        return doc

    def get_by_document_id(self, document_id: str) -> Optional[StructuredDocument]:
        path = self._file_for(document_id)
        with self._lock:
            if not path.exists() or not path.is_file():
                return None
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return StructuredDocument.model_validate(raw)
            except (OSError, json.JSONDecodeError, ValueError):
                return None

    def delete_by_document_id(self, document_id: str) -> bool:
        path = self._file_for(document_id)
        with self._lock:
            if not path.exists():
                return False
            try:
                path.unlink()
                return True
            except OSError:
                return False
