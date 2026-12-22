"""Atomic JSON persistence for Module 1 Document Intelligence representations."""

import json
import os
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.document_intelligence import StructuredDocument

_TITLE_CACHE: Dict[Path, Tuple[int, Optional[str]]] = {}
_TITLE_CACHE_LOCK = threading.Lock()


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
                try:
                    mtime_ns = path.stat().st_mtime_ns
                    with _TITLE_CACHE_LOCK:
                        _TITLE_CACHE[path] = (mtime_ns, doc.document_title)
                except OSError:
                    pass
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

    def get_title_by_document_id(self, document_id: str) -> Optional[str]:
        """Return document_title using an mtime_ns-validated cache without full Pydantic parsing."""
        path = self._file_for(document_id)
        try:
            st = path.stat()
        except OSError:
            return None
        if not path.is_file():
            return None

        with _TITLE_CACHE_LOCK:
            cached = _TITLE_CACHE.get(path)
            if cached is not None and cached[0] == st.st_mtime_ns:
                return cached[1]

        with self._lock:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                title = raw.get("document_title") if isinstance(raw, dict) else None
                title_str = str(title) if isinstance(title, str) and title else None
            except (OSError, json.JSONDecodeError, ValueError):
                return None

        with _TITLE_CACHE_LOCK:
            _TITLE_CACHE[path] = (st.st_mtime_ns, title_str)
        return title_str

    def delete_by_document_id(self, document_id: str) -> bool:
        path = self._file_for(document_id)
        with _TITLE_CACHE_LOCK:
            _TITLE_CACHE.pop(path, None)
        with self._lock:
            if not path.exists():
                return False
            try:
                path.unlink()
                return True
            except OSError:
                return False
