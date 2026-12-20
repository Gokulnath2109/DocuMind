"""Document metadata persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Optional, Protocol

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppError
from app.db.models import DocumentModel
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


class SqlAlchemyDocumentRepository:
    """PostgreSQL/SQLAlchemy document metadata repository scoped by owner_id."""

    def __init__(self, session: Session, owner_id: Optional[str] = None) -> None:
        self._session = session
        self._owner_id = owner_id

    @staticmethod
    def _to_schema(model: DocumentModel) -> DocumentMetadata:
        return DocumentMetadata(
            document_id=model.id,
            owner_id=model.owner_id,
            original_filename=model.original_filename,
            stored_filename=model.stored_filename,
            file_extension=model.file_extension,
            mime_type=model.mime_type,
            file_size=model.file_size,
            storage_path=model.storage_path,
            upload_timestamp=model.upload_timestamp,
            processing_status=model.processing_status,
        )

    def create(self, document: DocumentMetadata) -> DocumentMetadata:
        effective_owner = document.owner_id or self._owner_id
        if not effective_owner:
            raise AppError(
                code="OWNER_REQUIRED",
                message="Document owner is required.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        model = DocumentModel(
            id=document.document_id,
            owner_id=effective_owner,
            original_filename=document.original_filename,
            stored_filename=document.stored_filename,
            file_extension=document.file_extension,
            mime_type=document.mime_type,
            file_size=document.file_size,
            storage_path=document.storage_path,
            processing_status=document.processing_status,
            upload_timestamp=document.upload_timestamp,
        )
        self._session.add(model)
        self._session.commit()
        self._session.refresh(model)
        return self._to_schema(model)

    def list_all(self) -> List[DocumentMetadata]:
        stmt = select(DocumentModel)
        if self._owner_id is not None:
            stmt = stmt.where(DocumentModel.owner_id == self._owner_id)
        stmt = stmt.order_by(DocumentModel.upload_timestamp.desc())
        rows = self._session.execute(stmt).scalars().all()
        return [self._to_schema(row) for row in rows]

    def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]:
        stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        if self._owner_id is not None:
            stmt = stmt.where(DocumentModel.owner_id == self._owner_id)
        row = self._session.execute(stmt).scalar_one_or_none()
        return self._to_schema(row) if row is not None else None

    def update_status(
        self, document_id: str, processing_status: str
    ) -> Optional[DocumentMetadata]:
        stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        if self._owner_id is not None:
            stmt = stmt.where(DocumentModel.owner_id == self._owner_id)
        row = self._session.execute(stmt).scalar_one_or_none()
        if row is None:
            return None
        row.processing_status = processing_status
        self._session.commit()
        self._session.refresh(row)
        return self._to_schema(row)

    def delete(self, document_id: str) -> bool:
        stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        if self._owner_id is not None:
            stmt = stmt.where(DocumentModel.owner_id == self._owner_id)
        row = self._session.execute(stmt).scalar_one_or_none()
        if row is None:
            return False
        self._session.delete(row)
        self._session.commit()
        return True
