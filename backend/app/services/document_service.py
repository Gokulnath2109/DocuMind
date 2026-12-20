"""Application business logic for document upload, listing, retrieval, and deletion."""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile, status

from app.core.exceptions import AppError
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.embedding_repository import EmbeddingRepository
from app.repositories.extraction_repository import ExtractionRepository
from app.repositories.qdrant_repository import QdrantVectorRepository
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadata,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.services.storage_service import LocalStorageService


def _validate_document_id(document_id: str) -> str:
    try:
        parsed = uuid.UUID(document_id)
    except ValueError as exc:
        raise AppError(
            code="INVALID_DOCUMENT_ID",
            message="Invalid document ID format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc
    return str(parsed)


class DocumentService:
    """Coordinates file storage operations and metadata repository persistence."""

    def __init__(
        self,
        storage_service: LocalStorageService,
        repository: DocumentRepository,
        extraction_repository: ExtractionRepository | None = None,
        chunk_repository: ChunkRepository | None = None,
        embedding_repository: EmbeddingRepository | None = None,
        qdrant_repository: QdrantVectorRepository | None = None,
        owner_id: str | None = None,
    ) -> None:
        self._storage = storage_service
        self._repository = repository
        self._extraction_repository = extraction_repository
        self._chunk_repository = chunk_repository
        self._embedding_repository = embedding_repository
        self._qdrant_repository = qdrant_repository
        self._owner_id = owner_id

    async def upload_document(self, upload_file: UploadFile) -> DocumentUploadResponse:
        """Validate, store, and record metadata for an uploaded document."""
        stored = await self._storage.save_upload(upload_file)

        metadata = DocumentMetadata(
            document_id=stored.document_id,
            owner_id=self._owner_id,
            original_filename=stored.original_filename,
            stored_filename=stored.stored_filename,
            file_extension=stored.file_extension,
            mime_type=stored.mime_type,
            file_size=stored.file_size,
            storage_path=stored.storage_path,
            upload_timestamp=datetime.now(timezone.utc),
            processing_status="uploaded",
        )

        try:
            saved = self._repository.create(metadata)
        except Exception:
            # Roll back physical file if metadata persistence fails.
            self._storage.delete_file(stored.storage_path)
            raise

        return DocumentUploadResponse(
            message="Document uploaded successfully.",
            document=DocumentResponse.from_metadata(saved),
        )

    def list_documents(self) -> DocumentListResponse:
        """Return public metadata for all uploaded documents."""
        records = self._repository.list_all()
        items = [DocumentResponse.from_metadata(record) for record in records]
        return DocumentListResponse(documents=items, total=len(items))

    def get_document(self, document_id: str) -> DocumentResponse:
        """Retrieve public metadata for a single document by ID."""
        normalized_id = _validate_document_id(document_id)
        record = self._repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return DocumentResponse.from_metadata(record)

    def get_document_file(self, document_id: str) -> tuple[Path, DocumentMetadata]:
        """Resolve and validate the stored file path for an owned document."""
        normalized_id = _validate_document_id(document_id)
        record = self._repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        base_dir = self._storage._settings.documents_dir.resolve()
        resolved_path = Path(record.storage_path).resolve()
        if not resolved_path.is_relative_to(base_dir):
            raise AppError(
                code="INVALID_FILE_PATH",
                message="Document storage path is outside the allowed directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if not resolved_path.is_file():
            raise AppError(
                code="FILE_NOT_FOUND",
                message=f"Stored file for document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return resolved_path, record

    def delete_document(self, document_id: str) -> DocumentDeleteResponse:
        """Delete a document's stored file and metadata."""
        normalized_id = _validate_document_id(document_id)
        record = self._repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        # Delete Qdrant vectors FIRST so if vector cleanup fails, local records remain intact for retry.
        if self._qdrant_repository is not None:
            self._qdrant_repository.delete_document_points(normalized_id)

        # Delete physical file (safe if already missing), then remove metadata, extraction, chunks, and embeddings.
        self._storage.delete_file(record.storage_path)
        self._repository.delete(normalized_id)
        if self._extraction_repository is not None:
            self._extraction_repository.delete_by_document_id(normalized_id)
        if self._chunk_repository is not None:
            self._chunk_repository.delete_by_document_id(normalized_id)
        if self._embedding_repository is not None:
            self._embedding_repository.delete_by_document_id(normalized_id)

        return DocumentDeleteResponse(
            message="Document deleted successfully.",
            document_id=normalized_id,
        )
