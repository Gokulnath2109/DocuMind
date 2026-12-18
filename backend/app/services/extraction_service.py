"""Application service coordinating document parsing and extraction persistence."""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.parsers.parser_factory import get_parser
from app.repositories.document_repository import DocumentRepository
from app.repositories.extraction_repository import ExtractionRepository
from app.schemas.extraction import ExtractionResult


def _validate_document_id(document_id: str) -> str:
    try:
        return str(uuid.UUID(document_id))
    except ValueError as exc:
        raise AppError(
            code="INVALID_DOCUMENT_ID",
            message="Invalid document ID format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


class ExtractionService:
    """Orchestrates document text extraction while preserving source metadata."""

    def __init__(
        self,
        settings: Settings,
        document_repository: DocumentRepository,
        extraction_repository: ExtractionRepository,
    ) -> None:
        self._documents_dir = settings.documents_dir.resolve()
        self._document_repository = document_repository
        self._extraction_repository = extraction_repository

    def _resolve_document_file(self, storage_path: str) -> Path:
        resolved = Path(storage_path).resolve()
        if self._documents_dir not in resolved.parents:
            raise AppError(
                code="INVALID_STORAGE_PATH",
                message="Document path is outside the configured storage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if not resolved.exists() or not resolved.is_file():
            raise AppError(
                code="DOCUMENT_FILE_MISSING",
                message="Stored document file could not be found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return resolved

    def extract_document(self, document_id: str) -> ExtractionResult:
        """Parse a stored document, persist extraction results, and return them."""
        normalized_id = _validate_document_id(document_id)
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        file_path = self._resolve_document_file(record.storage_path)
        parser = get_parser(record.file_extension)
        parsed = parser.parse(file_path)

        result = ExtractionResult(
            document_id=normalized_id,
            filename=record.original_filename,
            file_type=parsed.file_type,
            extraction_status="completed",
            extracted_at=datetime.now(timezone.utc),
            total_pages=parsed.total_pages,
            total_slides=parsed.total_slides,
            total_sheets=parsed.total_sheets,
            total_sections=parsed.total_sections,
            document_metadata=parsed.document_metadata,
            sections=parsed.sections,
        )

        saved = self._extraction_repository.save(result)
        self._document_repository.update_status(normalized_id, "extracted")
        return saved

    def get_extraction(self, document_id: str) -> ExtractionResult:
        """Retrieve persisted extraction results for a document."""
        normalized_id = _validate_document_id(document_id)
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        extraction = self._extraction_repository.get_by_document_id(normalized_id)
        if extraction is None:
            raise AppError(
                code="EXTRACTION_NOT_FOUND",
                message=f"No extraction result found for document '{normalized_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return extraction
