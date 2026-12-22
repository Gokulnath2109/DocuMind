"""Application service coordinating text cleaning, chunking, and persistence."""

import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import status

from app.core.chunker import DocumentChunker
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.structure_aware_chunker import (
    StructureAwareChunker,
    validate_and_summarize_chunks,
)
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.extraction_repository import ExtractionRepository
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
from app.schemas.chunk import (
    ChunkConfigRequest,
    ChunkingConfig,
    ChunkingResult,
    ChunkingSummary,
    ChunkRecord,
)


def _validate_uuid(value: str, code: str, label: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise AppError(
            code=code,
            message=f"Invalid {label} format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


class ChunkingService:
    """Orchestrates reading extraction output, cleaning/chunking, and persistence."""

    def __init__(
        self,
        settings: Settings,
        document_repository: DocumentRepository,
        extraction_repository: ExtractionRepository,
        chunk_repository: ChunkRepository,
        intelligence_repository: Optional[JsonDocumentIntelligenceRepository] = None,
    ) -> None:
        self._settings = settings
        self._document_repository = document_repository
        self._extraction_repository = extraction_repository
        self._chunk_repository = chunk_repository
        self._intelligence_repository = intelligence_repository

    def _resolve_config(self, override: ChunkConfigRequest | None) -> ChunkingConfig:
        chunk_size = (
            override.chunk_size
            if override and override.chunk_size is not None
            else self._settings.default_chunk_size_tokens
        )
        chunk_overlap = (
            override.chunk_overlap
            if override and override.chunk_overlap is not None
            else self._settings.default_chunk_overlap_tokens
        )

        if (
            chunk_size < self._settings.min_chunk_size_tokens
            or chunk_size > self._settings.max_chunk_size_tokens
        ):
            raise AppError(
                code="INVALID_CHUNKING_CONFIG",
                message=(
                    f"chunk_size must be between {self._settings.min_chunk_size_tokens} "
                    f"and {self._settings.max_chunk_size_tokens} tokens."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise AppError(
                code="INVALID_CHUNKING_CONFIG",
                message="chunk_overlap must be >= 0 and strictly less than chunk_size.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        strategy = (
            override.strategy
            if override and override.strategy in {"structure_aware", "fixed"}
            else "structure_aware"
        )
        min_tokens = (
            override.min_chunk_tokens
            if override and override.min_chunk_tokens is not None
            else min(80, chunk_size)
        )
        include_heading = (
            override.include_heading_context
            if override and override.include_heading_context is not None
            else True
        )

        return ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=strategy,
            min_chunk_tokens=min_tokens,
            target_chunk_tokens=chunk_size,
            include_heading_context=include_heading,
        )

    def chunk_document(
        self,
        document_id: str,
        config_override: ChunkConfigRequest | None = None,
    ) -> ChunkingResult:
        """Clean and chunk an extracted document, persisting and returning the result."""
        normalized_id = _validate_uuid(document_id, "INVALID_DOCUMENT_ID", "document ID")
        config = self._resolve_config(config_override)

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
                message=(
                    f"No extraction result found for document '{normalized_id}'. "
                    "Extract the document before chunking."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
            )

        structured_doc = (
            self._intelligence_repository.get_by_document_id(normalized_id)
            if self._intelligence_repository is not None
            else None
        )
        use_structure_aware = (
            config.strategy == "structure_aware"
            and structured_doc is not None
            and bool(structured_doc.blocks)
            and extraction.file_type not in {"csv", "excel"}
        )

        if use_structure_aware:
            assert structured_doc is not None
            chunks = StructureAwareChunker(config).chunk_structured_document(
                structured_doc=structured_doc,
                extraction=extraction,
                owner_id=record.owner_id,
            )
            if not chunks:
                chunks = DocumentChunker(config).chunk_extraction(extraction)
                effective_strategy = "fixed"
            else:
                effective_strategy = "structure_aware"
        else:
            chunks = DocumentChunker(config).chunk_extraction(extraction)
            for c in chunks:
                c.owner_id = record.owner_id
                c.chunking_strategy = "fixed"
                c.source_metadata.setdefault("chunking_strategy", "fixed")
            effective_strategy = "fixed"

        summary = validate_and_summarize_chunks(
            chunks,
            strategy=effective_strategy,
            min_chunk_tokens=config.min_chunk_tokens,
            max_chunk_tokens=config.chunk_size,
        )

        result = ChunkingResult(
            document_id=normalized_id,
            filename=extraction.filename,
            file_type=extraction.file_type,
            chunking_status="completed",
            chunked_at=datetime.now(timezone.utc),
            config=config,
            total_chunks=len(chunks),
            chunks=chunks,
            summary=summary,
        )

        saved = self._chunk_repository.save(result)
        self._document_repository.update_status(normalized_id, "chunked")
        return saved

    def get_chunks(self, document_id: str) -> ChunkingResult:
        """Retrieve persisted chunks for a document."""
        normalized_id = _validate_uuid(document_id, "INVALID_DOCUMENT_ID", "document ID")
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        chunking_result = self._chunk_repository.get_by_document_id(normalized_id)
        if chunking_result is None:
            raise AppError(
                code="CHUNKS_NOT_FOUND",
                message=f"No chunks found for document '{normalized_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return chunking_result

    def get_summary(self, document_id: str) -> Optional[ChunkingSummary]:
        """Return ChunkingSummary for a document if persisted chunks exist."""
        chunking_result = self._chunk_repository.get_by_document_id(document_id)
        if chunking_result is None:
            return None
        if chunking_result.summary is not None:
            return chunking_result.summary
        return validate_and_summarize_chunks(
            chunking_result.chunks,
            strategy=chunking_result.config.strategy,
            min_chunk_tokens=chunking_result.config.min_chunk_tokens,
            max_chunk_tokens=chunking_result.config.chunk_size,
        )

    def get_chunk_by_id(self, document_id: str, chunk_id: str) -> ChunkRecord:
        """Retrieve a single chunk and its metadata by chunk ID."""
        normalized_chunk_id = _validate_uuid(chunk_id, "INVALID_CHUNK_ID", "chunk ID")
        chunking_result = self.get_chunks(document_id)
        for chunk in chunking_result.chunks:
            if chunk.chunk_id == normalized_chunk_id:
                return chunk
        raise AppError(
            code="CHUNK_NOT_FOUND",
            message=f"Chunk '{normalized_chunk_id}' was not found for document '{document_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
