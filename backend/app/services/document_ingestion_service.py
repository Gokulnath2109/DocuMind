"""Orchestration service for end-to-end document ingestion (extract -> chunk -> embed -> index)."""

import logging
import threading
import uuid
from typing import Callable, Dict, List, Optional

from fastapi import status

from app.core.exceptions import AppError
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import DocumentProcessResponse, DocumentResponse
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.upload_cancellation import (
    UploadCancelledError,
    begin_processing,
    finish_processing,
)
from app.services.vector_index_service import VectorIndexService

logger = logging.getLogger(__name__)

_REGISTRY_LOCK = threading.Lock()
_PROCESSING_LOCKS: Dict[str, threading.Lock] = {}

_IN_PROGRESS_STATUSES = {"extracting", "chunking", "embedding", "indexing"}
_STAGE_ORDER = ("extract", "chunk", "embed", "index")
_STAGE_ACTIVE_STATUS = {
    "extract": "extracting",
    "chunk": "chunking",
    "embed": "embedding",
    "index": "indexing",
}
_STAGE_FAILED_STATUS = {
    "extract": "extraction_failed",
    "chunk": "chunking_failed",
    "embed": "embedding_failed",
    "index": "indexing_failed",
}
_START_INDEX_BY_STATUS = {
    "uploaded": 0,
    "extraction_failed": 0,
    "extracted": 1,
    "chunking_failed": 1,
    "chunked": 2,
    "embedding_failed": 2,
    "embedded": 3,
    "indexing_failed": 3,
}


def _get_document_lock(document_id: str) -> threading.Lock:
    with _REGISTRY_LOCK:
        lock = _PROCESSING_LOCKS.get(document_id)
        if lock is None:
            lock = threading.Lock()
            _PROCESSING_LOCKS[document_id] = lock
        return lock


def _validate_document_id(document_id: str) -> str:
    try:
        return str(uuid.UUID(document_id))
    except ValueError as exc:
        raise AppError(
            code="INVALID_DOCUMENT_ID",
            message=f"Invalid document ID format: '{document_id}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


class DocumentIngestionService:
    """Safely orchestrates extract -> chunk -> embed -> index with per-document locking and stage recovery."""

    def __init__(
        self,
        document_repository: DocumentRepository,
        extraction_service: ExtractionService,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vector_index_service: VectorIndexService,
    ) -> None:
        self._document_repository = document_repository
        self._extraction_service = extraction_service
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._vector_index_service = vector_index_service

    def process_document(
        self,
        document_id: str,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_cancel: Optional[Callable[[str], None]] = None,
    ) -> DocumentProcessResponse:
        """Run remaining ingestion stages for an owned document with concurrency and idempotency guards."""
        normalized_id = _validate_document_id(document_id)
        lock = _get_document_lock(normalized_id)
        if not lock.acquire(blocking=False):
            raise AppError(
                code="DOCUMENT_ALREADY_PROCESSING",
                message=f"Document '{normalized_id}' is already being processed.",
                status_code=status.HTTP_409_CONFLICT,
            )

        completed_successfully = False
        begin_processing(normalized_id)
        try:
            if cancel_check is not None and cancel_check():
                raise UploadCancelledError()

            record = self._document_repository.get_by_id(normalized_id)
            if record is None:
                raise AppError(
                    code="DOCUMENT_NOT_FOUND",
                    message=f"Document '{normalized_id}' was not found.",
                    status_code=status.HTTP_404_NOT_FOUND,
                )

            current_status = record.processing_status
            if current_status == "indexed":
                raise AppError(
                    code="DOCUMENT_ALREADY_INDEXED",
                    message=f"Document '{normalized_id}' is already indexed.",
                    status_code=status.HTTP_409_CONFLICT,
                )
            if current_status in _IN_PROGRESS_STATUSES:
                raise AppError(
                    code="DOCUMENT_ALREADY_PROCESSING",
                    message=f"Document '{normalized_id}' is already being processed ({current_status}).",
                    status_code=status.HTTP_409_CONFLICT,
                )

            start_idx = _START_INDEX_BY_STATUS.get(current_status, 0)
            stages_to_run = _STAGE_ORDER[start_idx:]
            executed: List[str] = []

            for stage in stages_to_run:
                if cancel_check is not None and cancel_check():
                    raise UploadCancelledError()

                self._document_repository.update_status(
                    normalized_id, _STAGE_ACTIVE_STATUS[stage]
                )
                try:
                    if stage == "extract":
                        self._extraction_service.extract_document(normalized_id)
                    elif stage == "chunk":
                        self._chunking_service.chunk_document(normalized_id)
                    elif stage == "embed":
                        self._embedding_service.embed_document(
                            normalized_id, cancel_check=cancel_check
                        )
                    elif stage == "index":
                        self._vector_index_service.index_document(
                            normalized_id, cancel_check=cancel_check
                        )
                    executed.append(stage)
                except UploadCancelledError:
                    raise
                except AppError as exc:
                    self._safe_mark_failed(normalized_id, stage)
                    raise exc
                except Exception as exc:
                    self._safe_mark_failed(normalized_id, stage)
                    logger.exception(
                        "Unexpected ingestion failure at stage '%s' for document '%s'",
                        stage,
                        normalized_id,
                    )
                    raise AppError(
                        code="INGESTION_FAILED",
                        message=f"Document processing failed during {stage}.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    ) from exc

            if cancel_check is not None and cancel_check():
                raise UploadCancelledError()

            updated = self._document_repository.get_by_id(normalized_id)
            assert updated is not None
            completed_successfully = True
            return DocumentProcessResponse(
                message="Document processed and indexed successfully.",
                document=DocumentResponse.from_metadata(updated),
                stages_executed=executed,
            )
        except UploadCancelledError:
            if on_cancel is not None:
                on_cancel(normalized_id)
            raise
        finally:
            finish_processing(normalized_id, completed=completed_successfully)
            lock.release()

    def _safe_mark_failed(self, document_id: str, stage: str) -> None:
        try:
            self._document_repository.update_status(
                document_id, _STAGE_FAILED_STATUS[stage]
            )
        except Exception:
            logger.exception(
                "Failed to persist '%s' failure status for document '%s'",
                stage,
                document_id,
            )

    def reprocess_document(self, document_id: str) -> DocumentProcessResponse:
        """Safely regenerate chunks, embeddings, and Qdrant index for an existing document."""
        normalized_id = _validate_document_id(document_id)
        lock = _get_document_lock(normalized_id)
        if not lock.acquire(blocking=False):
            raise AppError(
                code="DOCUMENT_ALREADY_PROCESSING",
                message=f"Document '{normalized_id}' is already being processed.",
                status_code=status.HTTP_409_CONFLICT,
            )
        try:
            record = self._document_repository.get_by_id(normalized_id)
            if record is None:
                raise AppError(
                    code="DOCUMENT_NOT_FOUND",
                    message=f"Document '{normalized_id}' was not found.",
                    status_code=status.HTTP_404_NOT_FOUND,
                )
            if record.processing_status in _IN_PROGRESS_STATUSES:
                raise AppError(
                    code="DOCUMENT_ALREADY_PROCESSING",
                    message=f"Document '{normalized_id}' is already being processed ({record.processing_status}).",
                    status_code=status.HTTP_409_CONFLICT,
                )

            stages = ("extract", "chunk", "embed", "index")
            executed: List[str] = []
            for stage in stages:
                self._document_repository.update_status(
                    normalized_id, _STAGE_ACTIVE_STATUS[stage]
                )
                try:
                    if stage == "extract":
                        self._extraction_service.extract_document(normalized_id)
                    elif stage == "chunk":
                        self._chunking_service.chunk_document(normalized_id)
                    elif stage == "embed":
                        self._embedding_service.embed_document(normalized_id)
                    elif stage == "index":
                        self._vector_index_service.index_document(normalized_id)
                    executed.append(stage)
                except AppError:
                    self._safe_mark_failed(normalized_id, stage)
                    raise
                except Exception as exc:
                    self._safe_mark_failed(normalized_id, stage)
                    logger.exception(
                        "Unexpected reprocessing failure at stage '%s' for document '%s'",
                        stage,
                        normalized_id,
                    )
                    raise AppError(
                        code="REPROCESSING_FAILED",
                        message=f"Document reprocessing failed during {stage}.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    ) from exc

            updated = self._document_repository.get_by_id(normalized_id)
            assert updated is not None
            return DocumentProcessResponse(
                message="Document reprocessed with structure-aware chunking successfully.",
                document=DocumentResponse.from_metadata(updated),
                stages_executed=executed,
            )
        finally:
            lock.release()
