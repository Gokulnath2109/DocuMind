"""Application service coordinating Qdrant vector indexing and lifecycle."""

import uuid
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from fastapi import status
from qdrant_client.models import PointStruct

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.upload_cancellation import UploadCancelledError, try_mark_completed
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.embedding_repository import EmbeddingRepository
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.embedding import EmbeddingRecord
from app.schemas.vector_index import (
    DocumentIndexDeleteResponse,
    DocumentIndexResponse,
    DocumentIndexStatusResponse,
)


def _validate_document_id(document_id: str) -> str:
    try:
        return str(uuid.UUID(document_id))
    except ValueError as exc:
        raise AppError(
            code="INVALID_DOCUMENT_ID",
            message="Invalid document ID format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


class VectorIndexService:
    """Indexes persisted chunk embeddings into Qdrant and manages document vectors."""

    def __init__(
        self,
        settings: Settings,
        document_repository: DocumentRepository,
        chunk_repository: ChunkRepository,
        embedding_repository: EmbeddingRepository,
        qdrant_repository: QdrantVectorRepository,
    ) -> None:
        self._settings = settings
        self._document_repository = document_repository
        self._chunk_repository = chunk_repository
        self._embedding_repository = embedding_repository
        self._qdrant_repository = qdrant_repository

    def index_document(
        self,
        document_id: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> DocumentIndexResponse:
        """Upsert a document's persisted embeddings and chunk payloads into Qdrant."""
        if cancel_check is not None and cancel_check():
            raise UploadCancelledError()
        normalized_id = _validate_document_id(document_id)
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        chunking_result = self._chunk_repository.get_by_document_id(normalized_id)
        if chunking_result is None or not chunking_result.chunks:
            raise AppError(
                code="CHUNKS_NOT_FOUND",
                message=f"No chunks found for document '{normalized_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        embedding_set = self._embedding_repository.get_by_document_id(normalized_id)
        if embedding_set is None or not embedding_set.embeddings:
            raise AppError(
                code="EMBEDDINGS_NOT_FOUND",
                message=(
                    f"No embeddings found for document '{normalized_id}'. "
                    "Generate embeddings before indexing into Qdrant."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
            )

        emb_by_chunk: Dict[str, EmbeddingRecord] = {
            emb.chunk_id: emb for emb in embedding_set.embeddings
        }
        if len(emb_by_chunk) != len(chunking_result.chunks):
            raise AppError(
                code="EMBEDDINGS_STALE",
                message=(
                    "Document chunks and embeddings are out of sync. "
                    "Re-generate embeddings before indexing."
                ),
                status_code=status.HTTP_409_CONFLICT,
            )

        points: List[PointStruct] = []
        for chunk in chunking_result.chunks:
            emb = emb_by_chunk.get(chunk.chunk_id)
            if emb is None:
                raise AppError(
                    code="EMBEDDINGS_STALE",
                    message=(
                        "Document chunks and embeddings are out of sync. "
                        "Re-generate embeddings before indexing."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                )
            if len(emb.vector) != self._settings.qdrant_vector_size:
                raise AppError(
                    code="INVALID_EMBEDDING_DIMENSIONS",
                    message=(
                        f"Expected {self._settings.qdrant_vector_size}-D vector, "
                        f"got {len(emb.vector)}."
                    ),
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            payload_data = {
                "document_id": normalized_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "content_type": chunk.content_type,
                "source_metadata": chunk.source_metadata,
                "model_name": emb.model_name,
                "dimensions": emb.dimensions,
            }
            if record.owner_id is not None:
                payload_data["owner_id"] = record.owner_id

            points.append(
                PointStruct(
                    id=point_id_for_chunk(chunk.chunk_id),
                    vector=emb.vector,
                    payload=payload_data,
                )
            )

        if cancel_check is not None and cancel_check():
            raise UploadCancelledError()

        indexed_count, stale_removed = self._qdrant_repository.upsert_document_points(
            normalized_id, points
        )

        if (cancel_check is not None and cancel_check()) or not try_mark_completed(
            normalized_id
        ):
            try:
                self._qdrant_repository.delete_document_points(normalized_id)
            except Exception:
                pass
            raise UploadCancelledError()

        self._document_repository.update_status(normalized_id, "indexed")

        return DocumentIndexResponse(
            document_id=normalized_id,
            collection_name=self._settings.qdrant_collection_name,
            vector_size=self._settings.qdrant_vector_size,
            distance="Cosine",
            indexed_points=indexed_count,
            stale_points_removed=stale_removed,
            index_status="completed",
            indexed_at=datetime.now(timezone.utc),
        )

    def get_index_status(self, document_id: str) -> DocumentIndexStatusResponse:
        """Return Qdrant indexing status and point summaries for a document."""
        normalized_id = _validate_document_id(document_id)
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        points = self._qdrant_repository.get_document_points(normalized_id)
        return DocumentIndexStatusResponse(
            document_id=normalized_id,
            collection_name=self._settings.qdrant_collection_name,
            is_indexed=len(points) > 0,
            point_count=len(points),
            points=points,
        )

    def delete_index(self, document_id: str) -> DocumentIndexDeleteResponse:
        """Remove all Qdrant points belonging to a document."""
        normalized_id = _validate_document_id(document_id)
        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        deleted_count = self._qdrant_repository.delete_document_points(normalized_id)

        if record.processing_status == "indexed":
            if self._embedding_repository.get_by_document_id(normalized_id) is not None:
                self._document_repository.update_status(normalized_id, "embedded")
            elif self._chunk_repository.get_by_document_id(normalized_id) is not None:
                self._document_repository.update_status(normalized_id, "chunked")

        return DocumentIndexDeleteResponse(
            document_id=normalized_id,
            collection_name=self._settings.qdrant_collection_name,
            deleted_points=deleted_count,
            message="Document vectors removed from Qdrant."
            if deleted_count > 0
            else "No indexed vectors found for document.",
        )
