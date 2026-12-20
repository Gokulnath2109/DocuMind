"""Embedding generation service using BAAI/bge-small-en-v1.5."""

import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.upload_cancellation import UploadCancelledError
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.embedding_repository import EmbeddingRepository
from app.schemas.embedding import (
    DocumentEmbeddingsResponse,
    DocumentEmbeddingSet,
    EmbedDocumentResponse,
    EmbeddingMetadataItem,
    EmbeddingRecord,
    QueryEmbeddingResponse,
)

_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
# Serializes CPU-bound model.encode() within a single backend process to prevent thread contention.
_EMBEDDING_INFERENCE_LOCK = threading.RLock()


def get_cached_embedding_model(model_name: str, device: str) -> Any:
    """Thread-safe lazy loader and cache for SentenceTransformer models."""
    cache_key = (model_name, device)
    model = _MODEL_CACHE.get(cache_key)
    if model is not None:
        return model

    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(cache_key)
        if model is not None:
            return model
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise AppError(
                code="MODEL_LOAD_ERROR",
                message=f"Failed to load embedding model '{model_name}'.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        _MODEL_CACHE[cache_key] = model
        return model


def _validate_uuid(value: str, code: str, label: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise AppError(
            code=code,
            message=f"Invalid {label} format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def _to_float_list(raw_vector: Any) -> List[float]:
    if hasattr(raw_vector, "tolist"):
        raw_vector = raw_vector.tolist()
    if not isinstance(raw_vector, (list, tuple)):
        raise AppError(
            code="INVALID_EMBEDDING_STRUCTURE",
            message="Generated embedding is not a valid vector sequence.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    result: List[float] = []
    for item in raw_vector:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise AppError(
                code="INVALID_EMBEDDING_STRUCTURE",
                message="Generated embedding contains non-numeric values.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        val = float(item)
        if not math.isfinite(val):
            raise AppError(
                code="NON_FINITE_EMBEDDING",
                message="Generated embedding contains NaN or infinite values.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        result.append(val)
    return result


class EmbeddingService:
    """Generates and persists validated 384-D BGE embeddings for chunks and queries."""

    def __init__(
        self,
        settings: Settings,
        document_repository: DocumentRepository,
        chunk_repository: ChunkRepository,
        embedding_repository: EmbeddingRepository,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._document_repository = document_repository
        self._chunk_repository = chunk_repository
        self._embedding_repository = embedding_repository
        self._model_loader = model_loader or get_cached_embedding_model

    def _load_model(self) -> Any:
        return self._model_loader(
            self._settings.embedding_model_name,
            self._settings.embedding_device,
        )

    def _validate_vector(self, raw_vector: Any) -> List[float]:
        vector = _to_float_list(raw_vector)
        expected_dim = self._settings.embedding_dimensions
        if len(vector) != expected_dim:
            raise AppError(
                code="INVALID_EMBEDDING_DIMENSIONS",
                message=(
                    f"Expected {expected_dim}-dimensional embedding, "
                    f"got {len(vector)}."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return vector

    def _encode_texts(self, model: Any, texts: Sequence[str]) -> List[List[float]]:
        try:
            with _EMBEDDING_INFERENCE_LOCK:
                raw_vectors = model.encode(
                    list(texts),
                    batch_size=self._settings.embedding_batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                code="EMBEDDING_GENERATION_ERROR",
                message="Embedding generation failed while encoding text.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if hasattr(raw_vectors, "tolist") and not isinstance(raw_vectors, list):
            raw_vectors = raw_vectors.tolist()

        if not isinstance(raw_vectors, (list, tuple)) or len(raw_vectors) != len(texts):
            raise AppError(
                code="INVALID_EMBEDDING_STRUCTURE",
                message="Embedding output count does not match input text count.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return [self._validate_vector(vec) for vec in raw_vectors]

    def embed_document(
        self,
        document_id: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> EmbedDocumentResponse:
        """Generate and atomically persist embeddings for all chunks of a document."""
        if cancel_check is not None and cancel_check():
            raise UploadCancelledError()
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
                message=(
                    f"No chunks found for document '{normalized_id}'. "
                    "Chunk the document before generating embeddings."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
            )

        chunks = chunking_result.chunks
        if not chunks or any(not c.content or not c.content.strip() for c in chunks):
            raise AppError(
                code="EMPTY_CHUNKS",
                message="Document contains empty or invalid chunks that cannot be embedded.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        model = self._load_model()
        batch_size = self._settings.embedding_batch_size
        now = datetime.now(timezone.utc)
        records: List[EmbeddingRecord] = []

        # Process all batches into memory first under the process-wide inference lock;
        # never persist partial results on failure.
        with _EMBEDDING_INFERENCE_LOCK:
            for start in range(0, len(chunks), batch_size):
                if cancel_check is not None and cancel_check():
                    raise UploadCancelledError()
                batch_chunks = chunks[start : start + batch_size]
                batch_texts = [c.content for c in batch_chunks]
                vectors = self._encode_texts(model, batch_texts)

                for chunk, vector in zip(batch_chunks, vectors):
                    records.append(
                        EmbeddingRecord(
                            chunk_id=chunk.chunk_id,
                            document_id=normalized_id,
                            chunk_index=chunk.chunk_index,
                            model_name=self._settings.embedding_model_name,
                            dimensions=self._settings.embedding_dimensions,
                            vector=vector,
                            content_type=chunk.content_type,
                            source_metadata=chunk.source_metadata,
                            created_at=now,
                        )
                    )

        embedding_set = DocumentEmbeddingSet(
            document_id=normalized_id,
            model_name=self._settings.embedding_model_name,
            dimensions=self._settings.embedding_dimensions,
            embedding_status="completed",
            embedded_at=now,
            total_chunks=len(records),
            embeddings=records,
        )

        saved = self._embedding_repository.save(embedding_set)
        self._document_repository.update_status(normalized_id, "embedded")

        return EmbedDocumentResponse(
            document_id=saved.document_id,
            model_name=saved.model_name,
            dimensions=saved.dimensions,
            total_chunks=saved.total_chunks,
            embedding_status=saved.embedding_status,
            embedded_at=saved.embedded_at,
        )

    def embed_query(self, query: str) -> QueryEmbeddingResponse:
        """Generate a validated 384-D query embedding using the BGE query instruction."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise AppError(
                code="INVALID_QUERY",
                message="Query text must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        prefixed_query = f"{self._settings.bge_query_instruction}{cleaned_query}"
        model = self._load_model()
        vectors = self._encode_texts(model, [prefixed_query])

        return QueryEmbeddingResponse(
            query=cleaned_query,
            model_name=self._settings.embedding_model_name,
            dimensions=self._settings.embedding_dimensions,
            vector=vectors[0],
        )

    def get_document_embeddings(
        self,
        document_id: str,
        offset: int = 0,
        limit: int = 50,
        include_vectors: bool = False,
    ) -> DocumentEmbeddingsResponse:
        """Retrieve persisted embeddings for a document with optional pagination."""
        normalized_id = _validate_uuid(document_id, "INVALID_DOCUMENT_ID", "document ID")
        if offset < 0 or limit < 1 or limit > 500:
            raise AppError(
                code="INVALID_PAGINATION",
                message="offset must be >= 0 and limit must be between 1 and 500.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        record = self._document_repository.get_by_id(normalized_id)
        if record is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message=f"Document '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        embedding_set = self._embedding_repository.get_by_document_id(normalized_id)
        if embedding_set is None:
            raise AppError(
                code="EMBEDDINGS_NOT_FOUND",
                message=f"No embeddings found for document '{normalized_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        sliced = embedding_set.embeddings[offset : offset + limit]
        items = (
            sliced
            if include_vectors
            else [EmbeddingMetadataItem.from_record(r) for r in sliced]
        )

        return DocumentEmbeddingsResponse(
            document_id=embedding_set.document_id,
            model_name=embedding_set.model_name,
            dimensions=embedding_set.dimensions,
            embedding_status=embedding_set.embedding_status,
            embedded_at=embedding_set.embedded_at,
            total_chunks=embedding_set.total_chunks,
            offset=offset,
            limit=limit,
            include_vectors=include_vectors,
            embeddings=items,
        )

    def get_chunk_embedding(self, chunk_id: str) -> EmbeddingRecord:
        """Retrieve a single persisted embedding record by chunk ID (scoped by document ownership)."""
        normalized_chunk_id = _validate_uuid(chunk_id, "INVALID_CHUNK_ID", "chunk ID")
        record = self._embedding_repository.get_by_chunk_id(normalized_chunk_id)
        if record is None or self._document_repository.get_by_id(record.document_id) is None:
            raise AppError(
                code="EMBEDDING_NOT_FOUND",
                message=f"Embedding for chunk '{normalized_chunk_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return record
