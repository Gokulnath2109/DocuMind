"""Read-only semantic retrieval service using BGE query embeddings and Qdrant."""

import math
import uuid
from typing import Optional

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.repositories.qdrant_repository import QdrantVectorRepository
from app.schemas.retrieval import (
    RetrievalFilters,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
)
from app.services.embedding_service import EmbeddingService

_ALLOWED_CONTENT_TYPES = {"text", "table", "mixed"}


class RetrievalService:
    """Orchestrates query embedding generation and Qdrant similarity search."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        qdrant_repository: QdrantVectorRepository,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._qdrant_repository = qdrant_repository

    def _validate_top_k(self, top_k: Optional[int]) -> int:
        effective = self._settings.default_top_k if top_k is None else top_k
        if effective < 1 or effective > self._settings.max_top_k:
            raise AppError(
                code="INVALID_TOP_K",
                message=f"top_k must be between 1 and {self._settings.max_top_k}.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return effective

    def _validate_min_score(self, min_score: Optional[float]) -> Optional[float]:
        effective = self._settings.default_min_score if min_score is None else min_score
        if effective is None:
            return None
        if not math.isfinite(effective) or effective < -1.0 or effective > 1.0:
            raise AppError(
                code="INVALID_MIN_SCORE",
                message="min_score must be a finite cosine similarity between -1.0 and 1.0.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return float(effective)

    @staticmethod
    def _validate_filters(filters: Optional[RetrievalFilters]) -> Optional[RetrievalFilters]:
        if filters is None:
            return None

        doc_id = filters.document_id
        if doc_id is not None:
            try:
                doc_id = str(uuid.UUID(doc_id))
            except ValueError as exc:
                raise AppError(
                    code="INVALID_DOCUMENT_ID",
                    message="Invalid document_id in filters.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                ) from exc

        content_type = filters.content_type
        if content_type is not None:
            normalized_ct = content_type.strip().lower()
            if normalized_ct not in _ALLOWED_CONTENT_TYPES:
                raise AppError(
                    code="INVALID_FILTER",
                    message=f"content_type must be one of: {', '.join(sorted(_ALLOWED_CONTENT_TYPES))}.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
            content_type = normalized_ct

        if filters.page_number is not None and filters.page_number < 1:
            raise AppError(
                code="INVALID_FILTER",
                message="page_number filter must be >= 1.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if filters.slide_number is not None and filters.slide_number < 1:
            raise AppError(
                code="INVALID_FILTER",
                message="slide_number filter must be >= 1.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        sheet_name = filters.sheet_name
        if sheet_name is not None:
            sheet_name = sheet_name.strip()
            if not sheet_name:
                raise AppError(
                    code="INVALID_FILTER",
                    message="sheet_name filter must not be empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )

        normalized = RetrievalFilters(
            document_id=doc_id,
            content_type=content_type,
            page_number=filters.page_number,
            slide_number=filters.slide_number,
            sheet_name=sheet_name,
        )
        if not any(
            v is not None
            for v in (
                normalized.document_id,
                normalized.content_type,
                normalized.page_number,
                normalized.slide_number,
                normalized.sheet_name,
            )
        ):
            return None
        return normalized

    def search(self, request: RetrievalSearchRequest) -> RetrievalSearchResponse:
        """Execute read-only semantic similarity search against Qdrant."""
        cleaned_query = (request.query or "").strip()
        if not cleaned_query:
            raise AppError(
                code="INVALID_QUERY",
                message="Query text must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        effective_top_k = self._validate_top_k(request.top_k)
        effective_min_score = self._validate_min_score(request.min_score)
        normalized_filters = self._validate_filters(request.filters)

        query_embedding = self._embedding_service.embed_query(cleaned_query)
        if len(query_embedding.vector) != self._settings.qdrant_vector_size:
            raise AppError(
                code="INVALID_QUERY_VECTOR",
                message=(
                    f"Query vector dimension {len(query_embedding.vector)} does not match "
                    f"Qdrant collection dimension {self._settings.qdrant_vector_size}."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        results = self._qdrant_repository.search_points(
            query_vector=query_embedding.vector,
            top_k=effective_top_k,
            min_score=effective_min_score,
            filters=normalized_filters,
        )

        return RetrievalSearchResponse(
            query=cleaned_query,
            top_k=effective_top_k,
            min_score=effective_min_score,
            filters=normalized_filters,
            total_results=len(results),
            results=results,
            status="completed",
        )

