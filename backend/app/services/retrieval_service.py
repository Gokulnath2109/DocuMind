"""Read-only semantic retrieval service using BGE query embeddings and Qdrant."""

import math
import uuid
from typing import Optional

from fastapi import status

from app.core.boilerplate import is_boilerplate_chunk, query_targets_boilerplate
from app.core.config import Settings
from app.core.context_selector import select_context_chunks
from app.core.deduplicator import deduplicate_chunks
from app.core.exceptions import AppError
from app.core.keyword_search import (
    extract_query_terms,
    reciprocal_rank_fusion,
    score_bm25,
    tokenize_keywords,
)
from app.core.timing import get_current_timer
from app.repositories.qdrant_repository import QdrantVectorRepository
from app.schemas.retrieval import (
    RetrievalFilters,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    RetrievedChunk,
)
from app.services.embedding_service import EmbeddingService
from app.services.reranker_service import BaseReranker, CrossEncoderReranker

_ALLOWED_CONTENT_TYPES = {"text", "table", "mixed"}
_ALLOWED_SEARCH_MODES = {"semantic", "keyword", "hybrid"}


class RetrievalService:
    """Orchestrates query embedding generation and Qdrant similarity search."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        qdrant_repository: QdrantVectorRepository,
        reranker: BaseReranker | None = None,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._qdrant_repository = qdrant_repository
        self._reranker: BaseReranker = reranker or CrossEncoderReranker(settings)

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

    def _validate_search_mode(self, search_mode: Optional[str]) -> str:
        effective = (
            self._settings.default_search_mode
            if search_mode is None
            else search_mode.strip().lower()
        )
        if effective not in _ALLOWED_SEARCH_MODES:
            raise AppError(
                code="INVALID_SEARCH_MODE",
                message=(
                    f"search_mode must be one of: "
                    f"{', '.join(sorted(_ALLOWED_SEARCH_MODES))}."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return effective

    def _run_semantic_search(
        self,
        query: str,
        limit: int,
        min_score: Optional[float],
        filters: Optional[RetrievalFilters],
        owner_id: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        timer = get_current_timer()
        if timer is not None:
            with timer.measure("query_embedding_ms"):
                query_embedding = self._embedding_service.embed_query(query)
        else:
            query_embedding = self._embedding_service.embed_query(query)
        if len(query_embedding.vector) != self._settings.qdrant_vector_size:
            raise AppError(
                code="INVALID_QUERY_VECTOR",
                message=(
                    f"Query vector dimension {len(query_embedding.vector)} does not match "
                    f"Qdrant collection dimension {self._settings.qdrant_vector_size}."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        if timer is not None:
            with timer.measure("semantic_retrieval_ms"):
                return self._qdrant_repository.search_points(
                    query_vector=query_embedding.vector,
                    top_k=limit,
                    min_score=min_score,
                    filters=filters,
                    owner_id=owner_id,
                )
        return self._qdrant_repository.search_points(
            query_vector=query_embedding.vector,
            top_k=limit,
            min_score=min_score,
            filters=filters,
            owner_id=owner_id,
        )

    def _run_keyword_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[RetrievalFilters],
        owner_id: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        query_tokens = tokenize_keywords(query)
        original_terms = extract_query_terms(query)
        candidate_limit = max(top_k, self._settings.hybrid_max_keyword_candidates)
        candidates = self._qdrant_repository.scroll_keyword_candidates(
            query_terms=original_terms or query_tokens,
            limit=candidate_limit,
            filters=filters,
            owner_id=owner_id,
        )
        if not candidates:
            return []

        bm25_scores = score_bm25(
            query_tokens,
            [(c.chunk_id, c.content) for c in candidates],
        )
        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            kw_score = bm25_scores.get(chunk.chunk_id)
            if kw_score is not None and kw_score > 0.0:
                scored.append(
                    chunk.model_copy(
                        update={
                            "keyword_score": round(kw_score, 6),
                            "retrieval_sources": ["keyword"],
                        }
                    )
                )

        scored.sort(key=lambda c: (c.keyword_score or 0.0, -c.chunk_index), reverse=True)
        return scored[:top_k]

    def search(
        self,
        request: RetrievalSearchRequest,
        owner_id: Optional[str] = None,
    ) -> RetrievalSearchResponse:
        """Execute read-only semantic, keyword, or hybrid search against Qdrant."""
        cleaned_query = (request.query or "").strip()
        if not cleaned_query:
            raise AppError(
                code="INVALID_QUERY",
                message="Query text must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        effective_top_k = self._validate_top_k(request.top_k)
        effective_min_score = self._validate_min_score(request.min_score)
        effective_mode = self._validate_search_mode(request.search_mode)
        normalized_filters = self._validate_filters(request.filters)

        use_dedup = (
            self._settings.deduplicate_enabled_default
            if request.deduplicate is None
            else request.deduplicate
        )
        use_rerank = (
            self._settings.reranker_enabled_default
            if request.rerank is None
            else request.rerank
        )
        use_context = (
            self._settings.context_selection_enabled_default
            if request.select_context is None
            else request.select_context
        )

        # Fetch extra candidates so boilerplate exclusion, dedup, and reranking have fallback candidates.
        fetch_k = (
            min(self._settings.max_top_k, max(effective_top_k * 4, 20))
            if (use_dedup or use_rerank or not query_targets_boilerplate(cleaned_query))
            else effective_top_k
        )

        timer = get_current_timer()
        if effective_mode == "semantic":
            results = self._run_semantic_search(
                query=cleaned_query,
                limit=fetch_k,
                min_score=effective_min_score,
                filters=normalized_filters,
                owner_id=owner_id,
            )
        elif effective_mode == "keyword":
            if timer is not None:
                with timer.measure("keyword_retrieval_ms"):
                    results = self._run_keyword_search(
                        query=cleaned_query,
                        top_k=fetch_k,
                        filters=normalized_filters,
                        owner_id=owner_id,
                    )
            else:
                results = self._run_keyword_search(
                    query=cleaned_query,
                    top_k=fetch_k,
                    filters=normalized_filters,
                    owner_id=owner_id,
                )
        else:
            candidate_k = min(
                self._settings.max_top_k,
                fetch_k * self._settings.hybrid_candidate_multiplier,
            )
            semantic_results = self._run_semantic_search(
                query=cleaned_query,
                limit=candidate_k,
                min_score=effective_min_score,
                filters=normalized_filters,
                owner_id=owner_id,
            )
            if timer is not None:
                with timer.measure("keyword_retrieval_ms"):
                    keyword_results = self._run_keyword_search(
                        query=cleaned_query,
                        top_k=candidate_k,
                        filters=normalized_filters,
                        owner_id=owner_id,
                    )
                with timer.measure("hybrid_fusion_ms"):
                    results = reciprocal_rank_fusion(
                        semantic_results=semantic_results,
                        keyword_results=keyword_results,
                        top_k=fetch_k,
                        rrf_k=self._settings.rrf_k,
                        semantic_weight=self._settings.hybrid_semantic_weight,
                        keyword_weight=self._settings.hybrid_keyword_weight,
                    )
            else:
                keyword_results = self._run_keyword_search(
                    query=cleaned_query,
                    top_k=candidate_k,
                    filters=normalized_filters,
                    owner_id=owner_id,
                )
                results = reciprocal_rank_fusion(
                    semantic_results=semantic_results,
                    keyword_results=keyword_results,
                    top_k=fetch_k,
                    rrf_k=self._settings.rrf_k,
                    semantic_weight=self._settings.hybrid_semantic_weight,
                    keyword_weight=self._settings.hybrid_keyword_weight,
                )

        duplicates_removed = 0
        if use_dedup and results:
            if timer is not None:
                with timer.measure("deduplication_ms"):
                    results, duplicates_removed = deduplicate_chunks(
                        results,
                        near_duplicate_threshold=self._settings.near_duplicate_threshold,
                    )
            else:
                results, duplicates_removed = deduplicate_chunks(
                    results,
                    near_duplicate_threshold=self._settings.near_duplicate_threshold,
                )

        # Step 2: Exclude structural boilerplate (title, copyright, TOC, index, generic preface)
        # unless the user explicitly queries front-matter/preface/TOC details.
        exclude_boilerplate = not query_targets_boilerplate(cleaned_query)
        if exclude_boilerplate and results:
            results = [
                chunk
                for chunk in results
                if not is_boilerplate_chunk(chunk.content, chunk.source_metadata)
            ]

        # Step 3: Rerank remaining non-boilerplate candidates and apply adaptive relevance filtering.
        if use_rerank and results:
            if timer is not None:
                with timer.measure("reranking_ms"):
                    results = self._reranker.rerank(
                        query=cleaned_query,
                        chunks=results,
                        top_n=None,
                    )
            else:
                results = self._reranker.rerank(
                    query=cleaned_query,
                    chunks=results,
                    top_n=None,
                )

            results = self._filter_relevant_reranked(results)
            results = results[:effective_top_k]
        else:
            results = self._filter_relevant_unreranked(
                results,
                search_mode=effective_mode,
                min_score=effective_min_score,
            )
            results = results[:effective_top_k]

        # Enforce explicit document_id isolation invariant across all retrieval stages.
        if normalized_filters and normalized_filters.document_id:
            target_doc_id = normalized_filters.document_id
            results = [c for c in results if c.document_id == target_doc_id]

        # When preserve_document_order is enabled with context selection, include immediate
        # next-chunk neighbor of the top hit if budget allows (for concepts split across pages).
        if (
            use_context
            and request.preserve_document_order
            and results
            and hasattr(self._qdrant_repository, "get_chunks_by_indices")
        ):
            top_hit = results[0]
            existing_ids = {c.chunk_id for c in results}
            neighbor_indices = [
                idx for idx in (top_hit.chunk_index - 1, top_hit.chunk_index + 1) if idx >= 1
            ]
            neighbors = self._qdrant_repository.get_chunks_by_indices(
                top_hit.document_id,
                neighbor_indices,
                owner_id=owner_id,
            )
            for nb in neighbors:
                if nb.chunk_id not in existing_ids and (
                    not exclude_boilerplate
                    or not is_boilerplate_chunk(nb.content, nb.source_metadata)
                ):
                    results.append(nb)
                    existing_ids.add(nb.chunk_id)

        total_tokens: Optional[int] = None
        if use_context:
            max_tok = (
                request.max_context_tokens
                if request.max_context_tokens is not None
                else self._settings.max_context_tokens
            )
            max_chr = (
                request.max_context_chars
                if request.max_context_chars is not None
                else self._settings.max_context_chars
            )
            if max_tok <= 0 or max_chr <= 0:
                raise AppError(
                    code="INVALID_CONTEXT_BUDGET",
                    message="max_context_tokens and max_context_chars must be > 0.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
            if timer is not None:
                with timer.measure("context_selection_ms"):
                    results, total_tokens = select_context_chunks(
                        results,
                        max_chunks=min(effective_top_k, self._settings.max_context_chunks),
                        max_tokens=max_tok,
                        max_chars=max_chr,
                        preserve_document_order=request.preserve_document_order,
                    )
            else:
                results, total_tokens = select_context_chunks(
                    results,
                    max_chunks=min(effective_top_k, self._settings.max_context_chunks),
                    max_tokens=max_tok,
                    max_chars=max_chr,
                    preserve_document_order=request.preserve_document_order,
                )

        return RetrievalSearchResponse(
            query=cleaned_query,
            top_k=effective_top_k,
            min_score=effective_min_score,
            search_mode=effective_mode,
            deduplicated=use_dedup,
            reranked=use_rerank,
            context_selected=use_context,
            duplicates_removed=duplicates_removed,
            total_tokens=total_tokens,
            filters=normalized_filters,
            total_results=len(results),
            results=results,
            status="completed",
        )

    @staticmethod
    def _filter_relevant_reranked(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep only genuinely relevant reranked candidates without forcing a fixed count."""
        if not chunks:
            return []
        scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
        if not scores:
            return chunks

        top_r = max(scores)
        # All candidates strongly rejected by CrossEncoder -> return empty for safe refusal.
        if top_r <= -3.5:
            return []

        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            r_score = chunk.rerank_score
            if r_score is None:
                continue
            if top_r > 0.0:
                if r_score > 0.0:
                    kept.append(chunk)
                elif r_score != 0.0 and r_score >= -1.5 and (top_r - r_score) <= 5.0:
                    kept.append(chunk)
            elif top_r == 0.0:
                if r_score >= 0.0:
                    kept.append(chunk)
            else:
                if r_score > -3.5 and (top_r - r_score) <= 3.0:
                    kept.append(chunk)
        return kept

    @staticmethod
    def _filter_relevant_unreranked(
        chunks: list[RetrievedChunk],
        search_mode: str,
        min_score: Optional[float],
    ) -> list[RetrievedChunk]:
        """Drop zero-relevance candidates in unreranked semantic/hybrid modes."""
        if not chunks:
            return []
        if search_mode == "semantic" and min_score is None:
            top_s = max(c.similarity_score for c in chunks)
            if top_s > 0.0:
                return [c for c in chunks if c.similarity_score > 0.0]
            return chunks
        if search_mode == "hybrid":
            return [
                c
                for c in chunks
                if c.similarity_score > 0.0
                or (c.keyword_score is not None and c.keyword_score > 0.0)
            ]
        return chunks

