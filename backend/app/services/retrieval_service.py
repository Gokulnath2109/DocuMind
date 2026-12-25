"""Read-only semantic retrieval service using BGE query embeddings and Qdrant."""

import math
import re
import threading
import uuid
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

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
from app.core.metadata_retrieval import (
    apply_metadata_reranking,
    is_equation_definition,
    is_method_block,
    slice_chunk_to_exact_page,
)
from app.core.query_understanding import (
    DocumentResolutionResult,
    QueryMetadataIntent,
    extract_compound_subqueries,
    extract_qualified_identifiers,
    parse_query_intent,
    resolve_document_reference,
)
from app.core.timing import get_current_timer
from app.repositories.document_repository import DocumentRepository
from app.repositories.extraction_repository import ExtractionRepository
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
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

_PAGE_MAP_CACHE: Dict[Tuple[str, str], Tuple[int, Dict[int, str], Set[str]]] = {}
_PAGE_MAP_CACHE_LOCK = threading.Lock()
_PAGE_MAP_CACHE_MAX_ENTRIES = 16


class RetrievalService:
    """Orchestrates query embedding generation and Qdrant similarity search."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        qdrant_repository: QdrantVectorRepository,
        reranker: BaseReranker | None = None,
        document_repository: DocumentRepository | None = None,
        intelligence_repository: JsonDocumentIntelligenceRepository | None = None,
        extraction_repository: ExtractionRepository | None = None,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._qdrant_repository = qdrant_repository
        self._reranker: BaseReranker = reranker or CrossEncoderReranker(settings)
        self._document_repository = document_repository
        self._intelligence_repository = intelligence_repository
        self._extraction_repository = extraction_repository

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

        def _clean_opt(val: Optional[str]) -> Optional[str]:
            if val is None:
                return None
            stripped = val.strip()
            return stripped or None

        normalized = RetrievalFilters(
            document_id=doc_id,
            content_type=content_type,
            page_number=filters.page_number,
            slide_number=filters.slide_number,
            sheet_name=sheet_name,
            chapter=_clean_opt(filters.chapter),
            chapter_number=_clean_opt(filters.chapter_number),
            section=_clean_opt(filters.section),
            section_number=_clean_opt(filters.section_number),
            subsection=_clean_opt(filters.subsection),
            subsection_number=_clean_opt(filters.subsection_number),
            semantic_content_type=_clean_opt(filters.semantic_content_type),
            structure_type=_clean_opt(filters.structure_type),
        )
        if not any(
            v is not None
            for v in (
                normalized.document_id,
                normalized.content_type,
                normalized.page_number,
                normalized.slide_number,
                normalized.sheet_name,
                normalized.chapter,
                normalized.chapter_number,
                normalized.section,
                normalized.section_number,
                normalized.subsection,
                normalized.subsection_number,
                normalized.semantic_content_type,
                normalized.structure_type,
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
        use_metadata_aware = (
            self._settings.metadata_aware_retrieval_default
            if request.metadata_aware is None
            else request.metadata_aware
        )

        intent: Optional[QueryMetadataIntent] = None
        doc_resolution: Optional[DocumentResolutionResult] = None
        effective_filters = normalized_filters
        parsed_filter_applied = False
        parsed_filter_fallback = False

        if use_metadata_aware:
            intent = parse_query_intent(cleaned_query, normalized_filters)
            if (
                (normalized_filters is None or normalized_filters.document_id is None)
                and self._document_repository is not None
            ):
                owned_docs = self._document_repository.list_all()
                titles: dict[str, str] = {}
                if self._intelligence_repository is not None:
                    get_title = getattr(
                        self._intelligence_repository, "get_title_by_document_id", None
                    )
                    for d in owned_docs:
                        if callable(get_title):
                            title = get_title(d.document_id)
                            if title:
                                titles[d.document_id] = title
                        else:
                            sdoc = self._intelligence_repository.get_by_document_id(d.document_id)
                            if sdoc and sdoc.document_title:
                                titles[d.document_id] = sdoc.document_title
                doc_resolution = resolve_document_reference(
                    cleaned_query,
                    owned_docs,
                    owner_id=owner_id,
                    title_by_doc_id=titles,
                )
                if doc_resolution.status in {"unmatched", "ambiguous"}:
                    transparency = intent.to_transparency_dict()
                    cand_set = set(doc_resolution.candidate_ids)
                    candidate_docs = [
                        {"document_id": d.document_id, "filename": d.original_filename}
                        for d in owned_docs
                        if d.document_id in cand_set
                    ]
                    transparency["document_resolution"] = {
                        "status": doc_resolution.status,
                        "requested_reference": doc_resolution.requested_reference,
                        "candidate_ids": doc_resolution.candidate_ids,
                        "candidates": candidate_docs,
                    }
                    transparency["no_matching_content"] = True
                    return RetrievalSearchResponse(
                        query=cleaned_query,
                        top_k=effective_top_k,
                        min_score=effective_min_score,
                        search_mode=effective_mode,
                        deduplicated=use_dedup,
                        reranked=use_rerank,
                        context_selected=use_context,
                        metadata_aware=True,
                        duplicates_removed=0,
                        total_tokens=0 if use_context else None,
                        filters=normalized_filters,
                        metadata_constraints=transparency,
                        total_results=0,
                        results=[],
                        status="completed",
                    )
                if doc_resolution.status == "resolved" and doc_resolution.document_id:
                    base = effective_filters.model_copy() if effective_filters else RetrievalFilters()
                    base.document_id = doc_resolution.document_id
                    effective_filters = base
                    parsed_filter_applied = True

            if intent.has_parsed_hard_constraints:
                base = effective_filters.model_copy() if effective_filters else RetrievalFilters()
                if base.chapter_number is None and base.chapter is None and intent.explicit_chapter_number:
                    base.chapter_number = intent.explicit_chapter_number
                    parsed_filter_applied = True
                if base.section_number is None and base.section is None and intent.explicit_section_number:
                    base.section_number = intent.explicit_section_number
                    parsed_filter_applied = True
                if base.subsection_number is None and base.subsection is None and intent.explicit_subsection_number:
                    base.subsection_number = intent.explicit_subsection_number
                    parsed_filter_applied = True
                if base.page_number is None and intent.explicit_page_number:
                    base.page_number = intent.explicit_page_number
                    parsed_filter_applied = True
                if parsed_filter_applied:
                    effective_filters = base

        # Fetch extra candidates so boilerplate exclusion, dedup, and reranking have fallback candidates.
        fetch_k = (
            min(self._settings.max_top_k, max(effective_top_k * 4, 20))
            if (use_dedup or use_rerank or not query_targets_boilerplate(cleaned_query))
            else effective_top_k
        )

        def _execute_mode(
            active_filters: Optional[RetrievalFilters],
            query_override: Optional[str] = None,
            limit_override: Optional[int] = None,
        ) -> list[RetrievedChunk]:
            q_text = query_override or cleaned_query
            lim = limit_override or fetch_k
            timer = get_current_timer()
            if effective_mode == "semantic":
                return self._run_semantic_search(
                    query=q_text,
                    limit=lim,
                    min_score=effective_min_score,
                    filters=active_filters,
                    owner_id=owner_id,
                )
            if effective_mode == "keyword":
                if timer is not None:
                    with timer.measure("keyword_retrieval_ms"):
                        return self._run_keyword_search(
                            query=q_text,
                            top_k=lim,
                            filters=active_filters,
                            owner_id=owner_id,
                        )
                return self._run_keyword_search(
                    query=q_text,
                    top_k=lim,
                    filters=active_filters,
                    owner_id=owner_id,
                )

            candidate_k = min(
                self._settings.max_top_k,
                lim * self._settings.hybrid_candidate_multiplier,
            )
            semantic_results = self._run_semantic_search(
                query=q_text,
                limit=candidate_k,
                min_score=effective_min_score,
                filters=active_filters,
                owner_id=owner_id,
            )
            if timer is not None:
                with timer.measure("keyword_retrieval_ms"):
                    keyword_results = self._run_keyword_search(
                        query=q_text,
                        top_k=candidate_k,
                        filters=active_filters,
                        owner_id=owner_id,
                    )
                with timer.measure("hybrid_fusion_ms"):
                    return reciprocal_rank_fusion(
                        semantic_results=semantic_results,
                        keyword_results=keyword_results,
                        top_k=lim,
                        rrf_k=self._settings.rrf_k,
                        semantic_weight=self._settings.hybrid_semantic_weight,
                        keyword_weight=self._settings.hybrid_keyword_weight,
                    )
            keyword_results = self._run_keyword_search(
                query=q_text,
                top_k=candidate_k,
                filters=active_filters,
                owner_id=owner_id,
            )
            return reciprocal_rank_fusion(
                semantic_results=semantic_results,
                keyword_results=keyword_results,
                top_k=lim,
                rrf_k=self._settings.rrf_k,
                semantic_weight=self._settings.hybrid_semantic_weight,
                keyword_weight=self._settings.hybrid_keyword_weight,
            )

        has_structural_scope = bool(
            effective_filters
            and any(
                v is not None
                for v in (
                    effective_filters.chapter,
                    effective_filters.chapter_number,
                    effective_filters.section,
                    effective_filters.section_number,
                    effective_filters.subsection,
                    effective_filters.subsection_number,
                    effective_filters.page_number,
                )
            )
        )
        qualified_ids = (
            [
                (qual, num)
                for qual, num in extract_qualified_identifiers(cleaned_query)
                if qual not in ("section", "subsection")
            ]
            if use_metadata_aware
            else []
        )
        sub_queries = (
            extract_compound_subqueries(cleaned_query)
            if (use_metadata_aware and not has_structural_scope)
            else []
        )
        chunk_subquery_map: dict[str, str] = {}
        if len(sub_queries) >= 2:
            per_sub_lim = max(effective_top_k * 2, (fetch_k + len(sub_queries) - 1) // len(sub_queries))
            sub_lists = [
                _execute_mode(effective_filters, query_override=sq, limit_override=per_sub_lim)
                for sq in sub_queries
            ]
            merged: list[RetrievedChunk] = []
            seen_ids: set[str] = set()

            # Reserve strongest exact-identifier matches first so broad topic sub-queries
            # cannot crowd out requested equation or method chunks before reranking.
            if qualified_ids:
                for qual, num in qualified_ids:
                    matched_for_id: list[tuple[str, RetrievedChunk]] = []
                    for sq, lst in zip(sub_queries, sub_lists):
                        for ch in lst:
                            if self._chunk_matches_qualified_id(ch, qual, num):
                                matched_for_id.append((sq, ch))
                    if not matched_for_id:
                        kw_hits = self._run_keyword_search(
                            query=num,
                            top_k=5,
                            filters=effective_filters,
                            owner_id=owner_id,
                        )
                        for ch in kw_hits:
                            if self._chunk_matches_qualified_id(ch, qual, num):
                                matched_for_id.append((cleaned_query, ch))
                    added_for_id = 0
                    for sq, ch in matched_for_id:
                        if ch.chunk_id not in seen_ids:
                            seen_ids.add(ch.chunk_id)
                            chunk_subquery_map[ch.chunk_id] = sq
                            merged.append(ch)
                            added_for_id += 1
                            if added_for_id >= 2:
                                break

            max_len = max((len(lst) for lst in sub_lists), default=0)
            for idx in range(max_len):
                for sq, lst in zip(sub_queries, sub_lists):
                    if idx < len(lst):
                        ch = lst[idx]
                        if ch.chunk_id not in seen_ids:
                            seen_ids.add(ch.chunk_id)
                            chunk_subquery_map[ch.chunk_id] = sq
                            merged.append(ch)
                        if len(merged) >= fetch_k:
                            break
                if len(merged) >= fetch_k:
                    break
            results = merged
        else:
            results = _execute_mode(effective_filters)
        # Explicit structural constraints are hard constraints: never silently fall back
        # to unrestricted retrieval when matching chunks do not exist.
        no_matching_content = bool(not results and (parsed_filter_applied or effective_filters is not None))
        timer = get_current_timer()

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
            pre_rerank_ranks = {c.chunk_id: idx for idx, c in enumerate(results, start=1)}
            rerank_with_queries = (
                getattr(self._reranker, "rerank_with_queries", None)
                if len(sub_queries) >= 2
                else None
            )

            def _do_rerank() -> list[RetrievedChunk]:
                if callable(rerank_with_queries):
                    pairs = [
                        (chunk_subquery_map.get(c.chunk_id, cleaned_query), c)
                        for c in results
                    ]
                    return rerank_with_queries(pairs, top_n=None)
                return self._reranker.rerank(
                    query=cleaned_query,
                    chunks=results,
                    top_n=None,
                )

            if timer is not None:
                with timer.measure("reranking_ms"):
                    results = _do_rerank()
            else:
                results = _do_rerank()

            has_structural_constraint = bool(
                effective_filters
                and any(
                    v is not None
                    for v in (
                        effective_filters.chapter,
                        effective_filters.chapter_number,
                        effective_filters.section,
                        effective_filters.section_number,
                        effective_filters.subsection,
                        effective_filters.subsection_number,
                        effective_filters.page_number,
                    )
                )
            )
            protected_chunk_ids = {
                c.chunk_id
                for c in results
                if qualified_ids
                and (
                    c.similarity_score > 0.0
                    or (c.keyword_score is not None and c.keyword_score > 0.0)
                )
                and any(
                    self._chunk_matches_qualified_id(c, qual, num)
                    for qual, num in qualified_ids
                )
            }
            results = self._filter_relevant_reranked(
                results,
                has_structural_constraint=has_structural_constraint,
                protected_chunk_ids=protected_chunk_ids,
            )
            results = self._blend_rerank_with_prior(results, pre_rerank_ranks)
            if use_metadata_aware and intent is not None and results:
                results = apply_metadata_reranking(results, cleaned_query, intent)
                results = self._filter_unrelated_method_sections(results, qualified_ids)
            if (
                effective_filters
                and (effective_filters.chapter_number or effective_filters.chapter)
                and not (effective_filters.section_number or effective_filters.section)
                and len(results) > 1
            ):
                results = self._diversify_sections(results)
            if len(qualified_ids) >= 2 and len(results) > 1:
                context_cap = min(
                    max(effective_top_k, self._settings.max_context_chunks) + 2,
                    self._settings.max_top_k,
                )
                results = self._prioritize_identifier_coverage(
                    results, qualified_ids, context_cap
                )
            elif len(sub_queries) >= 2 and len(results) > 1:
                results = self._balance_subquery_results(
                    results, chunk_subquery_map, sub_queries, effective_top_k
                )
            else:
                results = results[:effective_top_k]
        else:
            results = self._filter_relevant_unreranked(
                results,
                search_mode=effective_mode,
                min_score=effective_min_score,
            )
            if use_metadata_aware and intent is not None and results:
                results = apply_metadata_reranking(results, cleaned_query, intent, max_bonus=0.08)
            if len(qualified_ids) >= 2 and len(results) > 1:
                context_cap = min(
                    max(effective_top_k, self._settings.max_context_chunks) + 2,
                    self._settings.max_top_k,
                )
                results = self._prioritize_identifier_coverage(
                    results, qualified_ids, context_cap
                )
            elif len(sub_queries) >= 2 and len(results) > 1:
                results = self._balance_subquery_results(
                    results, chunk_subquery_map, sub_queries, effective_top_k
                )
            else:
                results = results[:effective_top_k]

        # Enforce explicit document_id and structural constraints across all retrieval stages.
        results = self._enforce_structural_constraints(results, effective_filters)

        # When a specific qualified identifier (e.g. Method 10.3, Figure 10.3, Table 2.1)
        # is requested inside a scoped document and no retrieved chunk matches it,
        # do not return unrelated chunks as substitutes.
        missing_qualified_id: Optional[str] = None
        if (
            effective_filters is not None
            and effective_filters.document_id is not None
            and len(qualified_ids) == 1
        ):
            qual, num = qualified_ids[0]
            if qual in ("method", "algorithm", "figure", "table", "equation") and not any(
                self._chunk_matches_qualified_id(c, qual, num) for c in results
            ):
                results = []
                no_matching_content = True
                missing_qualified_id = (
                    f"Equation ({num})" if qual == "equation" else f"{qual.title()} {num}"
                )

        if (
            effective_filters is not None
            and effective_filters.page_number is not None
            and self._extraction_repository is not None
            and results
        ):
            target_page = effective_filters.page_number
            ext_cache: dict[str, tuple[dict[int, str], set[str]]] = {}
            sliced_results: list[RetrievedChunk] = []
            for ch in results:
                pages = (ch.source_metadata or {}).get("page_numbers") or []
                if len(pages) <= 1 and (
                    (ch.source_metadata or {}).get("page_number") == target_page
                    or target_page in pages
                ):
                    sliced_results.append(ch)
                    continue
                cached_ext = ext_cache.get(ch.document_id)
                if cached_ext is None:
                    file_fn = getattr(self._extraction_repository, "_file_for_document", None) or getattr(
                        self._extraction_repository, "_file_for", None
                    )
                    ext_path = file_fn(ch.document_id) if callable(file_fn) else None
                    mtime_ns: Optional[int] = None
                    if isinstance(ext_path, Path):
                        try:
                            mtime_ns = ext_path.stat().st_mtime_ns
                        except OSError:
                            mtime_ns = None
                    if mtime_ns is not None:
                        cache_key = (str(ext_path), ch.document_id)
                        with _PAGE_MAP_CACHE_LOCK:
                            hit = _PAGE_MAP_CACHE.get(cache_key)
                            if hit is not None and hit[0] == mtime_ns:
                                cached_ext = (hit[1], hit[2])
                    if cached_ext is None:
                        ext = self._extraction_repository.get_by_document_id(ch.document_id)
                        pages_map: dict[int, str] = {}
                        line_pages: dict[str, set[int]] = {}
                        if ext is not None:
                            for sec in ext.sections:
                                pno = sec.source.page_number
                                if isinstance(pno, int):
                                    pages_map[pno] = (
                                        f"{pages_map[pno]}\n{sec.content}"
                                        if pno in pages_map
                                        else sec.content
                                    )
                                    for raw_ln in sec.content.splitlines():
                                        norm_ln = " ".join(raw_ln.lower().split())
                                        if norm_ln:
                                            line_pages.setdefault(norm_ln, set()).add(pno)
                        repeated = {ln for ln, pset in line_pages.items() if len(pset) >= 2}
                        cached_ext = (pages_map, repeated)
                        if mtime_ns is not None:
                            cache_key = (str(ext_path), ch.document_id)
                            with _PAGE_MAP_CACHE_LOCK:
                                if len(_PAGE_MAP_CACHE) >= _PAGE_MAP_CACHE_MAX_ENTRIES:
                                    _PAGE_MAP_CACHE.pop(next(iter(_PAGE_MAP_CACHE)))
                                _PAGE_MAP_CACHE[cache_key] = (mtime_ns, pages_map, repeated)
                    ext_cache[ch.document_id] = cached_ext
                pages_map, repeated = cached_ext
                page_txt = pages_map.get(target_page, "")
                sliced = slice_chunk_to_exact_page(ch, target_page, page_txt, repeated_lines=repeated)
                if sliced is not None:
                    sliced_results.append(sliced)
            results = sliced_results

        # When preserve_document_order is enabled with context selection, include immediate
        # neighbors of the top hit (and forward continuation if under top_k) so multi-page
        # algorithms/derivations are not truncated prematurely.
        if (
            use_context
            and request.preserve_document_order
            and results
            and hasattr(self._qdrant_repository, "get_chunks_by_indices")
        ):
            top_hit = results[0]
            existing_ids = {c.chunk_id for c in results}
            same_doc_indices = sorted(
                c.chunk_index for c in results if c.document_id == top_hit.document_id
            )
            max_same_doc_idx = same_doc_indices[-1] if same_doc_indices else top_hit.chunk_index
            neighbor_indices_set = {
                idx for idx in (top_hit.chunk_index - 1, top_hit.chunk_index + 1) if idx >= 1
            }
            if len(results) < effective_top_k:
                neighbor_indices_set.add(max_same_doc_idx + 1)
                if len(results) + 1 < effective_top_k:
                    neighbor_indices_set.add(max_same_doc_idx + 2)
            neighbor_indices = sorted(neighbor_indices_set)
            neighbors = self._qdrant_repository.get_chunks_by_indices(
                top_hit.document_id,
                neighbor_indices,
                owner_id=owner_id,
            )
            top_ch = top_hit.source_metadata.get("chapter")
            top_sec = top_hit.source_metadata.get("section")
            for nb in neighbors:
                nb_ch = nb.source_metadata.get("chapter")
                nb_sec = nb.source_metadata.get("section")
                same_hierarchy = (
                    (top_ch is None or nb_ch is None or nb_ch == top_ch)
                    and (top_sec is None or nb_sec is None or nb_sec == top_sec)
                )
                if (
                    nb.chunk_id not in existing_ids
                    and same_hierarchy
                    and (
                        not exclude_boilerplate
                        or not is_boilerplate_chunk(nb.content, nb.source_metadata)
                    )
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
            max_ctx_chunks = min(effective_top_k, self._settings.max_context_chunks)
            if len(qualified_ids) >= 2:
                max_ctx_chunks = max(max_ctx_chunks, min(len(results), self._settings.max_context_chunks + 2))
            if timer is not None:
                with timer.measure("context_selection_ms"):
                    results, total_tokens = select_context_chunks(
                        results,
                        max_chunks=max_ctx_chunks,
                        max_tokens=max_tok,
                        max_chars=max_chr,
                        preserve_document_order=request.preserve_document_order,
                    )
            else:
                results, total_tokens = select_context_chunks(
                    results,
                    max_chunks=max_ctx_chunks,
                    max_tokens=max_tok,
                    max_chars=max_chr,
                    preserve_document_order=request.preserve_document_order,
                )

        results = self._enforce_structural_constraints(results, effective_filters)

        if (
            effective_filters is not None
            and effective_filters.page_number is not None
            and self._extraction_repository is not None
            and results
        ):
            target_page = effective_filters.page_number
            ext_cache: dict[str, tuple[dict[int, str], set[str]]] = {}
            sliced_results: list[RetrievedChunk] = []
            for ch in results:
                pages = (ch.source_metadata or {}).get("page_numbers") or []
                if len(pages) <= 1 and (
                    (ch.source_metadata or {}).get("page_number") == target_page
                    or target_page in pages
                ):
                    sliced_results.append(ch)
                    continue
                cached_ext = ext_cache.get(ch.document_id)
                if cached_ext is None:
                    file_fn = getattr(self._extraction_repository, "_file_for_document", None) or getattr(
                        self._extraction_repository, "_file_for", None
                    )
                    ext_path = file_fn(ch.document_id) if callable(file_fn) else None
                    mtime_ns: Optional[int] = None
                    if isinstance(ext_path, Path):
                        try:
                            mtime_ns = ext_path.stat().st_mtime_ns
                        except OSError:
                            mtime_ns = None
                    if mtime_ns is not None:
                        cache_key = (str(ext_path), ch.document_id)
                        with _PAGE_MAP_CACHE_LOCK:
                            hit = _PAGE_MAP_CACHE.get(cache_key)
                            if hit is not None and hit[0] == mtime_ns:
                                cached_ext = (hit[1], hit[2])
                    if cached_ext is None:
                        ext = self._extraction_repository.get_by_document_id(ch.document_id)
                        pages_map: dict[int, str] = {}
                        line_pages: dict[str, set[int]] = {}
                        if ext is not None:
                            for sec in ext.sections:
                                pno = sec.source.page_number
                                if isinstance(pno, int):
                                    pages_map[pno] = (
                                        f"{pages_map[pno]}\n{sec.content}"
                                        if pno in pages_map
                                        else sec.content
                                    )
                                    for raw_ln in sec.content.splitlines():
                                        norm_ln = " ".join(raw_ln.lower().split())
                                        if norm_ln:
                                            line_pages.setdefault(norm_ln, set()).add(pno)
                        repeated = {ln for ln, pset in line_pages.items() if len(pset) >= 2}
                        cached_ext = (pages_map, repeated)
                        if mtime_ns is not None:
                            cache_key = (str(ext_path), ch.document_id)
                            with _PAGE_MAP_CACHE_LOCK:
                                if len(_PAGE_MAP_CACHE) >= _PAGE_MAP_CACHE_MAX_ENTRIES:
                                    _PAGE_MAP_CACHE.pop(next(iter(_PAGE_MAP_CACHE)))
                                _PAGE_MAP_CACHE[cache_key] = (mtime_ns, pages_map, repeated)
                    ext_cache[ch.document_id] = cached_ext
                pages_map, repeated = cached_ext
                page_txt = pages_map.get(target_page, "")
                sliced = slice_chunk_to_exact_page(ch, target_page, page_txt, repeated_lines=repeated)
                if sliced is not None:
                    sliced_results.append(sliced)
            results = sliced_results

        transparency = intent.to_transparency_dict() if intent is not None else None
        if transparency is not None:
            transparency["parsed_filter_applied"] = parsed_filter_applied
            transparency["parsed_filter_fallback"] = parsed_filter_fallback
            transparency["no_matching_content"] = bool(not results and (parsed_filter_applied or effective_filters is not None))
            if missing_qualified_id is not None:
                transparency["missing_qualified_identifier"] = missing_qualified_id
            if doc_resolution is not None and doc_resolution.status != "none":
                transparency["document_resolution"] = {
                    "status": doc_resolution.status,
                    "requested_reference": doc_resolution.requested_reference,
                    "document_id": doc_resolution.document_id,
                    "matched_filename": doc_resolution.matched_filename,
                }

        return RetrievalSearchResponse(
            query=cleaned_query,
            top_k=effective_top_k,
            min_score=effective_min_score,
            search_mode=effective_mode,
            deduplicated=use_dedup,
            reranked=use_rerank,
            context_selected=use_context,
            metadata_aware=use_metadata_aware,
            duplicates_removed=duplicates_removed,
            total_tokens=total_tokens,
            filters=normalized_filters,
            metadata_constraints=transparency,
            total_results=len(results),
            results=results,
            status="completed",
        )

    @staticmethod
    def _enforce_structural_constraints(
        chunks: list[RetrievedChunk],
        filters: Optional[RetrievalFilters],
    ) -> list[RetrievedChunk]:
        """Verify every returned chunk satisfies active hard document and structural filters."""
        if not chunks or filters is None:
            return chunks
        out: list[RetrievedChunk] = []
        for c in chunks:
            meta = c.source_metadata or {}
            if filters.document_id and c.document_id != filters.document_id:
                continue
            if filters.chapter and str(meta.get("chapter") or "") != filters.chapter:
                continue
            if filters.chapter_number and str(meta.get("chapter_number") or "") != filters.chapter_number:
                continue
            if filters.section and str(meta.get("section") or "") != filters.section:
                continue
            if filters.section_number and str(meta.get("section_number") or "") != filters.section_number:
                continue
            if filters.subsection and str(meta.get("subsection") or "") != filters.subsection:
                continue
            if filters.subsection_number and str(meta.get("subsection_number") or "") != filters.subsection_number:
                continue
            if filters.page_number is not None:
                p_num = meta.get("page_number")
                p_nums = meta.get("page_numbers") or []
                if p_num != filters.page_number and filters.page_number not in p_nums:
                    continue
            if filters.semantic_content_type and meta.get("content_type") != filters.semantic_content_type:
                continue
            if filters.structure_type and meta.get("structure_type") != filters.structure_type:
                continue
            out.append(c)
        return out

    @staticmethod
    def _chunk_matches_qualified_id(
        chunk: RetrievedChunk,
        qual: Optional[str],
        num: str,
    ) -> bool:
        content = chunk.content or ""
        if not content:
            return False
        if qual == "method":
            return bool(
                re.search(rf"\bmethod\s+{re.escape(num)}(?!\d)", content, re.IGNORECASE)
            )
        if qual == "algorithm":
            return bool(
                re.search(rf"\balgorithm\s+{re.escape(num)}(?!\d)", content, re.IGNORECASE)
            )
        if qual == "figure":
            return bool(
                re.search(rf"\b(?:figure|fig\.?)\s+{re.escape(num)}(?!\d)", content, re.IGNORECASE)
            )
        if qual == "table":
            return bool(
                re.search(rf"\b(?:table|tbl\.?)\s+{re.escape(num)}(?!\d)", content, re.IGNORECASE)
            )
        suffix_opt = "" if num[-1].isalpha() else "(?:[a-z])?"
        end_bound = r"(?![\da-z])" if num[-1].isalpha() else r"(?!\d)"
        return bool(
            re.search(rf"(?<![\d.]){re.escape(num)}{suffix_opt}{end_bound}", content, re.IGNORECASE)
        )

    @staticmethod
    def _filter_unrelated_method_sections(
        chunks: list[RetrievedChunk],
        qualified_ids: list[tuple[Optional[str], str]],
    ) -> list[RetrievedChunk]:
        """When a qualified method/algorithm block is found, exclude other-section bare-number collisions."""
        method_items = [(qual, num) for qual, num in qualified_ids if qual in ("method", "algorithm")]
        if len(method_items) != 1 or len(qualified_ids) != 1 or len(chunks) <= 1:
            return chunks

        target_qual, target_num = method_items[0]
        block_sections = {
            str((c.source_metadata or {}).get("section_number") or "")
            for c in chunks
            if is_method_block(c.content, target_num, qualifier=target_qual)
        }
        block_sections.discard("")
        if not block_sections:
            return chunks

        filtered = [
            c
            for c in chunks
            if RetrievalService._chunk_matches_qualified_id(c, target_qual, target_num)
            or str((c.source_metadata or {}).get("section_number") or "") in block_sections
        ]
        return filtered if filtered else chunks

    @staticmethod
    def _prioritize_identifier_coverage(
        chunks: list[RetrievedChunk],
        qualified_ids: list[tuple[Optional[str], str]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Ensure each requested equation/method identifier gets its best definition/block chunk first."""
        if len(chunks) <= 1 or not qualified_ids:
            return chunks[:top_k]

        selected: list[RetrievedChunk] = []
        selected_ids: set[str] = set()
        covered_parts: set[tuple[str, str]] = set()

        for qual, num in qualified_ids:
            part_re = re.compile(rf"(?<![\d.]){re.escape(num)}([a-z])?(?!\d)", re.IGNORECASE)
            matching = [
                ch for ch in chunks
                if RetrievalService._chunk_matches_qualified_id(ch, qual, num)
            ]
            if not matching:
                continue

            # Rank definition chunks / method blocks ahead of prose back-references
            if qual in ("method", "algorithm"):
                matching.sort(key=lambda ch: (0 if is_method_block(ch.content, num, qualifier=qual) else 1))
            elif qual in ("equation", None):
                matching.sort(key=lambda ch: (0 if is_equation_definition(ch.content, num) else 1))

            best_is_def = (
                is_method_block(matching[0].content, num, qualifier=qual)
                if qual in ("method", "algorithm")
                else is_equation_definition(matching[0].content, num)
            )

            for ch in matching:
                parts = {
                    (num, (m.group(1) or "").lower())
                    for m in part_re.finditer(ch.content or "")
                }
                new_parts = parts - covered_parts
                if ch.chunk_id in selected_ids:
                    covered_parts |= parts
                    continue
                already_def_covered = any(
                    (
                        is_method_block(s.content, num, qualifier=qual)
                        if qual in ("method", "algorithm")
                        else is_equation_definition(s.content, num)
                    )
                    for s in selected
                    if RetrievalService._chunk_matches_qualified_id(s, qual, num)
                )
                already_any_covered = any(
                    RetrievalService._chunk_matches_qualified_id(s, qual, num)
                    for s in selected
                )
                need_def = best_is_def and not already_def_covered
                if not already_any_covered or need_def or any(p[1] for p in new_parts):
                    selected.append(ch)
                    selected_ids.add(ch.chunk_id)
                    covered_parts |= parts
                    if len(selected) >= top_k:
                        break
            if len(selected) >= top_k:
                break

        for ch in chunks:
            if len(selected) >= top_k:
                break
            if ch.chunk_id not in selected_ids:
                selected.append(ch)
                selected_ids.add(ch.chunk_id)
        return selected[:top_k]

    @staticmethod
    def _filter_relevant_reranked(
        chunks: list[RetrievedChunk],
        has_structural_constraint: bool = False,
        protected_chunk_ids: Optional[set[str]] = None,
    ) -> list[RetrievedChunk]:
        """Keep only genuinely relevant reranked candidates without forcing a fixed count."""
        if not chunks:
            return []
        protected = protected_chunk_ids or set()
        scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
        if not scores:
            return chunks

        top_r = max(scores)
        # All candidates strongly rejected by CrossEncoder -> return empty for safe refusal,
        # unless an explicit structural constraint or protected identifier matched with positive signal.
        if top_r <= -3.5:
            if has_structural_constraint:
                return [
                    c
                    for c in chunks
                    if c.similarity_score > 0.0
                    or (c.keyword_score is not None and c.keyword_score > 0.0)
                ]
            return [c for c in chunks if c.chunk_id in protected]

        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            r_score = chunk.rerank_score
            if r_score is None:
                continue
            if chunk.chunk_id in protected:
                kept.append(chunk)
                continue
            if top_r >= 1.0:
                # When CrossEncoder finds at least one strong positive match, reject negative-logit
                # or zero-relevance candidates rather than padding with weak chunks.
                if r_score > 0.0:
                    kept.append(chunk)
            elif top_r > 0.0:
                if has_structural_constraint and (
                    chunk.similarity_score > 0.0
                    or (chunk.keyword_score is not None and chunk.keyword_score > 0.0)
                ):
                    kept.append(chunk)
                elif r_score > 0.0:
                    kept.append(chunk)
                elif r_score != 0.0 and r_score >= -0.75:
                    kept.append(chunk)
            elif top_r == 0.0:
                if r_score >= 0.0:
                    kept.append(chunk)
            else:
                if has_structural_constraint:
                    return [
                        c
                        for c in chunks
                        if c.similarity_score > 0.0
                        or (c.keyword_score is not None and c.keyword_score > 0.0)
                    ]
                if r_score > -3.5 and (top_r - r_score) <= 3.0:
                    kept.append(chunk)

        if not kept and has_structural_constraint:
            return [
                c
                for c in chunks
                if c.similarity_score > 0.0
                or (c.keyword_score is not None and c.keyword_score > 0.0)
            ]
        return kept

    @staticmethod
    def _balance_subquery_results(
        chunks: list[RetrievedChunk],
        chunk_subquery_map: dict[str, str],
        sub_queries: list[str],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Ensure each relevant sub-query gets top representation without forcing irrelevant docs."""
        if len(chunks) <= top_k or len(sub_queries) < 2:
            return chunks[:top_k]

        buckets: dict[str, list[RetrievedChunk]] = {sq: [] for sq in sub_queries}
        for ch in chunks:
            sq = chunk_subquery_map.get(ch.chunk_id)
            if sq in buckets:
                buckets[sq].append(ch)

        selected: list[RetrievedChunk] = []
        selected_ids: set[str] = set()
        for sq in sub_queries:
            if buckets[sq] and len(selected) < top_k:
                top_ch = buckets[sq][0]
                selected.append(top_ch)
                selected_ids.add(top_ch.chunk_id)

        for ch in chunks:
            if len(selected) >= top_k:
                break
            if ch.chunk_id not in selected_ids:
                selected.append(ch)
                selected_ids.add(ch.chunk_id)
        # Preserve strict relevance order among the selected items
        rank_by_id = {ch.chunk_id: idx for idx, ch in enumerate(chunks)}
        selected.sort(key=lambda ch: rank_by_id.get(ch.chunk_id, len(chunks)))
        return selected

    @staticmethod
    def _diversify_sections(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """For broad chapter-level queries, surface distinct sections first while preserving rank order."""
        first_per_section: list[RetrievedChunk] = []
        remainder: list[RetrievedChunk] = []
        seen_sections: set[str] = set()
        for c in chunks:
            sec = str((c.source_metadata or {}).get("section_number") or (c.source_metadata or {}).get("section") or "")
            if sec and sec not in seen_sections:
                seen_sections.add(sec)
                first_per_section.append(c)
            else:
                remainder.append(c)
        return first_per_section + remainder

    @staticmethod
    def _blend_rerank_with_prior(
        chunks: list[RetrievedChunk],
        pre_rerank_ranks: dict[str, int],
    ) -> list[RetrievedChunk]:
        """Blend CrossEncoder probability with pre-rerank RRF/semantic rank so top semantic hits
        with modest positive CrossEncoder scores are not displaced by tangential keyword hits."""
        if len(chunks) <= 1:
            return chunks

        def _sigmoid(x: float) -> float:
            if x >= 0:
                return 1.0 / (1.0 + math.exp(-min(x, 20.0)))
            ex = math.exp(max(x, -20.0))
            return ex / (1.0 + ex)

        total = max(len(pre_rerank_ranks), 1)
        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            r_prob = _sigmoid(chunk.rerank_score or 0.0)
            rank = pre_rerank_ranks.get(chunk.chunk_id, total)
            prior = 1.0 / (1.0 + (rank - 1) * 0.5)
            blended = 0.85 * r_prob + 0.15 * prior
            scored.append((blended, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored]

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

