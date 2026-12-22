"""Pydantic schemas for semantic retrieval requests and responses."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RetrievalFilters(BaseModel):
    """Optional metadata filters applied inside Qdrant search (combined with AND)."""

    document_id: Optional[str] = None
    content_type: Optional[str] = None
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    chapter: Optional[str] = None
    chapter_number: Optional[str] = None
    section: Optional[str] = None
    section_number: Optional[str] = None
    subsection: Optional[str] = None
    subsection_number: Optional[str] = None
    semantic_content_type: Optional[str] = None
    structure_type: Optional[str] = None


class RetrievalSearchRequest(BaseModel):
    """Request payload for semantic, keyword, or hybrid retrieval."""

    query: str
    top_k: Optional[int] = None
    min_score: Optional[float] = None
    search_mode: Optional[str] = None
    deduplicate: Optional[bool] = None
    rerank: Optional[bool] = None
    select_context: Optional[bool] = None
    metadata_aware: Optional[bool] = None
    max_context_tokens: Optional[int] = None
    max_context_chars: Optional[int] = None
    preserve_document_order: bool = False
    filters: Optional[RetrievalFilters] = None


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with similarity, keyword, fused, and rerank scores."""

    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    similarity_score: float
    keyword_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    metadata_score: Optional[float] = None
    matched_metadata: Optional[Dict[str, Any]] = None
    retrieval_sources: Optional[List[str]] = None
    content_type: str = "text"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalSearchResponse(BaseModel):
    """Structured retrieval response with query metadata and ranked results."""

    query: str
    top_k: int
    min_score: Optional[float] = None
    search_mode: str = "semantic"
    deduplicated: bool = False
    reranked: bool = False
    context_selected: bool = False
    metadata_aware: bool = False
    duplicates_removed: int = 0
    total_tokens: Optional[int] = None
    filters: Optional[RetrievalFilters] = None
    metadata_constraints: Optional[Dict[str, Any]] = None
    total_results: int
    results: List[RetrievedChunk] = Field(default_factory=list)
    status: str = "completed"

