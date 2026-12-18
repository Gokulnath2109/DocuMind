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


class RetrievalSearchRequest(BaseModel):
    """Request payload for semantic similarity search."""

    query: str
    top_k: Optional[int] = None
    min_score: Optional[float] = None
    filters: Optional[RetrievalFilters] = None


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with its Qdrant cosine similarity score."""

    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    similarity_score: float
    content_type: str = "text"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalSearchResponse(BaseModel):
    """Structured semantic search response with query metadata and ranked results."""

    query: str
    top_k: int
    min_score: Optional[float] = None
    filters: Optional[RetrievalFilters] = None
    total_results: int
    results: List[RetrievedChunk] = Field(default_factory=list)
    status: str = "completed"

