"""Pydantic schemas for Qdrant vector indexing and document-level management."""

from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class IndexedPointSummary(BaseModel):
    """Metadata summary of an indexed Qdrant point (without raw 384-D vector)."""

    point_id: str
    document_id: str
    chunk_id: str
    chunk_index: int
    content: str
    content_type: str = "text"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    model_name: str
    dimensions: int


class DocumentIndexResponse(BaseModel):
    """Response returned after indexing a document's embeddings into Qdrant."""

    document_id: str
    collection_name: str
    vector_size: int
    distance: str = "Cosine"
    indexed_points: int
    stale_points_removed: int = 0
    index_status: str = "completed"
    indexed_at: datetime


class DocumentIndexStatusResponse(BaseModel):
    """Response returned when querying Qdrant indexing status for a document."""

    document_id: str
    collection_name: str
    is_indexed: bool
    point_count: int
    points: List[IndexedPointSummary] = Field(default_factory=list)


class DocumentIndexDeleteResponse(BaseModel):
    """Response returned after deleting a document's points from Qdrant."""

    document_id: str
    collection_name: str
    deleted_points: int
    message: str
