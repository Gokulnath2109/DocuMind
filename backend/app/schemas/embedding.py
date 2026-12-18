"""Pydantic schemas for document and query embedding generation."""

from datetime import datetime
from typing import Any, Dict, List, Union

from pydantic import BaseModel, Field


class EmbeddingRecord(BaseModel):
    """Persisted embedding record associating a vector with its source chunk."""

    chunk_id: str
    document_id: str
    chunk_index: int
    model_name: str
    dimensions: int
    vector: List[float]
    content_type: str = "text"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EmbeddingMetadataItem(BaseModel):
    """Metadata-only embedding record (omits the 384-D vector for lighter responses)."""

    chunk_id: str
    document_id: str
    chunk_index: int
    model_name: str
    dimensions: int
    content_type: str = "text"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    @classmethod
    def from_record(cls, record: EmbeddingRecord) -> "EmbeddingMetadataItem":
        """Create a metadata-only projection from an EmbeddingRecord."""
        return cls(
            chunk_id=record.chunk_id,
            document_id=record.document_id,
            chunk_index=record.chunk_index,
            model_name=record.model_name,
            dimensions=record.dimensions,
            content_type=record.content_type,
            source_metadata=record.source_metadata,
            created_at=record.created_at,
        )


class DocumentEmbeddingSet(BaseModel):
    """Persisted per-document embedding collection."""

    document_id: str
    model_name: str
    dimensions: int
    embedding_status: str = "completed"
    embedded_at: datetime
    total_chunks: int
    embeddings: List[EmbeddingRecord]


class EmbedDocumentResponse(BaseModel):
    """Summary returned after generating embeddings for a document."""

    document_id: str
    model_name: str
    dimensions: int
    total_chunks: int
    embedding_status: str = "completed"
    embedded_at: datetime


class DocumentEmbeddingsResponse(BaseModel):
    """Paginated response for retrieving a document's persisted embeddings."""

    document_id: str
    model_name: str
    dimensions: int
    embedding_status: str
    embedded_at: datetime
    total_chunks: int
    offset: int
    limit: int
    include_vectors: bool
    embeddings: List[Union[EmbeddingRecord, EmbeddingMetadataItem]]


class QueryEmbeddingRequest(BaseModel):
    """Request payload for generating a query embedding."""

    query: str


class QueryEmbeddingResponse(BaseModel):
    """Response payload containing a validated query embedding vector."""

    query: str
    model_name: str
    dimensions: int
    vector: List[float]
