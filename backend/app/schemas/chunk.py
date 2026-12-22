"""Pydantic schemas for document chunking and chunk persistence."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChunkSourceReference(BaseModel):
    """Reference to an extraction section that contributed to a chunk."""

    section_index: int
    source: Dict[str, Any]


class ChunkingConfig(BaseModel):
    """Validated chunking parameters used to generate chunks."""

    chunk_size: int
    chunk_overlap: int
    size_unit: str = "tokens_approx"
    strategy: str = "structure_aware"
    min_chunk_tokens: int = 80
    target_chunk_tokens: Optional[int] = None
    include_heading_context: bool = True


class ChunkConfigRequest(BaseModel):
    """Optional request body for customizing chunking parameters."""

    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    strategy: Optional[str] = None
    min_chunk_tokens: Optional[int] = None
    include_heading_context: Optional[bool] = None


class ChunkRecord(BaseModel):
    """A single cleaned, metadata-enriched chunk ready for downstream indexing."""

    chunk_id: str
    document_id: str
    owner_id: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    chunk_index: int
    content: str
    raw_content: Optional[str] = None
    token_count: int
    content_type: str = "text"  # "text" | "table" | "mixed"
    chunking_strategy: str = "structure_aware"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    contributing_sections: List[ChunkSourceReference] = Field(default_factory=list)
    created_at: datetime


class ChunkingSummary(BaseModel):
    """Summary metrics for a document's chunking output."""

    chunking_strategy: str = "structure_aware"
    total_chunks: int = 0
    avg_token_count: float = 0.0
    min_token_count: int = 0
    max_token_count: int = 0
    tiny_chunk_count: int = 0
    oversized_chunk_count: int = 0
    semantic_groups: Dict[str, int] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class ChunkingResult(BaseModel):
    """Persisted and API-returned chunking output for a document."""

    document_id: str
    filename: str
    file_type: str
    chunking_status: str = "completed"
    chunked_at: datetime
    config: ChunkingConfig
    total_chunks: int
    chunks: List[ChunkRecord]
    summary: Optional[ChunkingSummary] = None
