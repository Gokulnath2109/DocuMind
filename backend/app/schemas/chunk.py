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


class ChunkConfigRequest(BaseModel):
    """Optional request body for customizing chunking parameters."""

    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


class ChunkRecord(BaseModel):
    """A single cleaned, metadata-enriched chunk ready for downstream indexing."""

    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    token_count: int
    content_type: str = "text"  # "text" | "table" | "mixed"
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    contributing_sections: List[ChunkSourceReference] = Field(default_factory=list)
    created_at: datetime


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
