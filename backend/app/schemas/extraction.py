"""Pydantic schemas for structured document parsing and extraction results."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class SourceInfo(BaseModel):
    """Source location metadata preserved for each extracted section."""

    model_config = ConfigDict(extra="allow")

    type: str


class ExtractedSection(BaseModel):
    """A single extracted content unit paired with its source metadata."""

    section_index: int
    content: str
    source: SourceInfo


class ParsedDocument(BaseModel):
    """Normalized output produced by format-specific parsers."""

    file_type: str
    total_pages: Optional[int] = None
    total_slides: Optional[int] = None
    total_sheets: Optional[int] = None
    total_sections: int
    document_metadata: Dict[str, Any] = Field(default_factory=dict)
    sections: List[ExtractedSection]


class ExtractionResult(BaseModel):
    """Persisted and API-returned extraction result for a document."""

    document_id: str
    filename: str
    file_type: str
    extraction_status: str = "completed"
    extracted_at: datetime
    total_pages: Optional[int] = None
    total_slides: Optional[int] = None
    total_sheets: Optional[int] = None
    total_sections: int
    document_metadata: Dict[str, Any] = Field(default_factory=dict)
    sections: List[ExtractedSection]
