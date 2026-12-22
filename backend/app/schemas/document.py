"""Pydantic schemas for document upload and metadata management."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel

from app.schemas.chunk import ChunkingSummary
from app.schemas.document_intelligence import DocumentIntelligenceSummary


class DocumentMetadata(BaseModel):
    """Internal document metadata model (includes internal storage_path)."""

    document_id: str
    owner_id: Optional[str] = None
    original_filename: str
    stored_filename: str
    file_extension: str
    mime_type: str
    file_size: int
    storage_path: str
    upload_timestamp: datetime
    processing_status: str = "uploaded"


class DocumentResponse(BaseModel):
    """Public document metadata returned by API endpoints (never exposes storage_path)."""

    document_id: str
    original_filename: str
    stored_filename: str
    file_extension: str
    mime_type: str
    file_size: int
    upload_timestamp: datetime
    processing_status: str
    intelligence: Optional[DocumentIntelligenceSummary] = None
    chunking: Optional[ChunkingSummary] = None

    @classmethod
    def from_metadata(cls, metadata: DocumentMetadata) -> "DocumentResponse":
        """Map internal metadata to public response model."""
        return cls(
            document_id=metadata.document_id,
            original_filename=metadata.original_filename,
            stored_filename=metadata.stored_filename,
            file_extension=metadata.file_extension,
            mime_type=metadata.mime_type,
            file_size=metadata.file_size,
            upload_timestamp=metadata.upload_timestamp,
            processing_status=metadata.processing_status,
        )


class DocumentUploadResponse(BaseModel):
    """Structured response returned after a successful document upload."""

    message: str
    document: DocumentResponse
    processing_error: Optional[str] = None


class DocumentProcessResponse(BaseModel):
    """Structured response returned after running the document ingestion pipeline."""

    message: str
    document: DocumentResponse
    stages_executed: List[str]


class DocumentListResponse(BaseModel):
    """Structured response returned when listing uploaded documents."""

    documents: List[DocumentResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Structured response returned after deleting a document."""

    message: str
    document_id: str


class DocumentUploadCancelResponse(BaseModel):
    """Structured response returned when cancelling an active document upload."""

    status: str
    cancelled: bool
    message: str
    document_id: Optional[str] = None
