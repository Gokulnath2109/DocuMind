"""Document upload and management API routes."""

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.core.config import Settings, get_settings
from app.repositories.document_repository import JsonDocumentRepository
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentService
from app.services.storage_service import LocalStorageService

router = APIRouter(prefix="/documents", tags=["Documents"])


def get_document_service(
    settings: Settings = Depends(get_settings),
) -> DocumentService:
    """Dependency provider for DocumentService."""
    storage_service = LocalStorageService(settings)
    repository = JsonDocumentRepository(settings.metadata_file)
    return DocumentService(storage_service=storage_service, repository=repository)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload Document",
)
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Upload a single document (PDF, DOCX, TXT, or CSV)."""
    return await service.upload_document(file)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List Documents",
)
async def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Return metadata for all uploaded documents."""
    return service.list_documents()


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get Document Details",
)
async def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Return metadata for a specific document."""
    return service.get_document(document_id)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete Document",
)
async def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete a stored document and its metadata."""
    return service.delete_document(document_id)
