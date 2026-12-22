"""Document upload and management API routes."""

from typing import Optional

from fastapi import APIRouter, Body, Depends, File, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.models import UserModel
from app.db.session import get_db_session
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import SqlAlchemyDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    get_cached_qdrant_client,
)
from app.schemas.chunk import ChunkConfigRequest, ChunkingResult, ChunkRecord
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentProcessResponse,
    DocumentResponse,
    DocumentUploadCancelResponse,
    DocumentUploadResponse,
)
from app.schemas.document_intelligence import StructuredDocument
from app.schemas.embedding import (
    DocumentEmbeddingsResponse,
    EmbedDocumentResponse,
)
from app.services.document_intelligence_service import DocumentIntelligenceService
from app.schemas.extraction import ExtractionResult
from app.schemas.vector_index import (
    DocumentIndexDeleteResponse,
    DocumentIndexResponse,
    DocumentIndexStatusResponse,
)
from app.services.chunking_service import ChunkingService
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.storage_service import LocalStorageService
from app.services.upload_cancellation import (
    UploadCancelledError,
    bind_document,
    clear_upload,
    is_document_cancelled,
    register_upload,
    request_cancel,
)
from app.services.vector_index_service import VectorIndexService

router = APIRouter(prefix="/documents", tags=["Documents"])


def _safe_cleanup_cancelled_document(
    document_service: DocumentService,
    document_id: str,
) -> None:
    """Idempotently delete an incomplete document and its artifacts on cancellation."""
    try:
        document_service.delete_document(document_id)
    except AppError as exc:
        if exc.status_code != status.HTTP_404_NOT_FOUND:
            raise


def get_document_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
) -> DocumentService:
    """Dependency provider for DocumentService."""
    storage_service = LocalStorageService(settings)
    repository = SqlAlchemyDocumentRepository(session, owner_id=current_user.id)
    extraction_repository = JsonExtractionRepository(settings.extractions_dir)
    chunk_repository = JsonChunkRepository(settings.chunks_dir)
    embedding_repository = JsonEmbeddingRepository(settings.embeddings_dir)
    qdrant_repository = QdrantVectorRepository(
        client=get_cached_qdrant_client(settings.resolved_qdrant_path),
        collection_name=settings.qdrant_collection_name,
        vector_size=settings.qdrant_vector_size,
        upsert_batch_size=settings.qdrant_upsert_batch_size,
    )
    return DocumentService(
        storage_service=storage_service,
        repository=repository,
        extraction_repository=extraction_repository,
        chunk_repository=chunk_repository,
        embedding_repository=embedding_repository,
        qdrant_repository=qdrant_repository,
        owner_id=current_user.id,
    )


def get_intelligence_service(
    settings: Settings = Depends(get_settings),
) -> DocumentIntelligenceService:
    """Dependency provider for DocumentIntelligenceService."""
    return DocumentIntelligenceService(
        repository=JsonDocumentIntelligenceRepository(settings.intelligence_dir)
    )


def get_extraction_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
    intelligence_service: DocumentIntelligenceService = Depends(get_intelligence_service),
) -> ExtractionService:
    """Dependency provider for ExtractionService."""
    return ExtractionService(
        settings=settings,
        document_repository=SqlAlchemyDocumentRepository(
            session, owner_id=current_user.id
        ),
        extraction_repository=JsonExtractionRepository(settings.extractions_dir),
        intelligence_service=intelligence_service,
    )


def get_chunking_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
) -> ChunkingService:
    """Dependency provider for ChunkingService."""
    return ChunkingService(
        settings=settings,
        document_repository=SqlAlchemyDocumentRepository(
            session, owner_id=current_user.id
        ),
        extraction_repository=JsonExtractionRepository(settings.extractions_dir),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        intelligence_repository=JsonDocumentIntelligenceRepository(
            settings.intelligence_dir
        ),
    )


def get_document_embedding_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
) -> EmbeddingService:
    """Dependency provider for EmbeddingService on document routes."""
    return EmbeddingService(
        settings=settings,
        document_repository=SqlAlchemyDocumentRepository(
            session, owner_id=current_user.id
        ),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
    )


def get_vector_index_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
) -> VectorIndexService:
    """Dependency provider for VectorIndexService."""
    qdrant_repo = QdrantVectorRepository(
        client=get_cached_qdrant_client(settings.resolved_qdrant_path),
        collection_name=settings.qdrant_collection_name,
        vector_size=settings.qdrant_vector_size,
        upsert_batch_size=settings.qdrant_upsert_batch_size,
    )
    return VectorIndexService(
        settings=settings,
        document_repository=SqlAlchemyDocumentRepository(
            session, owner_id=current_user.id
        ),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        qdrant_repository=qdrant_repo,
    )


def get_document_ingestion_service(
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
    extraction_service: ExtractionService = Depends(get_extraction_service),
    chunking_service: ChunkingService = Depends(get_chunking_service),
    embedding_service: EmbeddingService = Depends(get_document_embedding_service),
    vector_index_service: VectorIndexService = Depends(get_vector_index_service),
) -> DocumentIngestionService:
    """Dependency provider for end-to-end DocumentIngestionService."""
    return DocumentIngestionService(
        document_repository=SqlAlchemyDocumentRepository(
            session, owner_id=current_user.id
        ),
        extraction_service=extraction_service,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        vector_index_service=vector_index_service,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload Document",
)
async def upload_document(
    http_request: Request,
    file: UploadFile = File(...),
    auto_process: bool = Query(default=False),
    client_upload_id: Optional[str] = Query(default=None, max_length=128),
    current_user: UserModel = Depends(get_current_user),
    service: DocumentService = Depends(get_document_service),
    ingestion_service: DocumentIngestionService = Depends(
        get_document_ingestion_service
    ),
) -> DocumentUploadResponse:
    """Upload a document and optionally run extract -> chunk -> embed -> index."""
    token = (
        register_upload(current_user.id, client_upload_id)
        if client_upload_id
        else None
    )

    if token is not None and token.is_cancelled():
        clear_upload(current_user.id, client_upload_id)
        raise UploadCancelledError()

    upload_result = await service.upload_document(file)
    doc_id = upload_result.document.document_id

    if client_upload_id and token is not None:
        token = bind_document(current_user.id, client_upload_id, doc_id)
        if token.is_cancelled() or await http_request.is_disconnected():
            _safe_cleanup_cancelled_document(service, doc_id)
            clear_upload(current_user.id, client_upload_id)
            raise UploadCancelledError()
    elif await http_request.is_disconnected():
        _safe_cleanup_cancelled_document(service, doc_id)
        raise UploadCancelledError()

    if not auto_process:
        if client_upload_id:
            clear_upload(current_user.id, client_upload_id)
        return upload_result

    try:
        process_result = await run_in_threadpool(
            ingestion_service.process_document,
            doc_id,
            lambda: is_document_cancelled(doc_id),
            lambda did: _safe_cleanup_cancelled_document(service, did),
        )
        return DocumentUploadResponse(
            message="Document uploaded, processed, and indexed successfully.",
            document=process_result.document,
        )
    except UploadCancelledError:
        _safe_cleanup_cancelled_document(service, doc_id)
        raise
    except AppError as exc:
        updated_doc = service.get_document(doc_id)
        return DocumentUploadResponse(
            message=f"Document uploaded, but processing failed: {exc.message}",
            document=updated_doc,
            processing_error=exc.message,
        )


@router.post(
    "/upload/{upload_id}/cancel",
    response_model=DocumentUploadCancelResponse,
    summary="Cancel Active Document Upload",
)
async def cancel_document_upload(
    upload_id: str,
    current_user: UserModel = Depends(get_current_user),
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadCancelResponse:
    """Cancel an active upload owned by the current user and clean up partial artifacts."""
    result = await run_in_threadpool(request_cancel, current_user.id, upload_id)
    doc_id = result.get("document_id")

    if result["cancelled"] and doc_id:
        _safe_cleanup_cancelled_document(service, doc_id)

    if result["status"] in {"cancelled", "already_indexed"}:
        clear_upload(current_user.id, upload_id)

    messages = {
        "cancelled_before_persistence": "Upload cancelled before persistence.",
        "cancelled": "Document upload and processing were cancelled.",
        "cancelling": "Cancellation requested; stopping active processing.",
        "already_indexed": "Document finished indexing before cancellation could take effect.",
    }
    return DocumentUploadCancelResponse(
        status=result["status"],
        cancelled=result["cancelled"],
        message=messages.get(result["status"], "Cancellation processed."),
        document_id=doc_id,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentProcessResponse,
    summary="Process and Index Document",
)
async def process_document(
    document_id: str,
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentProcessResponse:
    """Run remaining ingestion stages (extract -> chunk -> embed -> index) for a document."""
    return await run_in_threadpool(service.process_document, document_id)


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentProcessResponse,
    summary="Safely Reprocess Document With Structure-Aware Chunking",
)
async def reprocess_document(
    document_id: str,
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentProcessResponse:
    """Safely regenerate chunks, embeddings, and Qdrant index for an owned document."""
    return await run_in_threadpool(service.reprocess_document, document_id)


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
    intelligence_service: DocumentIntelligenceService = Depends(get_intelligence_service),
    chunking_service: ChunkingService = Depends(get_chunking_service),
) -> DocumentResponse:
    """Return metadata and optional Document Intelligence / Chunking summaries for a specific document."""
    doc = service.get_document(document_id)
    updates = {}
    summary = intelligence_service.get_summary(doc.document_id)
    if summary is not None:
        updates["intelligence"] = summary
    chunking_summary = chunking_service.get_summary(doc.document_id)
    if chunking_summary is not None:
        updates["chunking"] = chunking_summary
    if updates:
        return doc.model_copy(update=updates)
    return doc


@router.get(
    "/{document_id}/intelligence",
    response_model=StructuredDocument,
    summary="Get Document Intelligence Representation",
)
async def get_document_intelligence(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    intelligence_service: DocumentIntelligenceService = Depends(get_intelligence_service),
) -> StructuredDocument:
    """Return full structured document intelligence representation for an owned document."""
    doc = service.get_document(document_id)
    structured = intelligence_service.get_structured_document(doc.document_id)
    if structured is None:
        raise AppError(
            code="INTELLIGENCE_NOT_FOUND",
            message=f"No document intelligence representation found for document '{doc.document_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return structured


@router.get(
    "/{document_id}/file",
    summary="Stream Document File",
)
async def get_document_file(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> FileResponse:
    """Serve the stored document inline for authenticated owners."""
    file_path, record = service.get_document_file(document_id)
    return FileResponse(
        path=str(file_path),
        media_type=record.mime_type,
        filename=record.original_filename,
        content_disposition_type="inline",
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete Document",
)
async def delete_document(
    document_id: str,
    settings: Settings = Depends(get_settings),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete a stored document, its metadata, and its intelligence artifact."""
    result = service.delete_document(document_id)
    JsonDocumentIntelligenceRepository(settings.intelligence_dir).delete_by_document_id(
        result.document_id
    )
    return result


@router.post(
    "/{document_id}/extract",
    response_model=ExtractionResult,
    summary="Extract Document Text",
)
async def extract_document(
    document_id: str,
    service: ExtractionService = Depends(get_extraction_service),
) -> ExtractionResult:
    """Parse a stored document and return structured text with source metadata."""
    return service.extract_document(document_id)


@router.get(
    "/{document_id}/extraction",
    response_model=ExtractionResult,
    summary="Get Document Extraction Result",
)
async def get_document_extraction(
    document_id: str,
    service: ExtractionService = Depends(get_extraction_service),
) -> ExtractionResult:
    """Retrieve previously extracted text and source metadata for a document."""
    return service.get_extraction(document_id)


@router.post(
    "/{document_id}/chunk",
    response_model=ChunkingResult,
    summary="Clean and Chunk Document",
)
async def chunk_document(
    document_id: str,
    config: ChunkConfigRequest | None = Body(default=None),
    service: ChunkingService = Depends(get_chunking_service),
) -> ChunkingResult:
    """Clean and chunk an extracted document using default or custom parameters."""
    return service.chunk_document(document_id, config)


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkingResult,
    summary="List Document Chunks",
)
async def list_document_chunks(
    document_id: str,
    service: ChunkingService = Depends(get_chunking_service),
) -> ChunkingResult:
    """Retrieve persisted chunks and metadata for a document."""
    return service.get_chunks(document_id)


@router.get(
    "/{document_id}/chunks/{chunk_id}",
    response_model=ChunkRecord,
    summary="Get Single Chunk Details",
)
async def get_document_chunk(
    document_id: str,
    chunk_id: str,
    service: ChunkingService = Depends(get_chunking_service),
) -> ChunkRecord:
    """Inspect a single chunk and its source metadata."""
    return service.get_chunk_by_id(document_id, chunk_id)


@router.post(
    "/{document_id}/embed",
    response_model=EmbedDocumentResponse,
    summary="Generate Document Embeddings",
)
async def embed_document(
    document_id: str,
    service: EmbeddingService = Depends(get_document_embedding_service),
) -> EmbedDocumentResponse:
    """Generate and persist 384-D BGE embeddings for all chunks of a document."""
    return service.embed_document(document_id)


@router.get(
    "/{document_id}/embeddings",
    response_model=DocumentEmbeddingsResponse,
    summary="Retrieve Document Embeddings",
)
async def get_document_embeddings(
    document_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    include_vectors: bool = Query(default=False),
    service: EmbeddingService = Depends(get_document_embedding_service),
) -> DocumentEmbeddingsResponse:
    """Retrieve persisted embedding metadata (or full vectors) for a document."""
    return service.get_document_embeddings(
        document_id,
        offset=offset,
        limit=limit,
        include_vectors=include_vectors,
    )


@router.post(
    "/{document_id}/index",
    response_model=DocumentIndexResponse,
    summary="Index Document Vectors in Qdrant",
)
async def index_document(
    document_id: str,
    service: VectorIndexService = Depends(get_vector_index_service),
) -> DocumentIndexResponse:
    """Store persisted chunk embeddings and payloads in Qdrant."""
    return service.index_document(document_id)


@router.get(
    "/{document_id}/index",
    response_model=DocumentIndexStatusResponse,
    summary="Get Document Qdrant Index Status",
)
async def get_document_index(
    document_id: str,
    service: VectorIndexService = Depends(get_vector_index_service),
) -> DocumentIndexStatusResponse:
    """Retrieve Qdrant indexing status and point summaries for a document."""
    return service.get_index_status(document_id)


@router.delete(
    "/{document_id}/index",
    response_model=DocumentIndexDeleteResponse,
    summary="Delete Document Vectors from Qdrant",
)
async def delete_document_index(
    document_id: str,
    service: VectorIndexService = Depends(get_vector_index_service),
) -> DocumentIndexDeleteResponse:
    """Remove all indexed Qdrant points for a document."""
    return service.delete_index(document_id)
