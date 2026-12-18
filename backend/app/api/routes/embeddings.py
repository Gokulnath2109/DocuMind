"""API routes for query embedding generation and chunk embedding lookup."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.schemas.embedding import (
    EmbeddingRecord,
    QueryEmbeddingRequest,
    QueryEmbeddingResponse,
)
from app.services.embedding_service import EmbeddingService

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])


def get_embedding_service(
    settings: Settings = Depends(get_settings),
) -> EmbeddingService:
    """Dependency provider for EmbeddingService."""
    return EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
    )


@router.post(
    "/query",
    response_model=QueryEmbeddingResponse,
    summary="Generate Query Embedding",
)
async def generate_query_embedding(
    payload: QueryEmbeddingRequest,
    service: EmbeddingService = Depends(get_embedding_service),
) -> QueryEmbeddingResponse:
    """Generate a 384-D BGE embedding for a search query."""
    return service.embed_query(payload.query)


@router.get(
    "/{chunk_id}",
    response_model=EmbeddingRecord,
    summary="Get Chunk Embedding",
)
async def get_chunk_embedding(
    chunk_id: str,
    service: EmbeddingService = Depends(get_embedding_service),
) -> EmbeddingRecord:
    """Retrieve a single persisted embedding record by chunk ID."""
    return service.get_chunk_embedding(chunk_id)
