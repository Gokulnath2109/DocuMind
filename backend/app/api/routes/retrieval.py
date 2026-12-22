"""Semantic retrieval API routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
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
from app.schemas.evaluation import EvaluationRequest, EvaluationResponse
from app.schemas.retrieval import RetrievalSearchRequest, RetrievalSearchResponse
from app.services.embedding_service import EmbeddingService
from app.services.evaluation_service import EvaluationService
from app.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


def get_retrieval_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
) -> RetrievalService:
    """Dependency provider for RetrievalService."""
    doc_repo = SqlAlchemyDocumentRepository(session, owner_id=current_user.id)
    embedding_service = EmbeddingService(
        settings=settings,
        document_repository=doc_repo,
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
    )
    qdrant_repository = QdrantVectorRepository(
        client=get_cached_qdrant_client(settings.resolved_qdrant_path),
        collection_name=settings.qdrant_collection_name,
        vector_size=settings.qdrant_vector_size,
        upsert_batch_size=settings.qdrant_upsert_batch_size,
    )
    return RetrievalService(
        settings=settings,
        embedding_service=embedding_service,
        qdrant_repository=qdrant_repository,
        document_repository=doc_repo,
        intelligence_repository=JsonDocumentIntelligenceRepository(
            settings.intelligence_dir
        ),
        extraction_repository=JsonExtractionRepository(settings.extractions_dir),
    )


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Semantic, Keyword, or Hybrid Retrieval",
)
async def semantic_search(
    payload: RetrievalSearchRequest,
    current_user: UserModel = Depends(get_current_user),
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalSearchResponse:
    """Retrieve matching chunks with optional hybrid fusion, dedup, reranking, and context selection."""
    return service.search(payload, owner_id=current_user.id)


@router.post(
    "/evaluate",
    response_model=EvaluationResponse,
    summary="Evaluate Retrieval Quality",
)
async def evaluate_retrieval(
    payload: EvaluationRequest,
    current_user: UserModel = Depends(get_current_user),
    service: RetrievalService = Depends(get_retrieval_service),
) -> EvaluationResponse:
    """Compute Precision@K, Recall@K, MRR, and NDCG@K over explicit relevance judgments."""
    return EvaluationService(service).evaluate(payload, owner_id=current_user.id)

