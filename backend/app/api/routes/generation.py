"""RAG answer generation API routes (Module 9)."""

from fastapi import APIRouter, Depends

from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.schemas.generation import GenerationRequest, GenerationResponse
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/generation", tags=["Generation"])


def get_generation_service(
    settings: Settings = Depends(get_settings),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> GenerationService:
    """Dependency provider for GenerationService."""
    return GenerationService(
        settings=settings,
        retrieval_service=retrieval_service,
    )


@router.post(
    "/answer",
    response_model=GenerationResponse,
    summary="Generate Context-Grounded Answer",
)
async def generate_answer(
    payload: GenerationRequest,
    service: GenerationService = Depends(get_generation_service),
) -> GenerationResponse:
    """Retrieve document context and generate an answer using the selected LLM provider."""
    return await service.generate_answer(payload)
