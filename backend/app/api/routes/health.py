"""Health and readiness check API routes."""

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse, ReadinessResponse
from app.services.health_service import get_health_status, get_readiness_status

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Health Check")
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness metadata."""
    return get_health_status(settings)


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Readiness Check",
)
async def readiness_check(settings: Settings = Depends(get_settings)) -> JSONResponse:
    """Verify PostgreSQL and Qdrant connectivity without exposing secrets."""
    readiness, is_ready = await get_readiness_status(settings)
    return JSONResponse(
        status_code=(
            status.HTTP_200_OK
            if is_ready
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content=readiness.model_dump(mode="json"),
    )
