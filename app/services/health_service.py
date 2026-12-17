"""Service layer for health status checks."""

from datetime import datetime, timezone

from app.core.config import Settings
from app.schemas.health import HealthResponse


def get_health_status(settings: Settings) -> HealthResponse:
    """Build and return the current application health status."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
    )
