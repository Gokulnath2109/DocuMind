"""Health check response schema."""

from datetime import datetime
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Structured response returned by the health-check endpoint."""

    status: str
    app_name: str
    version: str
    environment: str
    timestamp: datetime
