"""Health and readiness check response schemas."""

from datetime import datetime
from typing import Dict, Literal, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Structured response returned by the health-check endpoint."""

    status: str
    app_name: str
    version: str
    environment: str
    timestamp: datetime


class DependencyStatus(BaseModel):
    """Sanitized status of an individual backend dependency."""

    status: Literal["ok", "unavailable"]
    mode: Optional[str] = None
    detail: Optional[str] = None


class ReadinessResponse(BaseModel):
    """Structured readiness response for PostgreSQL and Qdrant dependencies."""

    status: Literal["ready", "not_ready"]
    app_name: str
    version: str
    environment: str
    timestamp: datetime
    checks: Dict[str, DependencyStatus]
