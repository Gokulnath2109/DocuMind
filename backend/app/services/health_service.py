"""Service layer for liveness and dependency readiness checks."""

import asyncio
from datetime import datetime, timezone
from typing import Tuple

from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.db.session import get_engine
from app.repositories.qdrant_repository import get_qdrant_client_for_settings
from app.schemas.health import DependencyStatus, HealthResponse, ReadinessResponse


def get_health_status(settings: Settings) -> HealthResponse:
    """Build and return the current application liveness status."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
    )


def _check_database_sync(settings: Settings) -> DependencyStatus:
    db_url = (settings.database_url or "").strip()
    mode = "sqlite" if db_url.lower().startswith("sqlite") else "postgresql"
    try:
        engine = get_engine(db_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return DependencyStatus(status="ok", mode=mode)
    except Exception:
        return DependencyStatus(
            status="unavailable",
            mode=mode,
            detail="Database connectivity check failed.",
        )


def _check_qdrant_sync(settings: Settings) -> DependencyStatus:
    mode = "remote" if settings.qdrant_url else "local"
    try:
        client = get_qdrant_client_for_settings(settings)
        client.get_collections()
        return DependencyStatus(status="ok", mode=mode)
    except Exception:
        return DependencyStatus(
            status="unavailable",
            mode=mode,
            detail="Vector database connectivity check failed.",
        )


async def _run_bounded(fn, settings: Settings, timeout_seconds: float, mode: str, fail_detail: str) -> DependencyStatus:
    try:
        return await asyncio.wait_for(
            run_in_threadpool(fn, settings),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        return DependencyStatus(
            status="unavailable",
            mode=mode,
            detail=fail_detail,
        )
    except Exception:
        return DependencyStatus(
            status="unavailable",
            mode=mode,
            detail=fail_detail,
        )


async def get_readiness_status(
    settings: Settings,
    timeout_seconds: float = 3.0,
) -> Tuple[ReadinessResponse, bool]:
    """Check PostgreSQL and Qdrant readiness with bounded timeouts and sanitized errors."""
    db_mode = (
        "sqlite"
        if (settings.database_url or "").strip().lower().startswith("sqlite")
        else "postgresql"
    )
    qdrant_mode = "remote" if settings.qdrant_url else "local"

    db_status, qdrant_status = await asyncio.gather(
        _run_bounded(
            _check_database_sync,
            settings,
            timeout_seconds,
            db_mode,
            "Database connectivity check timed out.",
        ),
        _run_bounded(
            _check_qdrant_sync,
            settings,
            timeout_seconds,
            qdrant_mode,
            "Vector database connectivity check timed out.",
        ),
    )

    is_ready = db_status.status == "ok" and qdrant_status.status == "ok"
    response = ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
        checks={
            "database": db_status,
            "qdrant": qdrant_status,
        },
    )
    return response, is_ready
