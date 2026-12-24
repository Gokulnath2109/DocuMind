"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.db.session import close_cached_engines
from app.repositories.qdrant_repository import close_cached_qdrant_clients


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and clean shutdown of local resources."""
    yield
    close_cached_qdrant_clients()
    close_cached_engines()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    is_prod = settings.is_production

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=False if is_prod else settings.debug,
        docs_url=None if is_prod else "/api/docs",
        redoc_url=None if is_prod else "/api/redoc",
        openapi_url=None if is_prod else "/api/openapi.json",
        lifespan=lifespan,
    )

    cors_methods = (
        ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
        if is_prod
        else ["*"]
    )
    cors_headers = (
        ["Authorization", "Content-Type", "X-CSRF-Token", "Accept"]
        if is_prod
        else ["*"]
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=cors_methods,
        allow_headers=cors_headers,
    )

    register_exception_handlers(application)
    application.include_router(api_router)

    return application


app = create_app()


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
