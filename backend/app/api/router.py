"""Root API router aggregating all route modules."""

from fastapi import APIRouter

from app.api.routes import (
    auth,
    conversations,
    documents,
    embeddings,
    evaluation,
    generation,
    health,
    retrieval,
)

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(documents.router)
api_router.include_router(embeddings.router)
api_router.include_router(retrieval.router)
api_router.include_router(generation.router)
api_router.include_router(conversations.router)
api_router.include_router(evaluation.router)
