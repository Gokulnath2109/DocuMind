"""Conversational RAG API routes (Module 10)."""

from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.generation import get_generation_service
from app.core.config import Settings, get_settings
from app.db.models import UserModel
from app.db.session import get_db_session
from app.repositories.conversation_repository import SqlAlchemyConversationRepository
from app.repositories.message_repository import SqlAlchemyMessageRepository
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageRequest,
    ConversationMetadata,
    ConversationRenameRequest,
    ConversationTurnResponse,
)
from app.services.conversation_context_manager import ConversationContextManager
from app.services.conversation_service import ConversationService
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.generation_service import GenerationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def get_conversation_service(
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    session: Session = Depends(get_db_session),
    generation_service: GenerationService = Depends(get_generation_service),
) -> ConversationService:
    """Dependency provider for ConversationService."""
    return ConversationService(
        settings=settings,
        conversation_repository=SqlAlchemyConversationRepository(
            session, owner_id=current_user.id
        ),
        message_repository=SqlAlchemyMessageRepository(
            session, owner_id=current_user.id
        ),
        generation_service=generation_service,
        followup_resolver=FollowupQueryResolver(settings=settings),
        context_manager=ConversationContextManager(),
    )


@router.post(
    "",
    response_model=ConversationMetadata,
    status_code=status.HTTP_201_CREATED,
    summary="Create Conversation",
)
async def create_conversation(
    payload: Optional[ConversationCreateRequest] = None,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMetadata:
    """Create a new persistent conversation."""
    return service.create_conversation(payload)


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List Conversations",
)
async def list_conversations(
    limit: Optional[int] = Query(default=None, ge=1, le=200),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """List conversations ordered by most recently updated."""
    return service.list_conversations(limit=limit)


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get Conversation & Messages",
)
async def get_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetailResponse:
    """Retrieve conversation metadata and ordered message history."""
    return service.get_conversation_detail(conversation_id)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationMetadata,
    summary="Rename Conversation",
)
async def rename_conversation(
    conversation_id: str,
    payload: ConversationRenameRequest,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMetadata:
    """Rename an existing conversation."""
    return service.rename_conversation(conversation_id, payload)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Conversation",
)
async def delete_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> None:
    """Delete a conversation and its persisted messages."""
    service.delete_conversation(conversation_id)


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationTurnResponse,
    summary="Send Conversational Question",
)
async def send_message(
    conversation_id: str,
    payload: ConversationMessageRequest,
    current_user: UserModel = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationTurnResponse:
    """Resolve follow-up query, retrieve document context, generate answer, and persist turn."""
    return await service.send_message(
        conversation_id, payload, owner_id=current_user.id
    )


@router.post(
    "/{conversation_id}/messages/stream",
    summary="Stream Conversational Question (SSE)",
)
async def stream_message(
    conversation_id: str,
    payload: ConversationMessageRequest,
    http_request: Request,
    current_user: UserModel = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> StreamingResponse:
    """Stream retrieval metadata, incremental LLM chunks, and persisted turn over SSE."""
    service.ensure_conversation_access(conversation_id)
    return StreamingResponse(
        service.stream_message(
            conversation_id,
            payload,
            owner_id=current_user.id,
            is_disconnected=http_request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete(
    "/{conversation_id}/messages",
    response_model=ConversationMetadata,
    summary="Clear Conversation Messages",
)
async def clear_messages(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMetadata:
    """Clear all messages in an existing conversation."""
    return service.clear_messages(conversation_id)
