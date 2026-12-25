"""Conversational RAG orchestration and conversation management service."""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.timing import (
    StageTimer,
    log_latency_event,
    reset_current_timer,
    set_current_timer,
)
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.schemas.conversation import (
    ChatMessage,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageRequest,
    ConversationMetadata,
    ConversationRenameRequest,
    ConversationTurnResponse,
)
from app.schemas.generation import GenerationRequest

logger = logging.getLogger(__name__)
from app.services.conversation_context_manager import ConversationContextManager
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.generation_service import GenerationService


def _validate_uuid(value: str, label: str = "conversation_id") -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise AppError(
            code="INVALID_CONVERSATION_ID",
            message=f"Invalid {label} format.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def _derive_title_from_question(question: str, max_len: int = 60) -> str:
    collapsed = " ".join(question.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _build_preview(text: str, max_len: int = 100) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


class ConversationService:
    """Manages persistent conversations, history windows, follow-ups, and RAG turns."""

    def __init__(
        self,
        settings: Settings,
        conversation_repository: ConversationRepository,
        message_repository: MessageRepository,
        generation_service: GenerationService,
        followup_resolver: FollowupQueryResolver,
        context_manager: Optional[ConversationContextManager] = None,
    ) -> None:
        self._settings = settings
        self._conversations = conversation_repository
        self._messages = message_repository
        self._generation = generation_service
        self._followup_resolver = followup_resolver
        self._context_manager = context_manager or ConversationContextManager()

    def create_conversation(
        self, request: Optional[ConversationCreateRequest] = None
    ) -> ConversationMetadata:
        now = datetime.now(timezone.utc)
        title = (request.title if request and request.title else None) or "New Conversation"
        convo = ConversationMetadata(
            conversation_id=str(uuid.uuid4()),
            title=title,
            created_at=now,
            updated_at=now,
            message_count=0,
            last_message_preview=None,
        )
        return self._conversations.create(convo)

    def list_conversations(
        self, limit: Optional[int] = None
    ) -> ConversationListResponse:
        all_convos = self._conversations.list_all()
        total = len(all_convos)
        items = all_convos[:limit] if limit is not None and limit > 0 else all_convos
        return ConversationListResponse(conversations=items, total=total)

    def _require_conversation(self, conversation_id: str) -> ConversationMetadata:
        normalized_id = _validate_uuid(conversation_id)
        convo = self._conversations.get_by_id(normalized_id)
        if convo is None:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message=f"Conversation '{normalized_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return convo

    def get_conversation_detail(
        self, conversation_id: str
    ) -> ConversationDetailResponse:
        convo = self._require_conversation(conversation_id)
        messages = self._messages.list_messages(convo.conversation_id)
        return ConversationDetailResponse(conversation=convo, messages=messages)

    def rename_conversation(
        self, conversation_id: str, request: ConversationRenameRequest
    ) -> ConversationMetadata:
        convo = self._require_conversation(conversation_id)
        updated = convo.model_copy(
            update={
                "title": request.title,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        saved = self._conversations.update(updated)
        if saved is None:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message=f"Conversation '{convo.conversation_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return saved

    def delete_conversation(self, conversation_id: str) -> None:
        convo = self._require_conversation(conversation_id)
        self._messages.delete_messages_file(convo.conversation_id)
        deleted = self._conversations.delete(convo.conversation_id)
        if not deleted:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message=f"Conversation '{convo.conversation_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

    def clear_messages(self, conversation_id: str) -> ConversationMetadata:
        convo = self._require_conversation(conversation_id)
        self._messages.clear_messages(convo.conversation_id)
        updated = convo.model_copy(
            update={
                "message_count": 0,
                "last_message_preview": None,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        saved = self._conversations.update(updated)
        return saved or updated

    async def send_message(
        self,
        conversation_id: str,
        request: ConversationMessageRequest,
        owner_id: Optional[str] = None,
    ) -> ConversationTurnResponse:
        timer = StageTimer()
        token = set_current_timer(timer)
        try:
            return await self._send_message_timed(
                conversation_id, request, timer, owner_id=owner_id
            )
        finally:
            reset_current_timer(token)

    async def _send_message_timed(
        self,
        conversation_id: str,
        request: ConversationMessageRequest,
        timer: StageTimer,
        owner_id: Optional[str] = None,
    ) -> ConversationTurnResponse:
        with timer.measure("history_loading_ms"):
            convo = self._require_conversation(conversation_id)
            existing_messages = self._messages.list_messages(convo.conversation_id)

            window_size = (
                request.history_window
                if request.history_window is not None
                else self._settings.conversation_history_window
            )
            selected_history = self._context_manager.select_history(
                existing_messages,
                max_messages=window_size,
                max_tokens=self._settings.max_history_tokens,
                max_chars=self._settings.max_history_chars,
            )
            formatted_history = self._context_manager.format_history_for_prompt(
                selected_history
            )

        resolution = await self._followup_resolver.resolve(
            question=request.question,
            history=selected_history,
            provider_name=request.provider,
            enable_rewrite=request.enable_followup_rewrite,
            timeout_seconds=request.timeout_seconds,
        )

        gen_req = GenerationRequest(
            question=request.question,
            search_mode=request.search_mode,
            top_k=request.top_k,
            min_score=request.min_score,
            filters=request.filters,
            deduplicate=request.deduplicate,
            rerank=request.rerank,
            select_context=request.select_context,
            max_context_tokens=request.max_context_tokens,
            max_context_chars=request.max_context_chars,
            preserve_document_order=request.preserve_document_order,
            provider=request.provider,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            timeout_seconds=request.timeout_seconds,
            confidence_threshold=request.confidence_threshold,
        )

        gen_resp = await self._generation.generate_answer(
            gen_req,
            retrieval_query=resolution.resolved_query,
            conversation_history=formatted_history or None,
            owner_id=owner_id,
        )

        user_ts = datetime.now(timezone.utc)
        assistant_ts = datetime.now(timezone.utc)
        if assistant_ts <= user_ts:
            assistant_ts = datetime.fromtimestamp(
                user_ts.timestamp() + 0.000001, tz=timezone.utc
            )

        user_msg = ChatMessage(
            message_id=str(uuid.uuid4()),
            conversation_id=convo.conversation_id,
            role="user",
            content=request.question,
            created_at=user_ts,
            rewritten_query=(
                resolution.resolved_query if resolution.was_rewritten else None
            ),
        )
        assistant_msg = ChatMessage(
            message_id=str(uuid.uuid4()),
            conversation_id=convo.conversation_id,
            role="assistant",
            content=gen_resp.answer,
            created_at=assistant_ts,
            rewritten_query=(
                resolution.resolved_query if resolution.was_rewritten else None
            ),
            sources=gen_resp.sources,
            disambiguation_candidates=gen_resp.disambiguation_candidates,
            pending_question=gen_resp.pending_question,
            insufficient_context=gen_resp.insufficient_context,
            context_sufficiency=gen_resp.context_sufficiency,
            warnings=gen_resp.warnings,
            provider=gen_resp.generation_metadata.provider,
            model=gen_resp.generation_metadata.model,
            retrieval_metadata=gen_resp.retrieval_metadata,
            generation_metadata=gen_resp.generation_metadata,
        )

        with timer.measure("persistence_ms"):
            all_messages = self._messages.append_messages(
                convo.conversation_id, [user_msg, assistant_msg]
            )

            new_title = convo.title
            if convo.message_count == 0 and convo.title == "New Conversation":
                new_title = _derive_title_from_question(request.question)

            updated_convo = convo.model_copy(
                update={
                    "title": new_title,
                    "updated_at": assistant_ts,
                    "message_count": len(all_messages),
                    "last_message_preview": _build_preview(gen_resp.answer),
                }
            )
            saved_convo = self._conversations.update(updated_convo) or updated_convo

        log_latency_event(
            "conversation_turn",
            timer,
            provider=gen_resp.generation_metadata.provider,
            model=gen_resp.generation_metadata.model,
            extra={
                "query_was_rewritten": resolution.was_rewritten,
                "search_mode": gen_resp.retrieval_metadata.search_mode,
                "retrieved_chunks": gen_resp.retrieval_metadata.total_retrieved,
                "selected_context_tokens": gen_resp.retrieval_metadata.total_tokens,
                "usage": gen_resp.generation_metadata.usage,
            },
        )

        return ConversationTurnResponse(
            conversation=saved_convo,
            user_message=user_msg,
            assistant_message=assistant_msg,
            rewritten_query=(
                resolution.resolved_query if resolution.was_rewritten else None
            ),
            query_was_rewritten=resolution.was_rewritten,
        )

    def ensure_conversation_access(self, conversation_id: str) -> ConversationMetadata:
        """Verify conversation exists and belongs to the current owner before streaming."""
        return self._require_conversation(conversation_id)

    async def stream_message(
        self,
        conversation_id: str,
        request: ConversationMessageRequest,
        owner_id: Optional[str] = None,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    ) -> AsyncIterator[str]:
        """Stream an assistant response via SSE and persist only on full completion."""
        def _sse(event: str, payload: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"

        convo = self._require_conversation(conversation_id)
        if is_disconnected is not None and await is_disconnected():
            return
        yield _sse("status", {"conversation_id": convo.conversation_id, "stage": "retrieving"})
        existing_messages = self._messages.list_messages(convo.conversation_id)

        window_size = (
            request.history_window
            if request.history_window is not None
            else self._settings.conversation_history_window
        )
        selected_history = self._context_manager.select_history(
            existing_messages,
            max_messages=window_size,
            max_tokens=self._settings.max_history_tokens,
            max_chars=self._settings.max_history_chars,
        )
        formatted_history = self._context_manager.format_history_for_prompt(
            selected_history
        )

        resolution = await self._followup_resolver.resolve(
            question=request.question,
            history=selected_history,
            provider_name=request.provider,
            enable_rewrite=request.enable_followup_rewrite,
            timeout_seconds=request.timeout_seconds,
        )

        gen_req = GenerationRequest(
            question=request.question,
            search_mode=request.search_mode,
            top_k=request.top_k,
            min_score=request.min_score,
            filters=request.filters,
            deduplicate=request.deduplicate,
            rerank=request.rerank,
            select_context=request.select_context,
            max_context_tokens=request.max_context_tokens,
            max_context_chars=request.max_context_chars,
            preserve_document_order=request.preserve_document_order,
            provider=request.provider,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            timeout_seconds=request.timeout_seconds,
            confidence_threshold=request.confidence_threshold,
        )

        try:
            async for item in self._generation.generate_answer_stream(
                gen_req,
                retrieval_query=resolution.resolved_query,
                conversation_history=formatted_history or None,
                owner_id=owner_id,
            ):
                if is_disconnected is not None and await is_disconnected():
                    return

                item_type = item["type"]
                if item_type == "metadata":
                    yield _sse(
                        "start",
                        {
                            "conversation_id": convo.conversation_id,
                            "rewritten_query": (
                                resolution.resolved_query
                                if resolution.was_rewritten
                                else None
                            ),
                            "query_was_rewritten": resolution.was_rewritten,
                            "sources": [
                                s.model_dump(mode="json") for s in item["sources"]
                            ],
                            "provisional": bool(item.get("provisional", False)),
                            "retrieval_metadata": item[
                                "retrieval_metadata"
                            ].model_dump(mode="json"),
                            "provider": item["provider"],
                            "model": item["model"],
                        },
                    )
                elif item_type == "chunk":
                    yield _sse("chunk", {"delta": item["delta"]})
                elif item_type == "complete":
                    if is_disconnected is not None and await is_disconnected():
                        return
                    gen_resp = item["response"]
                    user_ts = datetime.now(timezone.utc)
                    assistant_ts = datetime.now(timezone.utc)
                    if assistant_ts <= user_ts:
                        assistant_ts = datetime.fromtimestamp(
                            user_ts.timestamp() + 0.000001, tz=timezone.utc
                        )

                    user_msg = ChatMessage(
                        message_id=str(uuid.uuid4()),
                        conversation_id=convo.conversation_id,
                        role="user",
                        content=request.question,
                        created_at=user_ts,
                        rewritten_query=(
                            resolution.resolved_query
                            if resolution.was_rewritten
                            else None
                        ),
                    )
                    assistant_msg = ChatMessage(
                        message_id=str(uuid.uuid4()),
                        conversation_id=convo.conversation_id,
                        role="assistant",
                        content=gen_resp.answer,
                        created_at=assistant_ts,
                        rewritten_query=(
                            resolution.resolved_query
                            if resolution.was_rewritten
                            else None
                        ),
                        sources=gen_resp.sources,
                        disambiguation_candidates=gen_resp.disambiguation_candidates,
                        pending_question=gen_resp.pending_question,
                        insufficient_context=gen_resp.insufficient_context,
                        context_sufficiency=gen_resp.context_sufficiency,
                        warnings=gen_resp.warnings,
                        provider=gen_resp.generation_metadata.provider,
                        model=gen_resp.generation_metadata.model,
                        retrieval_metadata=gen_resp.retrieval_metadata,
                        generation_metadata=gen_resp.generation_metadata,
                    )

                    all_messages = self._messages.append_messages(
                        convo.conversation_id, [user_msg, assistant_msg]
                    )
                    new_title = convo.title
                    if convo.message_count == 0 and convo.title == "New Conversation":
                        new_title = _derive_title_from_question(request.question)
                    updated_convo = convo.model_copy(
                        update={
                            "title": new_title,
                            "updated_at": assistant_ts,
                            "message_count": len(all_messages),
                            "last_message_preview": _build_preview(gen_resp.answer),
                        }
                    )
                    saved_convo = (
                        self._conversations.update(updated_convo) or updated_convo
                    )
                    turn = ConversationTurnResponse(
                        conversation=saved_convo,
                        user_message=user_msg,
                        assistant_message=assistant_msg,
                        rewritten_query=(
                            resolution.resolved_query
                            if resolution.was_rewritten
                            else None
                        ),
                        query_was_rewritten=resolution.was_rewritten,
                    )
                    yield _sse("complete", turn.model_dump(mode="json"))
        except AppError as exc:
            yield _sse("error", {"code": exc.code, "message": exc.message})
        except Exception:
            logger.exception("Unexpected error during SSE stream generation")
            yield _sse(
                "error",
                {
                    "code": "STREAM_GENERATION_ERROR",
                    "message": "An unexpected error occurred while streaming the response.",
                },
            )
