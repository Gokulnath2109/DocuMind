"""Conversation message persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Protocol

from fastapi import status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.exceptions import AppError
from app.db.models import ConversationModel, MessageModel
from app.schemas.conversation import ChatMessage


class MessageRepository(Protocol):
    """Repository interface for persistent conversation messages."""

    def list_messages(self, conversation_id: str) -> List[ChatMessage]: ...
    def append_messages(
        self, conversation_id: str, new_messages: List[ChatMessage]
    ) -> List[ChatMessage]: ...
    def clear_messages(self, conversation_id: str) -> None: ...
    def delete_messages_file(self, conversation_id: str) -> None: ...


class JsonMessageRepository:
    """Thread-safe per-conversation JSON file repository for chat messages."""

    def __init__(self, conversations_dir: Path) -> None:
        self._conversations_dir = conversations_dir
        self._lock = threading.Lock()

    def _file_for(self, conversation_id: str) -> Path:
        return self._conversations_dir / f"{conversation_id}_messages.json"

    def _read_unlocked(self, conversation_id: str) -> List[ChatMessage]:
        path = self._file_for(conversation_id)
        if not path.exists():
            return []
        try:
            raw_text = path.read_text(encoding="utf-8")
            if not raw_text.strip():
                return []
            data = json.loads(raw_text)
            if not isinstance(data, list):
                raise ValueError("Messages root must be a JSON array.")
            return [ChatMessage.model_validate(item) for item in data]
        except Exception as exc:
            raise AppError(
                code="MESSAGE_STORAGE_ERROR",
                message="Conversation message history is corrupted or unreadable.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def _write_unlocked(self, conversation_id: str, messages: List[ChatMessage]) -> None:
        path = self._file_for(conversation_id)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_file = path.with_suffix(".json.tmp")
            serialized = json.dumps(
                [msg.model_dump(mode="json") for msg in messages],
                indent=2,
            )
            temp_file.write_text(serialized, encoding="utf-8")
            os.replace(temp_file, path)
        except OSError as exc:
            raise AppError(
                code="MESSAGE_STORAGE_ERROR",
                message="Failed to persist conversation messages.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def list_messages(self, conversation_id: str) -> List[ChatMessage]:
        with self._lock:
            messages = self._read_unlocked(conversation_id)
            return sorted(messages, key=lambda m: m.created_at)

    def append_messages(
        self, conversation_id: str, new_messages: List[ChatMessage]
    ) -> List[ChatMessage]:
        with self._lock:
            existing = self._read_unlocked(conversation_id)
            existing.extend(new_messages)
            self._write_unlocked(conversation_id, existing)
            return existing

    def clear_messages(self, conversation_id: str) -> None:
        with self._lock:
            self._write_unlocked(conversation_id, [])

    def delete_messages_file(self, conversation_id: str) -> None:
        with self._lock:
            path = self._file_for(conversation_id)
            if path.exists():
                try:
                    path.unlink()
                except OSError as exc:
                    raise AppError(
                        code="MESSAGE_STORAGE_ERROR",
                        message="Failed to delete conversation message file.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    ) from exc


class SqlAlchemyMessageRepository:
    """PostgreSQL/SQLAlchemy message repository enforcing conversation ownership."""

    def __init__(self, session: Session, owner_id: str) -> None:
        self._session = session
        self._owner_id = owner_id

    @staticmethod
    def _to_schema(model: MessageModel) -> ChatMessage:
        gen_meta = model.generation_metadata_json or {}
        inferred_suff = gen_meta.get("context_sufficiency") if isinstance(gen_meta, dict) else None
        if inferred_suff is None and model.role == "assistant":
            inferred_suff = "insufficient" if model.insufficient_context else "sufficient"
        return ChatMessage(
            message_id=model.id,
            conversation_id=model.conversation_id,
            role=model.role,  # type: ignore[arg-type]
            content=model.content,
            created_at=model.created_at,
            rewritten_query=model.rewritten_query,
            sources=model.sources_json or [],
            insufficient_context=model.insufficient_context,
            context_sufficiency=inferred_suff,
            warnings=model.warnings_json or [],
            provider=model.provider,
            model=model.model,
            retrieval_metadata=model.retrieval_metadata_json,
            generation_metadata=model.generation_metadata_json,
        )

    def _verify_owner(self, conversation_id: str) -> bool:
        stmt = select(ConversationModel.id).where(
            ConversationModel.id == conversation_id,
            ConversationModel.owner_id == self._owner_id,
        )
        return self._session.execute(stmt).scalar_one_or_none() is not None

    def list_messages(self, conversation_id: str) -> List[ChatMessage]:
        if not self._verify_owner(conversation_id):
            return []
        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == conversation_id)
            .order_by(MessageModel.created_at.asc())
        )
        rows = self._session.execute(stmt).scalars().all()
        return [self._to_schema(row) for row in rows]

    def append_messages(
        self, conversation_id: str, new_messages: List[ChatMessage]
    ) -> List[ChatMessage]:
        if not self._verify_owner(conversation_id):
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message=f"Conversation '{conversation_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        for msg in new_messages:
            model = MessageModel(
                id=msg.message_id,
                conversation_id=conversation_id,
                role=msg.role,
                content=msg.content,
                rewritten_query=msg.rewritten_query,
                sources_json=[s.model_dump(mode="json") for s in msg.sources],
                insufficient_context=msg.insufficient_context,
                warnings_json=list(msg.warnings),
                provider=msg.provider,
                model=msg.model,
                retrieval_metadata_json=(
                    msg.retrieval_metadata.model_dump(mode="json")
                    if msg.retrieval_metadata
                    else None
                ),
                generation_metadata_json=(
                    msg.generation_metadata.model_dump(mode="json")
                    if msg.generation_metadata
                    else None
                ),
                created_at=msg.created_at,
            )
            self._session.add(model)
        self._session.commit()
        return self.list_messages(conversation_id)

    def clear_messages(self, conversation_id: str) -> None:
        if not self._verify_owner(conversation_id):
            return
        self._session.execute(
            delete(MessageModel).where(MessageModel.conversation_id == conversation_id)
        )
        self._session.commit()

    def delete_messages_file(self, conversation_id: str) -> None:
        self.clear_messages(conversation_id)
