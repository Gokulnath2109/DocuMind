"""Conversation message persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Protocol

from fastapi import status

from app.core.exceptions import AppError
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
