"""Conversation metadata persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Optional, Protocol

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.conversation import ConversationMetadata


class ConversationRepository(Protocol):
    """Repository interface so JSON storage can be swapped for PostgreSQL later."""

    def create(self, conversation: ConversationMetadata) -> ConversationMetadata: ...
    def list_all(self) -> List[ConversationMetadata]: ...
    def get_by_id(self, conversation_id: str) -> Optional[ConversationMetadata]: ...
    def update(self, conversation: ConversationMetadata) -> Optional[ConversationMetadata]: ...
    def delete(self, conversation_id: str) -> bool: ...


class JsonConversationRepository:
    """Thread-safe local JSON file repository for conversation metadata."""

    def __init__(self, metadata_file: Path) -> None:
        self._metadata_file = metadata_file
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> List[ConversationMetadata]:
        if not self._metadata_file.exists():
            return []
        try:
            raw_text = self._metadata_file.read_text(encoding="utf-8")
            if not raw_text.strip():
                return []
            data = json.loads(raw_text)
            if not isinstance(data, list):
                raise ValueError("Conversation metadata root must be a JSON array.")
            return [ConversationMetadata.model_validate(item) for item in data]
        except Exception as exc:
            raise AppError(
                code="CONVERSATION_STORAGE_ERROR",
                message="Conversation metadata storage is corrupted or unreadable.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def _write_all_unlocked(self, records: List[ConversationMetadata]) -> None:
        try:
            self._metadata_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self._metadata_file.with_suffix(".json.tmp")
            serialized = json.dumps(
                [record.model_dump(mode="json") for record in records],
                indent=2,
            )
            temp_file.write_text(serialized, encoding="utf-8")
            os.replace(temp_file, self._metadata_file)
        except OSError as exc:
            raise AppError(
                code="CONVERSATION_STORAGE_ERROR",
                message="Failed to persist conversation metadata.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def create(self, conversation: ConversationMetadata) -> ConversationMetadata:
        with self._lock:
            records = self._read_all_unlocked()
            records.append(conversation)
            self._write_all_unlocked(records)
            return conversation

    def list_all(self) -> List[ConversationMetadata]:
        with self._lock:
            records = self._read_all_unlocked()
            return sorted(records, key=lambda c: c.updated_at, reverse=True)

    def get_by_id(self, conversation_id: str) -> Optional[ConversationMetadata]:
        with self._lock:
            for record in self._read_all_unlocked():
                if record.conversation_id == conversation_id:
                    return record
            return None

    def update(self, conversation: ConversationMetadata) -> Optional[ConversationMetadata]:
        with self._lock:
            records = self._read_all_unlocked()
            for idx, existing in enumerate(records):
                if existing.conversation_id == conversation.conversation_id:
                    records[idx] = conversation
                    self._write_all_unlocked(records)
                    return conversation
            return None

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            records = self._read_all_unlocked()
            filtered = [r for r in records if r.conversation_id != conversation_id]
            if len(filtered) == len(records):
                return False
            self._write_all_unlocked(filtered)
            return True
