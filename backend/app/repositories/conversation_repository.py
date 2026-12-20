"""Conversation metadata persistence repository (JSON implementation)."""

import json
import os
import threading
from pathlib import Path
from typing import List, Optional, Protocol

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppError
from app.db.models import ConversationModel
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


class SqlAlchemyConversationRepository:
    """PostgreSQL/SQLAlchemy conversation repository scoped by owner_id."""

    def __init__(self, session: Session, owner_id: str) -> None:
        self._session = session
        self._owner_id = owner_id

    @staticmethod
    def _to_schema(model: ConversationModel) -> ConversationMetadata:
        return ConversationMetadata(
            conversation_id=model.id,
            title=model.title,
            created_at=model.created_at,
            updated_at=model.updated_at,
            message_count=model.message_count,
            last_message_preview=model.last_message_preview,
        )

    def create(self, conversation: ConversationMetadata) -> ConversationMetadata:
        model = ConversationModel(
            id=conversation.conversation_id,
            owner_id=self._owner_id,
            title=conversation.title,
            message_count=conversation.message_count,
            last_message_preview=conversation.last_message_preview,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )
        self._session.add(model)
        self._session.commit()
        self._session.refresh(model)
        return self._to_schema(model)

    def list_all(self) -> List[ConversationMetadata]:
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.owner_id == self._owner_id)
            .order_by(ConversationModel.updated_at.desc())
        )
        rows = self._session.execute(stmt).scalars().all()
        return [self._to_schema(row) for row in rows]

    def get_by_id(self, conversation_id: str) -> Optional[ConversationMetadata]:
        stmt = select(ConversationModel).where(
            ConversationModel.id == conversation_id,
            ConversationModel.owner_id == self._owner_id,
        )
        row = self._session.execute(stmt).scalar_one_or_none()
        return self._to_schema(row) if row is not None else None

    def update(
        self, conversation: ConversationMetadata
    ) -> Optional[ConversationMetadata]:
        stmt = select(ConversationModel).where(
            ConversationModel.id == conversation.conversation_id,
            ConversationModel.owner_id == self._owner_id,
        )
        row = self._session.execute(stmt).scalar_one_or_none()
        if row is None:
            return None
        row.title = conversation.title
        row.message_count = conversation.message_count
        row.last_message_preview = conversation.last_message_preview
        row.updated_at = conversation.updated_at
        self._session.commit()
        self._session.refresh(row)
        return self._to_schema(row)

    def delete(self, conversation_id: str) -> bool:
        stmt = select(ConversationModel).where(
            ConversationModel.id == conversation_id,
            ConversationModel.owner_id == self._owner_id,
        )
        row = self._session.execute(stmt).scalar_one_or_none()
        if row is None:
            return False
        self._session.delete(row)
        self._session.commit()
        return True
