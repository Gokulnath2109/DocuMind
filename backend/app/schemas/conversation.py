"""Request, response, and persistence schemas for Module 10 Conversational RAG."""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.generation import (
    DocumentDisambiguationCandidate,
    GenerationMetadataSummary,
    RetrievalMetadataSummary,
    SourceCitation,
)
from app.schemas.retrieval import RetrievalFilters

MessageRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """Persistent message record belonging to a conversation."""

    message_id: str
    conversation_id: str
    role: MessageRole
    content: str
    created_at: datetime
    rewritten_query: Optional[str] = None
    sources: List[SourceCitation] = Field(default_factory=list)
    disambiguation_candidates: List[DocumentDisambiguationCandidate] = Field(default_factory=list)
    pending_question: Optional[str] = None
    insufficient_context: Optional[bool] = None
    context_sufficiency: Optional[Literal["sufficient", "partial", "insufficient"]] = None
    warnings: List[str] = Field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    retrieval_metadata: Optional[RetrievalMetadataSummary] = None
    generation_metadata: Optional[GenerationMetadataSummary] = None


class ConversationMetadata(BaseModel):
    """Persistent conversation header metadata."""

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0
    last_message_preview: Optional[str] = None


class ConversationCreateRequest(BaseModel):
    """Payload for POST /api/conversations."""

    title: Optional[str] = Field(default=None, max_length=120)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ConversationRenameRequest(BaseModel):
    """Payload for PATCH /api/conversations/{conversation_id}."""

    title: str = Field(..., min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Conversation title must not be empty.")
        return stripped


class ConversationListResponse(BaseModel):
    """Response for GET /api/conversations."""

    conversations: List[ConversationMetadata]
    total: int


class ConversationDetailResponse(BaseModel):
    """Response for GET /api/conversations/{conversation_id}."""

    conversation: ConversationMetadata
    messages: List[ChatMessage]


class ConversationMessageRequest(BaseModel):
    """Payload for POST /api/conversations/{conversation_id}/messages."""

    question: str = Field(..., min_length=1)
    search_mode: Optional[Literal["semantic", "keyword", "hybrid"]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    min_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    filters: Optional[RetrievalFilters] = None
    deduplicate: Optional[bool] = None
    rerank: Optional[bool] = None
    select_context: Optional[bool] = None
    max_context_tokens: Optional[int] = Field(default=None, ge=1, le=100000)
    max_context_chars: Optional[int] = Field(default=None, ge=1, le=500000)
    preserve_document_order: Optional[bool] = None
    provider: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0, le=120.0)
    confidence_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    enable_followup_rewrite: Optional[bool] = None
    history_window: Optional[int] = Field(default=None, ge=0, le=50)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question must not be empty or whitespace-only.")
        return stripped

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("Provider must not be empty when specified.")
        return stripped


class ConversationTurnResponse(BaseModel):
    """Response for POST /api/conversations/{conversation_id}/messages."""

    conversation: ConversationMetadata
    user_message: ChatMessage
    assistant_message: ChatMessage
    rewritten_query: Optional[str] = None
    query_was_rewritten: bool = False
