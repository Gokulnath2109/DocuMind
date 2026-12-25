"""Request and response schemas for RAG answer generation (Module 9)."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.retrieval import RetrievalFilters


class GenerationRequest(BaseModel):
    """Payload for POST /api/generation/answer."""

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


class SourceCitation(BaseModel):
    """Traceable reference mapping back to an actual retrieved chunk."""

    source_number: int
    document_id: str
    chunk_id: str
    chunk_index: int
    similarity_score: float
    rerank_score: Optional[float] = None
    content_type: str
    source_metadata: Dict[str, Any]
    content_preview: str
    content: Optional[str] = None


class RetrievalMetadataSummary(BaseModel):
    """Metadata describing how supporting context was retrieved."""

    search_mode: str
    top_k: int
    min_score: Optional[float] = None
    total_retrieved: int
    deduplicated: bool
    reranked: bool
    context_selected: bool
    duplicates_removed: int
    total_tokens: Optional[int] = None
    confidence_threshold: Optional[float] = None


class GenerationMetadataSummary(BaseModel):
    """Metadata describing the LLM provider and generation settings used."""

    provider: str
    model: str
    temperature: float
    max_output_tokens: int
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    context_sufficiency: Optional[Literal["sufficient", "partial", "insufficient"]] = None


class DocumentDisambiguationCandidate(BaseModel):
    """Owner-scoped candidate document offered when a query reference is ambiguous."""

    document_id: str
    filename: str


class GenerationResponse(BaseModel):
    """Response contract for POST /api/generation/answer."""

    question: str
    answer: str
    status: Literal["completed", "incomplete", "insufficient_context"]
    context_sufficiency: Literal["sufficient", "partial", "insufficient"] = "sufficient"
    insufficient_context: bool
    warnings: List[str] = Field(default_factory=list)
    sources: List[SourceCitation] = Field(default_factory=list)
    disambiguation_candidates: List[DocumentDisambiguationCandidate] = Field(default_factory=list)
    pending_question: Optional[str] = None
    retrieval_metadata: RetrievalMetadataSummary
    generation_metadata: GenerationMetadataSummary
