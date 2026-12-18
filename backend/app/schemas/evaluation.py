"""Pydantic schemas for reproducible retrieval quality evaluation."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.retrieval import RetrievalFilters


class EvaluationQueryCase(BaseModel):
    """A single ground-truth query case with explicit relevance judgments."""

    query: str
    relevant_chunk_ids: List[str] = Field(default_factory=list)
    relevance_grades: Optional[Dict[str, float]] = None
    filters: Optional[RetrievalFilters] = None


class EvaluationRequest(BaseModel):
    """Batch evaluation request over explicit relevance judgments."""

    cases: List[EvaluationQueryCase]
    k: int = 5
    search_mode: Optional[str] = None
    deduplicate: Optional[bool] = None
    rerank: Optional[bool] = None
    select_context: Optional[bool] = None


class QueryEvaluationMetrics(BaseModel):
    """Computed IR metrics for a single query case."""

    query: str
    k: int
    retrieved_chunk_ids: List[str]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


class EvaluationResponse(BaseModel):
    """Aggregated evaluation summary across all query cases."""

    k: int
    search_mode: str
    total_cases: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    cases: List[QueryEvaluationMetrics]
