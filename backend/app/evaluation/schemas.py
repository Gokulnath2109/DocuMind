"""Pydantic schemas for Module 14 RAG evaluation, faithfulness, relevancy, and performance."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class EvalDocumentSample(BaseModel):
    """Sample document in a reproducible evaluation dataset."""

    document_id: str
    title: str
    content_type: str = "pdf"


class EvalChunkSample(BaseModel):
    """Sample chunk in a reproducible evaluation dataset."""

    chunk_id: str
    document_id: str
    chunk_index: int
    content: str
    source_metadata: Dict[str, Any] = Field(default_factory=dict)


class EvalQueryCase(BaseModel):
    """Single evaluation query with expected relevant chunks, documents, and reference answer."""

    query_id: str
    query: str
    expected_chunk_ids: List[str] = Field(default_factory=list)
    expected_document_ids: List[str] = Field(default_factory=list)
    reference_answer: str = ""
    candidate_answer: Optional[str] = None
    notes: str = ""


class EvalDataset(BaseModel):
    """Reproducible evaluation dataset."""

    dataset_id: str
    name: str
    description: str
    documents: List[EvalDocumentSample]
    chunks: List[EvalChunkSample]
    queries: List[EvalQueryCase]


class KMetricSummary(BaseModel):
    """Chunk-level and document-level retrieval metrics for a single K."""

    k: int
    chunk_precision: float
    chunk_recall: float
    document_precision: float
    document_recall: float
    ndcg: float


class RetrievalEvalCaseResult(BaseModel):
    """Per-query retrieval evaluation breakdown."""

    query_id: str
    query: str
    retrieved_chunk_ids: List[str]
    retrieved_document_ids: List[str]
    expected_chunk_ids: List[str]
    expected_document_ids: List[str]
    mrr: float
    metrics_by_k: Dict[int, KMetricSummary]


class RetrievalEvalSummary(BaseModel):
    """Aggregate retrieval metrics across all dataset queries."""

    k_values: List[int]
    total_queries: int
    mean_mrr: float
    aggregate_by_k: Dict[int, KMetricSummary]
    cases: List[RetrievalEvalCaseResult]


class ClaimJudgment(BaseModel):
    """Structured judgment for a single claim in an answer."""

    claim: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    evidence: str = ""


class FaithfulnessEvalResult(BaseModel):
    """Structured faithfulness evaluation result for one answer."""

    evaluation_id: str
    query_id: str
    metric_name: str = "faithfulness"
    score: float
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    claims: List[ClaimJudgment] = Field(default_factory=list)
    judge_status: Literal["ok", "malformed_response", "provider_error"] = "ok"
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime


class AnswerRelevancyEvalResult(BaseModel):
    """Structured answer relevancy evaluation result for one answer."""

    evaluation_id: str
    query_id: str
    metric_name: str = "answer_relevancy"
    score: float
    addresses_question: bool
    irrelevant_statements: List[str] = Field(default_factory=list)
    reasoning: str = ""
    judge_status: Literal["ok", "malformed_response", "provider_error"] = "ok"
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime


class LatencyMetricSummary(BaseModel):
    """Statistical latency summary for a benchmarked operation."""

    operation: str
    count: int
    avg_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    failures: int = 0
    timeouts: int = 0
    execution_mode: Literal["mocked", "real"] = "mocked"


class PerformanceBenchmarkResult(BaseModel):
    """Complete performance benchmark report."""

    benchmark_id: str
    timestamp: datetime
    execution_mode: Literal["mocked", "real"]
    metrics: List[LatencyMetricSummary]


class EvaluationCaseReport(BaseModel):
    """Combined per-query evaluation entry."""

    query_id: str
    query: str
    answer: str
    faithfulness: FaithfulnessEvalResult
    answer_relevancy: AnswerRelevancyEvalResult


class EvaluationRunRequest(BaseModel):
    """Request to run the RAG evaluation suite."""

    k_values: List[int] = Field(default_factory=lambda: [3, 5, 10])
    search_mode: str = "hybrid"
    use_mock_judge: bool = True
    provider: Optional[str] = None
    include_performance: bool = True


class EvaluationReport(BaseModel):
    """Complete persisted Module 14 RAG evaluation report."""

    evaluation_id: str
    dataset_id: str
    timestamp: datetime
    execution_mode: Literal["mocked", "live_llm"]
    configuration: Dict[str, Any]
    retrieval: RetrievalEvalSummary
    aggregate_faithfulness: float
    aggregate_answer_relevancy: float
    cases: List[EvaluationCaseReport]
    performance: Optional[PerformanceBenchmarkResult] = None
    limitations: List[str] = Field(default_factory=list)


class EvaluationHistoryItem(BaseModel):
    """Lightweight summary item for evaluation history listings."""

    evaluation_id: str
    dataset_id: str
    timestamp: datetime
    execution_mode: str
    mean_precision_at_5: float
    mean_recall_at_5: float
    aggregate_faithfulness: float
    aggregate_answer_relevancy: float
