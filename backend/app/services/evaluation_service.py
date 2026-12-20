"""Retrieval evaluation metrics (Precision@K, Recall@K, MRR, NDCG@K)."""

import math
from typing import Dict, List, Optional, Sequence, Set

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.evaluation import (
    EvaluationRequest,
    EvaluationResponse,
    QueryEvaluationMetrics,
)
from app.schemas.retrieval import RetrievalSearchRequest
from app.services.retrieval_service import RetrievalService


def _dedupe_preserve_order(items: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(items))


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    """Fraction of top-K unique retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    """Fraction of all relevant items retrieved within top-K unique results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
) -> float:
    """1 / rank of the first relevant item (1-based), or 0.0 if none found."""
    for idx, cid in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if cid in relevant_ids:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K over unique retrieved items."""
    if k <= 0 or not relevance_grades:
        return 0.0

    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for idx, cid in enumerate(top_k, start=1):
        rel = relevance_grades.get(cid, 0.0)
        if rel > 0.0:
            dcg += rel / math.log2(idx + 1)

    ideal_rels = sorted((r for r in relevance_grades.values() if r > 0.0), reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


class EvaluationService:
    """Runs repeatable, read-only retrieval evaluation over explicit ground truth."""

    def __init__(self, retrieval_service: RetrievalService) -> None:
        self._retrieval_service = retrieval_service

    def evaluate(
        self,
        request: EvaluationRequest,
        owner_id: Optional[str] = None,
    ) -> EvaluationResponse:
        """Execute retrieval for each ground-truth case and aggregate IR metrics."""
        if not request.cases:
            raise AppError(
                code="INVALID_EVALUATION_REQUEST",
                message="Evaluation request must include at least one query case.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if request.k < 1 or request.k > 50:
            raise AppError(
                code="INVALID_TOP_K",
                message="Evaluation k must be between 1 and 50.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        case_results: List[QueryEvaluationMetrics] = []
        effective_mode = request.search_mode or "semantic"

        for case in request.cases:
            grades: Dict[str, float]
            if case.relevance_grades is not None:
                grades = {cid: float(g) for cid, g in case.relevance_grades.items()}
                relevant_set = {cid for cid, g in grades.items() if g > 0.0}
            else:
                relevant_set = set(case.relevant_chunk_ids)
                grades = {cid: 1.0 for cid in relevant_set}

            if not relevant_set:
                raise AppError(
                    code="INVALID_EVALUATION_CASE",
                    message=f"Query '{case.query}' must specify at least one relevant chunk ID.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )

            search_resp = self._retrieval_service.search(
                RetrievalSearchRequest(
                    query=case.query,
                    top_k=request.k,
                    search_mode=request.search_mode,
                    deduplicate=request.deduplicate,
                    rerank=request.rerank,
                    select_context=request.select_context,
                    filters=case.filters,
                ),
                owner_id=owner_id,
            )
            effective_mode = search_resp.search_mode
            retrieved_ids = [r.chunk_id for r in search_resp.results]

            p_k = round(precision_at_k(retrieved_ids, relevant_set, request.k), 6)
            r_k = round(recall_at_k(retrieved_ids, relevant_set, request.k), 6)
            rr = round(reciprocal_rank(retrieved_ids, relevant_set), 6)
            ndcg = round(ndcg_at_k(retrieved_ids, grades, request.k), 6)

            case_results.append(
                QueryEvaluationMetrics(
                    query=search_resp.query,
                    k=request.k,
                    retrieved_chunk_ids=retrieved_ids,
                    precision_at_k=p_k,
                    recall_at_k=r_k,
                    reciprocal_rank=rr,
                    ndcg_at_k=ndcg,
                )
            )

        n = len(case_results)
        return EvaluationResponse(
            k=request.k,
            search_mode=effective_mode,
            total_cases=n,
            mean_precision_at_k=round(sum(c.precision_at_k for c in case_results) / n, 6),
            mean_recall_at_k=round(sum(c.recall_at_k for c in case_results) / n, 6),
            mrr=round(sum(c.reciprocal_rank for c in case_results) / n, 6),
            mean_ndcg_at_k=round(sum(c.ndcg_at_k for c in case_results) / n, 6),
            cases=case_results,
        )
