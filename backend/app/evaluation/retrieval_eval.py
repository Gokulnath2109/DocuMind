"""Multi-K retrieval, structural constraint, and context-quality evaluation."""

import hashlib
from typing import Callable, Dict, List, Optional, Sequence, Set

from app.evaluation.schemas import (
    EvalDataset,
    EvalQueryCase,
    KMetricSummary,
    RetrievalEvalCaseResult,
    RetrievalEvalSummary,
)
from app.schemas.retrieval import RetrievedChunk
from app.services.evaluation_service import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RetrieverFn = Callable[[str, int], Sequence[RetrievedChunk]]


def _dedupe_order(values: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(values))


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K unique results, else 0.0."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_order(retrieved_ids)[:k]
    return 1.0 if any(cid in relevant_ids for cid in top_k) else 0.0


def average_precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    """Average Precision@K over unique retrieved items."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_order(retrieved_ids)[:k]
    hits = 0
    prec_sum = 0.0
    for idx, cid in enumerate(top_k, start=1):
        if cid in relevant_ids:
            hits += 1
            prec_sum += hits / idx
    denom = min(len(relevant_ids), k)
    return prec_sum / denom if denom > 0 else 0.0


def _matches_structural_expectations(
    chunk: RetrievedChunk,
    qcase: EvalQueryCase,
) -> bool:
    meta = chunk.source_metadata or {}
    if qcase.expected_chapter_number is not None:
        if str(meta.get("chapter_number") or "") != qcase.expected_chapter_number:
            return False
    if qcase.expected_section_number is not None:
        if str(meta.get("section_number") or "") != qcase.expected_section_number:
            return False
    if qcase.expected_subsection_number is not None:
        if str(meta.get("subsection_number") or "") != qcase.expected_subsection_number:
            return False
    if qcase.expected_page_number is not None:
        p_num = meta.get("page_number")
        p_nums = meta.get("page_numbers") or []
        if p_num != qcase.expected_page_number and qcase.expected_page_number not in p_nums:
            return False
    return True


def evaluate_retrieval_dataset(
    dataset: EvalDataset,
    retriever: RetrieverFn,
    k_values: Sequence[int] = (3, 5, 10),
    *,
    ground_truth_available: bool = True,
    unavailable_reason: Optional[str] = None,
) -> RetrievalEvalSummary:
    """Evaluate retrieval, context quality, and structural constraints across multiple K values."""
    sorted_ks = sorted({int(k) for k in k_values if int(k) > 0})
    if not sorted_ks:
        sorted_ks = [3, 5, 10]
    max_k = max(sorted_ks)

    cases: List[RetrievalEvalCaseResult] = []
    constraint_checks: List[bool] = []
    scope_violations = 0
    total_retrieved_for_scope = 0
    duplicate_chunks = 0
    total_context_chunks = 0
    irrelevant_chunks = 0
    utilized_queries = 0

    for qcase in dataset.queries:
        results = list(retriever(qcase.query, max_k))
        retrieved_chunk_ids = _dedupe_order([r.chunk_id for r in results])
        retrieved_doc_ids = _dedupe_order([r.document_id for r in results])

        expected_chunks = set(qcase.expected_chunk_ids)
        expected_docs = set(qcase.expected_document_ids)
        chunk_grades: Dict[str, float] = {cid: 1.0 for cid in expected_chunks}

        # Context quality signals
        seen_hashes: Set[str] = set()
        for r in results:
            total_context_chunks += 1
            norm = " ".join(r.content.lower().split())
            h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                duplicate_chunks += 1
            else:
                seen_hashes.add(h)
            if expected_chunks and r.chunk_id not in expected_chunks:
                irrelevant_chunks += 1

        if ground_truth_available and expected_chunks and any(cid in expected_chunks for cid in retrieved_chunk_ids):
            utilized_queries += 1

        if ground_truth_available and expected_docs:
            for r in results:
                total_retrieved_for_scope += 1
                if r.document_id not in expected_docs:
                    scope_violations += 1

        has_constraint = any(
            v is not None
            for v in (
                qcase.expected_chapter_number,
                qcase.expected_section_number,
                qcase.expected_subsection_number,
                qcase.expected_page_number,
            )
        )
        if has_constraint:
            if qcase.expect_insufficient_context:
                constraint_checks.append(len(results) == 0)
            else:
                constraint_checks.append(
                    bool(results) and all(_matches_structural_expectations(r, qcase) for r in results)
                )

        mrr_val = round(reciprocal_rank(retrieved_chunk_ids, expected_chunks), 6) if ground_truth_available else None
        metrics_by_k: Dict[int, KMetricSummary] = {}

        for k in sorted_ks:
            if ground_truth_available:
                c_prec = round(precision_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
                c_rec = round(recall_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
                d_prec = round(precision_at_k(retrieved_doc_ids, expected_docs, k), 6)
                d_rec = round(recall_at_k(retrieved_doc_ids, expected_docs, k), 6)
                ndcg_val = round(ndcg_at_k(retrieved_chunk_ids, chunk_grades, k), 6)
                hr_val = round(hit_rate_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
                map_val = round(average_precision_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
            else:
                c_prec = c_rec = d_prec = d_rec = ndcg_val = hr_val = map_val = None
            metrics_by_k[k] = KMetricSummary(
                k=k,
                chunk_precision=c_prec,
                chunk_recall=c_rec,
                document_precision=d_prec,
                document_recall=d_rec,
                ndcg=ndcg_val,
                hit_rate=hr_val,
                map_score=map_val,
                context_precision=c_prec,
                context_recall=c_rec,
            )

        cases.append(
            RetrievalEvalCaseResult(
                query_id=qcase.query_id,
                query=qcase.query,
                retrieved_chunk_ids=retrieved_chunk_ids,
                retrieved_document_ids=retrieved_doc_ids,
                expected_chunk_ids=list(qcase.expected_chunk_ids),
                expected_document_ids=list(qcase.expected_document_ids),
                mrr=mrr_val,
                metrics_by_k=metrics_by_k,
            )
        )

    n = len(cases) or 1
    aggregate_by_k: Dict[int, KMetricSummary] = {}
    for k in sorted_ks:
        if ground_truth_available:
            aggregate_by_k[k] = KMetricSummary(
                k=k,
                chunk_precision=round(sum(c.metrics_by_k[k].chunk_precision or 0.0 for c in cases) / n, 6),
                chunk_recall=round(sum(c.metrics_by_k[k].chunk_recall or 0.0 for c in cases) / n, 6),
                document_precision=round(sum(c.metrics_by_k[k].document_precision or 0.0 for c in cases) / n, 6),
                document_recall=round(sum(c.metrics_by_k[k].document_recall or 0.0 for c in cases) / n, 6),
                ndcg=round(sum(c.metrics_by_k[k].ndcg or 0.0 for c in cases) / n, 6),
                hit_rate=round(sum(c.metrics_by_k[k].hit_rate or 0.0 for c in cases) / n, 6),
                map_score=round(sum(c.metrics_by_k[k].map_score or 0.0 for c in cases) / n, 6),
                context_precision=round(sum(c.metrics_by_k[k].context_precision or 0.0 for c in cases) / n, 6),
                context_recall=round(sum(c.metrics_by_k[k].context_recall or 0.0 for c in cases) / n, 6),
            )
        else:
            aggregate_by_k[k] = KMetricSummary(
                k=k,
                chunk_precision=None,
                chunk_recall=None,
                document_precision=None,
                document_recall=None,
                ndcg=None,
                hit_rate=None,
                map_score=None,
                context_precision=None,
                context_recall=None,
            )

    labelled_queries = sum(1 for q in dataset.queries if q.expected_chunk_ids) or 1
    constraint_acc: Optional[float] = (
        round(sum(1 for ok in constraint_checks if ok) / len(constraint_checks), 6)
        if constraint_checks
        else None
    )

    return RetrievalEvalSummary(
        k_values=sorted_ks,
        total_queries=len(cases),
        ground_truth_available=ground_truth_available,
        unavailable_reason=unavailable_reason if not ground_truth_available else None,
        mean_mrr=round(sum(c.mrr or 0.0 for c in cases) / n, 6) if ground_truth_available else None,
        constraint_accuracy=constraint_acc,
        document_scope_violation_rate=(
            (
                round(scope_violations / total_retrieved_for_scope, 6)
                if total_retrieved_for_scope > 0
                else 0.0
            )
            if ground_truth_available
            else None
        ),
        duplicate_context_rate=(
            round(duplicate_chunks / total_context_chunks, 6)
            if total_context_chunks > 0
            else 0.0
        ),
        irrelevant_context_rate=(
            (
                round(irrelevant_chunks / total_context_chunks, 6)
                if total_context_chunks > 0
                else 0.0
            )
            if ground_truth_available
            else None
        ),
        context_utilization=(
            round(utilized_queries / labelled_queries, 6)
            if ground_truth_available
            else None
        ),
        aggregate_by_k=aggregate_by_k,
        cases=cases,
    )
