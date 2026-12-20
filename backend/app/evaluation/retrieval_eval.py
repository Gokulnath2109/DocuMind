"""Multi-K chunk-level and document-level retrieval evaluation."""

from typing import Callable, Dict, List, Sequence

from app.evaluation.schemas import (
    EvalDataset,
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


def evaluate_retrieval_dataset(
    dataset: EvalDataset,
    retriever: RetrieverFn,
    k_values: Sequence[int] = (3, 5, 10),
) -> RetrievalEvalSummary:
    """Evaluate retrieval across multiple K values at both chunk and document levels."""
    sorted_ks = sorted({int(k) for k in k_values if int(k) > 0})
    if not sorted_ks:
        sorted_ks = [3, 5, 10]
    max_k = max(sorted_ks)

    cases: List[RetrievalEvalCaseResult] = []

    for qcase in dataset.queries:
        results = list(retriever(qcase.query, max_k))
        retrieved_chunk_ids = _dedupe_order([r.chunk_id for r in results])
        retrieved_doc_ids = _dedupe_order([r.document_id for r in results])

        expected_chunks = set(qcase.expected_chunk_ids)
        expected_docs = set(qcase.expected_document_ids)
        chunk_grades: Dict[str, float] = {cid: 1.0 for cid in expected_chunks}

        mrr_val = round(reciprocal_rank(retrieved_chunk_ids, expected_chunks), 6)
        metrics_by_k: Dict[int, KMetricSummary] = {}

        for k in sorted_ks:
            c_prec = round(precision_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
            c_rec = round(recall_at_k(retrieved_chunk_ids, expected_chunks, k), 6)
            d_prec = round(precision_at_k(retrieved_doc_ids, expected_docs, k), 6)
            d_rec = round(recall_at_k(retrieved_doc_ids, expected_docs, k), 6)
            ndcg_val = round(ndcg_at_k(retrieved_chunk_ids, chunk_grades, k), 6)
            metrics_by_k[k] = KMetricSummary(
                k=k,
                chunk_precision=c_prec,
                chunk_recall=c_rec,
                document_precision=d_prec,
                document_recall=d_rec,
                ndcg=ndcg_val,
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
        aggregate_by_k[k] = KMetricSummary(
            k=k,
            chunk_precision=round(sum(c.metrics_by_k[k].chunk_precision for c in cases) / n, 6),
            chunk_recall=round(sum(c.metrics_by_k[k].chunk_recall for c in cases) / n, 6),
            document_precision=round(sum(c.metrics_by_k[k].document_precision for c in cases) / n, 6),
            document_recall=round(sum(c.metrics_by_k[k].document_recall for c in cases) / n, 6),
            ndcg=round(sum(c.metrics_by_k[k].ndcg for c in cases) / n, 6),
        )

    return RetrievalEvalSummary(
        k_values=sorted_ks,
        total_queries=len(cases),
        mean_mrr=round(sum(c.mrr for c in cases) / n, 6),
        aggregate_by_k=aggregate_by_k,
        cases=cases,
    )
