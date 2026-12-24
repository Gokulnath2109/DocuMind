"""RAG evaluation orchestrator, deterministic mock judge/retriever, and JSON report persistence."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import AsyncIterator, Dict, List, Optional, Sequence
import uuid

from app.core.query_understanding import parse_query_intent
from app.evaluation.citation_eval import evaluate_citations_and_refusal
from app.evaluation.datasets import DEFAULT_RAG_EVAL_DATASET, EVAL_DATASETS_BY_ID, get_eval_dataset
from app.evaluation.faithfulness_eval import FaithfulnessEvaluator
from app.evaluation.performance_benchmark import (
    build_benchmark_report,
    measure_async_operation,
    measure_concurrent_async,
    measure_sync_operation,
)
from app.evaluation.relevancy_eval import AnswerRelevancyEvaluator
from app.evaluation.retrieval_eval import evaluate_retrieval_dataset
from app.evaluation.schemas import (
    EvalDataset,
    EvaluationCaseReport,
    EvaluationHistoryItem,
    EvaluationReport,
    EvaluationRunRequest,
)
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)
from app.schemas.retrieval import RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService


class DeterministicEvalJudgeProvider(BaseLLMProvider):
    """Deterministic local judge provider used when running mocked evaluations."""

    provider_name = "mock-judge"

    @property
    def model_name(self) -> str:
        return "deterministic-eval-judge-v1"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        prompt = request.user_prompt
        if "Retrieved Context:" in prompt:
            context_section = prompt.split("Retrieved Context:", 1)[1].split(
                "Candidate Answer:", 1
            )[0].lower()
            answer_section = prompt.split("Candidate Answer:", 1)[1].strip()
            sentences = [s.strip() for s in answer_section.split(".") if s.strip()]
            claims = []
            for sent in sentences:
                tokens = [t.strip(",()[]:") for t in sent.lower().split() if len(t) > 4]
                hits = sum(1 for tok in tokens if tok in context_section)
                verdict = "supported" if (not tokens or hits >= max(1, len(tokens) // 3)) else "unsupported"
                claims.append(
                    {
                        "claim": sent,
                        "verdict": verdict,
                        "evidence": "Matched context tokens" if verdict == "supported" else "Not found in context",
                    }
                )
            if not claims:
                claims.append({"claim": answer_section or "(empty)", "verdict": "unsupported", "evidence": ""})
            return LLMGenerationResponse(
                text=json.dumps({"claims": claims}),
                provider=self.provider_name,
                model=self.model_name,
            )

        q_part = prompt.split("Question:", 1)[1].split("Candidate Answer:", 1)[0].lower()
        a_part = prompt.split("Candidate Answer:", 1)[1].lower()
        q_tokens = {t.strip("?,.") for t in q_part.split() if len(t) > 3}
        overlap = sum(1 for tok in q_tokens if tok in a_part)
        score = min(1.0, round(0.5 + 0.5 * (overlap / max(1, len(q_tokens))), 3)) if q_tokens else 0.0
        if "do not contain" in a_part or "insufficient" in a_part:
            score = 0.85
        return LLMGenerationResponse(
            text=json.dumps(
                {
                    "score": score,
                    "addresses_question": score >= 0.5,
                    "irrelevant_statements": [],
                    "reasoning": "Deterministic token overlap check.",
                }
            ),
            provider=self.provider_name,
            model=self.model_name,
        )

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(text="Deterministic ", done=False)
        yield LLMStreamChunk(text="stream chunk.", done=True, finish_reason="STOP")


def _dataset_keyword_retriever(dataset: EvalDataset):
    """Deterministic in-memory retriever over EvalDataset respecting Module 3 structural constraints."""
    doc_titles = {d.document_id: d.title.lower() for d in dataset.documents}

    def _retrieve(query: str, top_k: int) -> Sequence[RetrievedChunk]:
        intent = parse_query_intent(query)
        q_tokens = {t.strip("?,.").lower() for t in query.split() if len(t.strip("?,.")) > 2}
        scored: List[tuple[float, RetrievedChunk]] = []
        for chunk in dataset.chunks:
            meta = chunk.source_metadata or {}
            # Enforce explicit structural constraints in deterministic benchmark retriever
            if intent.explicit_chapter_number is not None and str(meta.get("chapter_number") or "") != intent.explicit_chapter_number:
                continue
            if intent.explicit_section_number is not None and str(meta.get("section_number") or "") != intent.explicit_section_number:
                continue
            if intent.explicit_subsection_number is not None and str(meta.get("subsection_number") or "") != intent.explicit_subsection_number:
                continue
            if intent.explicit_page_number is not None:
                p_no = meta.get("page_number")
                p_nos = meta.get("page_numbers") or []
                if p_no != intent.explicit_page_number and intent.explicit_page_number not in p_nos:
                    continue
            if "python book" in query.lower() and "py" not in doc_titles.get(chunk.document_id, ""):
                continue
            if "ml book" in query.lower() and "ml" not in doc_titles.get(chunk.document_id, ""):
                continue

            c_lower = chunk.content.lower()
            hits = sum(1 for tok in q_tokens if tok in c_lower)
            if hits == 0 and not intent.has_parsed_hard_constraints:
                continue
            score = round(min(0.99, 0.35 + 0.15 * hits), 4)
            scored.append(
                (
                    score,
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        similarity_score=score,
                        content_type="text",
                        source_metadata=dict(meta),
                    ),
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    return _retrieve


class JsonEvaluationRepository:
    """Thread-safe JSON persistence for Module 14 evaluation reports."""

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self._lock = threading.Lock()

    def save(self, report: EvaluationReport) -> EvaluationReport:
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._dir / f"{report.evaluation_id}.json"
            tmp = self._dir / f"{report.evaluation_id}.json.tmp"
            tmp.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(path)
        return report

    def get(
        self, evaluation_id: str, *, owner_id: Optional[str] = None
    ) -> Optional[EvaluationReport]:
        safe_id = Path(evaluation_id).name
        path = self._dir / f"{safe_id}.json"
        if not path.is_file():
            return None
        report = EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))
        if owner_id is not None and report.owner_id != owner_id:
            return None
        return report

    def list_history(
        self, limit: int = 20, *, owner_id: Optional[str] = None
    ) -> List[EvaluationHistoryItem]:
        if not self._dir.is_dir():
            return []
        reports: List[EvaluationReport] = []
        for p in self._dir.glob("*.json"):
            try:
                rep = EvaluationReport.model_validate_json(p.read_text(encoding="utf-8"))
                if owner_id is not None and rep.owner_id != owner_id:
                    continue
                reports.append(rep)
            except Exception:
                continue
        reports.sort(key=lambda r: r.timestamp, reverse=True)
        items: List[EvaluationHistoryItem] = []
        for r in reports[:limit]:
            m5 = r.retrieval.aggregate_by_k.get(5) or next(
                iter(r.retrieval.aggregate_by_k.values())
            )
            items.append(
                EvaluationHistoryItem(
                    evaluation_id=r.evaluation_id,
                    dataset_id=r.dataset_id,
                    timestamp=r.timestamp,
                    execution_mode=r.execution_mode,
                    mean_precision_at_5=m5.chunk_precision,
                    mean_recall_at_5=m5.chunk_recall,
                    aggregate_faithfulness=r.aggregate_faithfulness,
                    aggregate_answer_relevancy=r.aggregate_answer_relevancy,
                    aggregate_citation_correctness=r.aggregate_citation_correctness,
                    judge_failure_count=r.judge_failure_count,
                )
            )
        return items


class RAGEvaluationRunner:
    """Orchestrates retrieval, faithfulness, relevancy, and benchmark evaluation."""

    def __init__(
        self,
        judge_provider: Optional[BaseLLMProvider] = None,
        repository: Optional[JsonEvaluationRepository] = None,
        retrieval_service: Optional[RetrievalService] = None,
        owner_id: Optional[str] = None,
    ) -> None:
        self._judge_provider = judge_provider or DeterministicEvalJudgeProvider()
        self._repository = repository
        self._retrieval_service = retrieval_service
        self._owner_id = owner_id

    async def run(
        self,
        request: Optional[EvaluationRunRequest] = None,
        *,
        dataset: Optional[EvalDataset] = None,
        execution_mode: str = "mocked",
    ) -> EvaluationReport:
        """Execute full RAG evaluation and optionally persist the report."""
        req = request or EvaluationRunRequest()
        active_dataset = dataset or get_eval_dataset(req.dataset_id)
        use_real_retrieval = bool(
            self._retrieval_service is not None and req.use_real_retrieval
        )
        base_retriever = (
            self._build_real_retriever(req)
            if use_real_retrieval
            else _dataset_keyword_retriever(active_dataset)
        )
        captured_chunks: Dict[str, List[RetrievedChunk]] = {}

        def retriever(query: str, top_k: int) -> Sequence[RetrievedChunk]:
            results = list(base_retriever(query, top_k))
            captured_chunks[query] = results
            return results

        ground_truth_available = True
        unavailable_reason: Optional[str] = None
        if use_real_retrieval:
            if active_dataset.dataset_id in EVAL_DATASETS_BY_ID or not any(
                q.expected_chunk_ids for q in active_dataset.queries
            ):
                ground_truth_available = False
                unavailable_reason = (
                    "Built-in static dataset chunk/document IDs do not map to live user-uploaded "
                    "Qdrant UUIDs; chunk relevance metrics (Precision@K, Recall@K, HitRate@K, MAP@K, "
                    "MRR, nDCG) are marked unavailable. Structural constraint accuracy and answer-level "
                    "evaluations remain active."
                )

        retrieval_summary = evaluate_retrieval_dataset(
            dataset=active_dataset,
            retriever=retriever,
            k_values=req.k_values,
            ground_truth_available=ground_truth_available,
            unavailable_reason=unavailable_reason,
        )

        faith_eval = FaithfulnessEvaluator(self._judge_provider)
        rel_eval = AnswerRelevancyEvaluator(self._judge_provider)
        chunk_map: Dict[str, str] = {c.chunk_id: c.content for c in active_dataset.chunks}
        case_reports: List[EvaluationCaseReport] = []
        judge_failures = 0
        failed_case_ids: List[str] = []

        for qcase, ret_case in zip(active_dataset.queries, retrieval_summary.cases):
            raw_results = captured_chunks.get(qcase.query)
            if raw_results is not None:
                contexts = [r.content for r in raw_results]
            else:
                contexts = [
                    chunk_map[cid] for cid in ret_case.retrieved_chunk_ids if cid in chunk_map
                ]
            answer = qcase.candidate_answer or qcase.reference_answer
            f_res = await faith_eval.evaluate(
                query_id=qcase.query_id,
                question=qcase.query,
                answer=answer,
                contexts=contexts,
            )
            r_res = await rel_eval.evaluate(
                query_id=qcase.query_id,
                question=qcase.query,
                answer=answer,
            )
            c_res = evaluate_citations_and_refusal(
                answer=answer,
                contexts=contexts,
                expect_insufficient_context=qcase.expect_insufficient_context,
            )

            reasons: List[str] = []
            if f_res.judge_status != "ok":
                judge_failures += 1
                reasons.append(f"faithfulness_judge_{f_res.judge_status}")
            elif f_res.score < 0.5:
                reasons.append(f"low_faithfulness ({f_res.score:.2f})")
            if r_res.judge_status != "ok":
                judge_failures += 1
                reasons.append(f"relevancy_judge_{r_res.judge_status}")
            elif r_res.score < 0.5:
                reasons.append(f"low_relevancy ({r_res.score:.2f})")
            if ground_truth_available and qcase.expected_chunk_ids and ret_case.mrr == 0.0:
                reasons.append("no_expected_chunk_retrieved")
            if c_res.insufficient_context_correct is False:
                reasons.append("failed_insufficient_context_refusal")
            if c_res.invalid_citations:
                reasons.append(f"invalid_citations={c_res.invalid_citations}")

            passed = len(reasons) == 0
            if not passed:
                failed_case_ids.append(qcase.query_id)

            case_reports.append(
                EvaluationCaseReport(
                    query_id=qcase.query_id,
                    query=qcase.query,
                    category=qcase.category,
                    answer=answer,
                    faithfulness=f_res,
                    answer_relevancy=r_res,
                    citation=c_res,
                    passed=passed,
                    failure_reasons=reasons,
                )
            )

        valid_faith = [c.faithfulness.score for c in case_reports if c.faithfulness.judge_status == "ok"]
        valid_rel = [c.answer_relevancy.score for c in case_reports if c.answer_relevancy.judge_status == "ok"]
        agg_faith = round(sum(valid_faith) / len(valid_faith), 6) if valid_faith else 0.0
        agg_rel = round(sum(valid_rel) / len(valid_rel), 6) if valid_rel else 0.0

        cite_correct_vals = [c.citation.citation_correctness for c in case_reports if c.citation is not None]
        cite_cov_vals = [c.citation.citation_coverage for c in case_reports if c.citation is not None]
        insuff_vals = [
            1.0 if c.citation.insufficient_context_correct else 0.0
            for c in case_reports
            if c.citation is not None and c.citation.insufficient_context_correct is not None
        ]
        agg_cite_correct = round(sum(cite_correct_vals) / len(cite_correct_vals), 6) if cite_correct_vals else None
        agg_cite_cov = round(sum(cite_cov_vals) / len(cite_cov_vals), 6) if cite_cov_vals else None
        insuff_acc = round(sum(insuff_vals) / len(insuff_vals), 6) if insuff_vals else None

        perf_report = None
        if req.include_performance:
            ret_exec_mode = "real" if use_real_retrieval else "mocked"
            judge_exec_mode = "real" if execution_mode == "live_llm" else "mocked"
            ret_metric = measure_sync_operation(
                "retrieval_search",
                lambda: retriever(active_dataset.queries[0].query, 5),
                iterations=5,
                warmup_iterations=1,
                measure_memory=True,
                execution_mode=ret_exec_mode,
            )
            judge_metric = await measure_async_operation(
                "judge_evaluation",
                lambda: self._judge_provider.generate(
                    LLMGenerationRequest(
                        system_prompt="Return JSON.",
                        user_prompt="Question:\nTest\nCandidate Answer:\nTest.",
                    )
                ),
                iterations=3,
                execution_mode=judge_exec_mode,
            )
            concurrent_metric = await measure_concurrent_async(
                "concurrent_judge_eval",
                lambda: self._judge_provider.generate(
                    LLMGenerationRequest(
                        system_prompt="Return JSON.",
                        user_prompt="Question:\nTest\nCandidate Answer:\nTest.",
                    )
                ),
                total_requests=6,
                concurrency=3,
                execution_mode=judge_exec_mode,
            )
            perf_report = build_benchmark_report(
                [ret_metric, judge_metric, concurrent_metric],
                execution_mode="real" if (use_real_retrieval or execution_mode == "live_llm") else "mocked",
            )

        mode_label = "live_llm" if execution_mode == "live_llm" else "mocked"
        limitations = []
        if not use_real_retrieval:
            limitations.append(
                "Evaluation retrieval used deterministic in-memory dataset matching; "
                "set use_real_retrieval=true to query production Qdrant via RetrievalService."
            )
        elif not ground_truth_available and unavailable_reason:
            limitations.append(unavailable_reason)
        if mode_label == "mocked":
            limitations.append(
                "Mocked judge uses deterministic outputs; live LLM judge scores require real provider credentials."
            )
        if judge_failures > 0:
            limitations.append(
                f"{judge_failures} judge evaluation call(s) failed or returned malformed JSON and were excluded from averages."
            )

        report = EvaluationReport(
            evaluation_id=str(uuid.uuid4()),
            owner_id=self._owner_id,
            dataset_id=active_dataset.dataset_id,
            timestamp=datetime.now(timezone.utc),
            execution_mode=mode_label,
            configuration={
                "k_values": req.k_values,
                "search_mode": req.search_mode,
                "retrieval_mode": "real_retrieval_service" if use_real_retrieval else "dataset_keyword_retriever",
                "use_real_retrieval": use_real_retrieval,
                "metadata_aware": req.metadata_aware,
                "rerank": req.rerank,
                "deduplicate": req.deduplicate,
                "select_context": req.select_context,
                "owner_scoped": self._owner_id is not None,
                "dataset_version": active_dataset.version,
                "judge_provider": self._judge_provider.provider_name,
                "judge_model": self._judge_provider.model_name,
            },
            retrieval=retrieval_summary,
            aggregate_faithfulness=agg_faith,
            aggregate_answer_relevancy=agg_rel,
            aggregate_citation_correctness=agg_cite_correct,
            aggregate_citation_coverage=agg_cite_cov,
            insufficient_context_accuracy=insuff_acc,
            judge_failure_count=judge_failures,
            failed_cases=failed_case_ids,
            cases=case_reports,
            performance=perf_report,
            limitations=limitations,
        )

        if self._repository is not None:
            self._repository.save(report)
        return report

    def _build_real_retriever(self, req: EvaluationRunRequest):
        """Build a retriever callable backed by the production RetrievalService."""
        if self._retrieval_service is None:
            raise RuntimeError("RetrievalService is required when use_real_retrieval is True.")

        def _retrieve(query: str, top_k: int) -> Sequence[RetrievedChunk]:
            resp = self._retrieval_service.search(
                RetrievalSearchRequest(
                    query=query,
                    search_mode=req.search_mode,
                    top_k=top_k,
                    rerank=req.rerank,
                    deduplicate=req.deduplicate,
                    select_context=req.select_context,
                    metadata_aware=req.metadata_aware,
                ),
                owner_id=self._owner_id,
            )
            return resp.results

        return _retrieve
