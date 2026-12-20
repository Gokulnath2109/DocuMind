"""RAG evaluation orchestrator, deterministic mock judge/retriever, and JSON report persistence."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import AsyncIterator, Dict, List, Optional, Sequence
import uuid

from app.evaluation.datasets import DEFAULT_RAG_EVAL_DATASET
from app.evaluation.faithfulness_eval import FaithfulnessEvaluator
from app.evaluation.performance_benchmark import (
    build_benchmark_report,
    measure_async_operation,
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
from app.schemas.retrieval import RetrievedChunk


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
    """Deterministic in-memory retriever over EvalDataset for reproducible CI evaluation."""

    def _retrieve(query: str, top_k: int) -> Sequence[RetrievedChunk]:
        q_tokens = {t.strip("?,.").lower() for t in query.split() if len(t.strip("?,.")) > 2}
        scored: List[tuple[float, RetrievedChunk]] = []
        for chunk in dataset.chunks:
            c_lower = chunk.content.lower()
            hits = sum(1 for tok in q_tokens if tok in c_lower)
            if hits == 0:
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
                        source_metadata=dict(chunk.source_metadata),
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

    def get(self, evaluation_id: str) -> Optional[EvaluationReport]:
        safe_id = Path(evaluation_id).name
        path = self._dir / f"{safe_id}.json"
        if not path.is_file():
            return None
        return EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))

    def list_history(self, limit: int = 20) -> List[EvaluationHistoryItem]:
        if not self._dir.is_dir():
            return []
        reports: List[EvaluationReport] = []
        for p in self._dir.glob("*.json"):
            try:
                reports.append(EvaluationReport.model_validate_json(p.read_text(encoding="utf-8")))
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
                )
            )
        return items


class RAGEvaluationRunner:
    """Orchestrates retrieval, faithfulness, relevancy, and benchmark evaluation."""

    def __init__(
        self,
        judge_provider: Optional[BaseLLMProvider] = None,
        repository: Optional[JsonEvaluationRepository] = None,
    ) -> None:
        self._judge_provider = judge_provider or DeterministicEvalJudgeProvider()
        self._repository = repository

    async def run(
        self,
        request: Optional[EvaluationRunRequest] = None,
        *,
        dataset: EvalDataset = DEFAULT_RAG_EVAL_DATASET,
        execution_mode: str = "mocked",
    ) -> EvaluationReport:
        """Execute full RAG evaluation and optionally persist the report."""
        req = request or EvaluationRunRequest()
        retriever = _dataset_keyword_retriever(dataset)
        retrieval_summary = evaluate_retrieval_dataset(
            dataset=dataset,
            retriever=retriever,
            k_values=req.k_values,
        )

        faith_eval = FaithfulnessEvaluator(self._judge_provider)
        rel_eval = AnswerRelevancyEvaluator(self._judge_provider)
        chunk_map: Dict[str, str] = {c.chunk_id: c.content for c in dataset.chunks}
        case_reports: List[EvaluationCaseReport] = []

        for qcase, ret_case in zip(dataset.queries, retrieval_summary.cases):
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
            case_reports.append(
                EvaluationCaseReport(
                    query_id=qcase.query_id,
                    query=qcase.query,
                    answer=answer,
                    faithfulness=f_res,
                    answer_relevancy=r_res,
                )
            )

        n = len(case_reports) or 1
        agg_faith = round(sum(c.faithfulness.score for c in case_reports) / n, 6)
        agg_rel = round(sum(c.answer_relevancy.score for c in case_reports) / n, 6)

        perf_report = None
        if req.include_performance:
            ret_metric = measure_sync_operation(
                "retrieval_search",
                lambda: retriever(dataset.queries[0].query, 5),
                iterations=5,
                execution_mode="mocked",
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
                execution_mode="mocked",
            )
            perf_report = build_benchmark_report(
                [ret_metric, judge_metric],
                execution_mode="mocked",
            )

        mode_label = "live_llm" if execution_mode == "live_llm" else "mocked"
        report = EvaluationReport(
            evaluation_id=str(uuid.uuid4()),
            dataset_id=dataset.dataset_id,
            timestamp=datetime.now(timezone.utc),
            execution_mode=mode_label,
            configuration={
                "k_values": req.k_values,
                "search_mode": req.search_mode,
                "judge_provider": self._judge_provider.provider_name,
                "judge_model": self._judge_provider.model_name,
            },
            retrieval=retrieval_summary,
            aggregate_faithfulness=agg_faith,
            aggregate_answer_relevancy=agg_rel,
            cases=case_reports,
            performance=perf_report,
            limitations=[
                "Mocked evaluation uses deterministic in-memory retrieval and judge outputs; "
                "live LLM scores require real provider credentials."
            ]
            if mode_label == "mocked"
            else [],
        )

        if self._repository is not None:
            self._repository.save(report)
        return report
