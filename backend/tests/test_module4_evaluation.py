"""Module 4 – Advanced RAG Evaluation & Optimization test suite."""

import asyncio
from pathlib import Path
from typing import AsyncIterator

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import close_cached_engines, get_engine, get_session_factory
from app.evaluation.citation_eval import evaluate_citations_and_refusal
from app.evaluation.datasets import (
    ADVANCED_RAG_EVAL_DATASET,
    DEFAULT_RAG_EVAL_DATASET,
    get_eval_dataset,
)
from app.evaluation.performance_benchmark import (
    measure_concurrent_async,
    summarize_latencies,
)
from app.evaluation.retrieval_eval import (
    average_precision_at_k,
    evaluate_retrieval_dataset,
    hit_rate_at_k,
)
from app.evaluation.runner import (
    DeterministicEvalJudgeProvider,
    JsonEvaluationRepository,
    RAGEvaluationRunner,
)
from app.evaluation.schemas import EvalDataset, EvalQueryCase, EvaluationRunRequest
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)
from app.main import create_app
from app.schemas.retrieval import RetrievedChunk


def test_retrieval_metrics_hit_rate_map_constraints_and_context_quality():
    c1 = RetrievedChunk(
        chunk_id="c1",
        document_id="doc-py",
        chunk_index=0,
        content="Section 2.3 describes statements and expressions in Python.",
        similarity_score=0.95,
        source_metadata={"page_number": 30, "section_number": "2.3"},
    )
    c1_dup = RetrievedChunk(
        chunk_id="c1-dup",
        document_id="doc-py",
        chunk_index=1,
        content="Section 2.3 describes statements and expressions in Python.",
        similarity_score=0.90,
        source_metadata={"page_number": 30, "section_number": "2.3"},
    )
    c2 = RetrievedChunk(
        chunk_id="c2",
        document_id="doc-ml",
        chunk_index=0,
        content="Table of contents preface copyright",
        similarity_score=0.40,
        source_metadata={"page_number": 1, "section_number": "1.1", "is_boilerplate": True},
    )
    retrieved = [c1, c1_dup, c2]
    relevant = {"c1"}

    assert hit_rate_at_k(["c1", "c1-dup", "c2"], relevant, 3) == 1.0
    assert hit_rate_at_k(["c1", "c2"], {"missing"}, 3) == 0.0
    assert average_precision_at_k(["c1", "c1-dup", "c2"], relevant, 3) == 1.0

    case = EvalQueryCase(
        query_id="q-struct",
        query="Explain Section 2.3 in Python book.",
        category="structural_section",
        expected_document_ids=["doc-py"],
        expected_section_number="2.3",
        expected_chunk_ids=["c1"],
    )
    dataset = EvalDataset(
        dataset_id="unit-ds",
        version="1.0",
        name="Unit Dataset",
        description="Unit test dataset",
        documents=[],
        chunks=[],
        queries=[case],
    )
    summary = evaluate_retrieval_dataset(
        dataset=dataset,
        retriever=lambda _q, _k: retrieved,
        k_values=(1, 3),
    )
    assert summary.aggregate_by_k[3].hit_rate == 1.0
    assert summary.aggregate_by_k[3].map_score == 1.0
    assert summary.document_scope_violation_rate == pytest.approx(1 / 3, rel=1e-4)
    assert summary.duplicate_context_rate == pytest.approx(1 / 3, rel=1e-4)
    assert summary.irrelevant_context_rate == pytest.approx(2 / 3, rel=1e-4)
    assert summary.constraint_accuracy is not None and summary.constraint_accuracy < 1.0


def test_citation_and_insufficient_context_evaluator():
    valid = evaluate_citations_and_refusal(
        answer="Python variables bind names to objects [Source 1]. Functions are first-class objects [Source 2].",
        contexts=[
            "In Python, variables bind names to objects dynamically.",
            "Functions in Python are first-class objects that can be passed as arguments.",
        ],
        expect_insufficient_context=False,
    )
    assert valid.citation_correctness == 1.0
    assert valid.citation_coverage == 1.0
    assert valid.invalid_citations == []
    assert valid.hallucination_resistant is True

    invalid = evaluate_citations_and_refusal(
        answer="Quantum teleportation is explained here [Source 9].",
        contexts=["Python lists are mutable sequences."],
        expect_insufficient_context=False,
    )
    assert invalid.invalid_citations == [9]
    assert invalid.citation_correctness == 0.0

    refusal_ok = evaluate_citations_and_refusal(
        answer="Insufficient context in retrieved documents: no matching chunks were found.",
        contexts=[],
        expect_insufficient_context=True,
    )
    assert refusal_ok.insufficient_context_correct is True
    assert refusal_ok.citation_correctness == 1.0

    refusal_fail = evaluate_citations_and_refusal(
        answer="Quantum entanglement is definitely covered in Chapter 12.",
        contexts=[],
        expect_insufficient_context=True,
    )
    assert refusal_fail.insufficient_context_correct is False
    assert refusal_fail.citation_correctness == 0.0


def test_versioned_datasets_and_concurrent_performance_benchmarks():
    assert DEFAULT_RAG_EVAL_DATASET.dataset_id == "documind-eval-v1"
    assert ADVANCED_RAG_EVAL_DATASET.dataset_id == "documind-eval-v2"
    assert len(ADVANCED_RAG_EVAL_DATASET.queries) >= 7
    assert get_eval_dataset("documind-eval-v2").version == "2.0"

    summary = summarize_latencies(
        "unit-stage",
        [5.0, 10.0, 15.0],
        warmup_count=1,
        peak_memory_kb=24.5,
        concurrency=2,
    )
    assert summary.warmup_count == 1
    assert summary.concurrency == 2
    assert summary.peak_memory_kb == 24.5
    assert summary.qps is not None and summary.qps > 0.0

    async def _run_conc():
        async def _work():
            await asyncio.sleep(0.002)
            return True

        return await measure_concurrent_async(
            "conc-stage",
            _work,
            total_requests=4,
            concurrency=2,
        )

    conc_summary = asyncio.run(_run_conc())
    assert conc_summary.count == 4
    assert conc_summary.concurrency == 2
    assert conc_summary.qps is not None and conc_summary.qps > 0.0


def test_runner_advanced_dataset_and_judge_failure_tracking(tmp_path: Path):
    repo = JsonEvaluationRepository(directory=tmp_path)
    runner = RAGEvaluationRunner(
        repository=repo,
        judge_provider=DeterministicEvalJudgeProvider(),
    )
    report = asyncio.run(
        runner.run(
            EvaluationRunRequest(
                dataset_id="documind-eval-v2",
                k_values=[1, 3],
                use_mock_judge=True,
                include_performance=True,
            )
        )
    )
    assert report.dataset_id == "documind-eval-v2"
    assert len(report.cases) == len(ADVANCED_RAG_EVAL_DATASET.queries)
    assert report.judge_failure_count == 0
    assert report.retrieval.aggregate_by_k[3].hit_rate > 0.5
    assert report.aggregate_citation_correctness is not None
    assert report.insufficient_context_accuracy is not None

    class FailingJudge(BaseLLMProvider):
        provider_name = "failing-judge"

        @property
        def model_name(self) -> str:
            return "failing-judge-v1"

        def validate_config(self) -> None:
            return None

        async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
            raise RuntimeError("Simulated LLM judge outage")

        async def generate_stream(self, request: LLMGenerationRequest) -> AsyncIterator[LLMStreamChunk]:
            if False:
                yield LLMStreamChunk(text="")

    failing_runner = RAGEvaluationRunner(
        repository=repo,
        judge_provider=FailingJudge(),
    )
    fail_report = asyncio.run(
        failing_runner.run(
            EvaluationRunRequest(
                dataset_id="documind-eval-v1",
                k_values=[3],
                use_mock_judge=False,
                include_performance=False,
            )
        )
    )
    assert fail_report.judge_failure_count == len(fail_report.cases) * 2
    assert fail_report.aggregate_faithfulness == 0.0
    assert fail_report.aggregate_answer_relevancy == 0.0
    assert len(fail_report.failed_cases) == len(fail_report.cases)


def test_evaluation_api_datasets_and_v2_run(tmp_path: Path):
    db_file = tmp_path / "eval_m4_api.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="eval-m4-secret-" + ("x" * 64),
        auth_cookie_secure=False,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        with TestClient(app) as client:
            assert (
                client.post(
                    "/api/auth/register",
                    json={"name": "Eval M4", "email": "evalm4@example.com", "password": "Password1"},
                ).status_code
                == 201
            )
            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": "evalm4@example.com", "password": "Password1"},
                ).status_code
                == 200
            )
            headers = {"X-CSRF-Token": client.cookies.get(test_settings.auth_csrf_cookie_name)}

            ds_list = client.get("/api/evaluation/datasets")
            assert ds_list.status_code == 200
            ids = [d["dataset_id"] for d in ds_list.json()]
            assert "documind-eval-v1" in ids
            assert "documind-eval-v2" in ids

            ds_v2 = client.get("/api/evaluation/dataset?dataset_id=documind-eval-v2")
            assert ds_v2.status_code == 200
            assert ds_v2.json()["dataset_id"] == "documind-eval-v2"

            run_resp = client.post(
                "/api/evaluation/run",
                json={
                    "dataset_id": "documind-eval-v2",
                    "k_values": [1, 3],
                    "use_mock_judge": True,
                    "include_performance": True,
                },
                headers=headers,
            )
            assert run_resp.status_code == 201
            body = run_resp.json()
            assert body["dataset_id"] == "documind-eval-v2"
            assert "hit_rate" in body["retrieval"]["aggregate_by_k"]["3"]
            assert "map_score" in body["retrieval"]["aggregate_by_k"]["3"]
            assert "constraint_accuracy" in body["retrieval"]
            assert "aggregate_citation_correctness" in body
            assert body["configuration"]["retrieval_mode"] == "dataset_keyword_retriever"
    finally:
        app.dependency_overrides.clear()
        close_cached_engines()


def test_evaluation_api_real_retrieval_integration_and_owner_isolation(tmp_path: Path):
    from app.api.routes.retrieval import get_retrieval_service
    from app.schemas.retrieval import RetrievalSearchRequest, RetrievalSearchResponse

    db_file = tmp_path / "eval_real_ret.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="eval-real-ret-" + ("x" * 64),
        auth_cookie_secure=False,
    )

    recorded_calls: list[dict] = []

    class _SpyRetrievalService:
        def search(
            self,
            request: RetrievalSearchRequest,
            owner_id: str | None = None,
        ) -> RetrievalSearchResponse:
            recorded_calls.append(
                {
                    "query": request.query,
                    "search_mode": request.search_mode,
                    "top_k": request.top_k,
                    "rerank": request.rerank,
                    "deduplicate": request.deduplicate,
                    "select_context": request.select_context,
                    "metadata_aware": request.metadata_aware,
                    "owner_id": owner_id,
                }
            )
            if "chapter 99" in request.query.lower():
                results = []
            else:
                results = [
                    RetrievedChunk(
                        chunk_id="real-qdrant-c1",
                        document_id="real-doc-py",
                        chunk_index=0,
                        content="Assignment statements bind names to values in Python (Section 2.3, Page 32).",
                        similarity_score=0.92,
                        rerank_score=0.96,
                        source_metadata={
                            "page_number": 32,
                            "chapter_number": "2",
                            "section_number": "2.3",
                        },
                    )
                ]
            return RetrievalSearchResponse(
                query=request.query,
                search_mode=request.search_mode,
                top_k=request.top_k,
                total_results=len(results),
                reranked=request.rerank,
                deduplicated=request.deduplicate,
                context_selected=request.select_context,
                results=results,
            )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_retrieval_service] = lambda: _SpyRetrievalService()

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/auth/register",
                json={"name": "Real Eval User", "email": "realeval@example.com", "password": "Password1"},
            )
            assert reg.status_code == 201
            user_id = reg.json()["id"]

            login = client.post(
                "/api/auth/login",
                json={"email": "realeval@example.com", "password": "Password1"},
            )
            assert login.status_code == 200
            headers = {"X-CSRF-Token": client.cookies.get(test_settings.auth_csrf_cookie_name)}

            # 1. Default deterministic mode must NOT invoke RetrievalService
            det_resp = client.post(
                "/api/evaluation/run",
                json={
                    "dataset_id": "documind-eval-v1",
                    "k_values": [3],
                    "use_mock_judge": True,
                    "include_performance": False,
                },
                headers=headers,
            )
            assert det_resp.status_code == 201
            assert det_resp.json()["configuration"]["retrieval_mode"] == "dataset_keyword_retriever"
            assert len(recorded_calls) == 0

            # 2. Real retrieval mode MUST invoke RetrievalService with owner_id and metadata_aware=True
            real_resp = client.post(
                "/api/evaluation/run",
                json={
                    "dataset_id": "documind-eval-v2",
                    "k_values": [3],
                    "search_mode": "hybrid",
                    "use_real_retrieval": True,
                    "rerank": True,
                    "deduplicate": True,
                    "select_context": True,
                    "metadata_aware": True,
                    "use_mock_judge": True,
                    "include_performance": True,
                },
                headers=headers,
            )
            assert real_resp.status_code == 201
            body = real_resp.json()
            assert body["configuration"]["retrieval_mode"] == "real_retrieval_service"
            assert body["configuration"]["owner_scoped"] is True
            assert body["configuration"]["metadata_aware"] is True
            assert len(recorded_calls) >= len(ADVANCED_RAG_EVAL_DATASET.queries)
            assert all(call["owner_id"] == user_id for call in recorded_calls)
            assert all(call["search_mode"] == "hybrid" for call in recorded_calls)
            assert all(call["metadata_aware"] is True for call in recorded_calls)
            assert all(call["rerank"] is True for call in recorded_calls)
            assert body["performance"]["execution_mode"] == "real"
            assert body["performance"]["metrics"][0]["execution_mode"] == "real"
            assert body["retrieval"]["ground_truth_available"] is False
            assert body["retrieval"]["unavailable_reason"]
            assert body["retrieval"]["mean_mrr"] is None
            assert body["retrieval"]["aggregate_by_k"]["3"]["chunk_precision"] is None
            assert body["retrieval"]["aggregate_by_k"]["3"]["chunk_recall"] is None
            assert body["retrieval"]["aggregate_by_k"]["3"]["hit_rate"] is None
            assert body["retrieval"]["aggregate_by_k"]["3"]["map_score"] is None
            assert body["retrieval"]["constraint_accuracy"] is not None
            assert body["aggregate_faithfulness"] >= 0.0
            assert body["aggregate_citation_correctness"] is not None

            hist_resp = client.get("/api/evaluation/history")
            assert hist_resp.status_code == 200
            real_hist = [h for h in hist_resp.json() if h["evaluation_id"] == body["evaluation_id"]]
            assert len(real_hist) == 1
            assert real_hist[0]["mean_precision_at_5"] is None

            # 3. Cross-user isolation: another user must NOT see User 1's history or reports
            assert (
                client.post(
                    "/api/auth/register",
                    json={"name": "Other Eval", "email": "other-eval@example.com", "password": "Password1"},
                ).status_code
                == 201
            )
            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": "other-eval@example.com", "password": "Password1"},
                ).status_code
                == 200
            )
            assert client.get("/api/evaluation/history").json() == []
            assert client.get(f"/api/evaluation/reports/{body['evaluation_id']}").status_code == 404
    finally:
        app.dependency_overrides.clear()
        close_cached_engines()


def test_gemini_provider_retries_transient_503_before_succeeding():
    import httpx
    from app.llm.gemini_provider import GeminiLLMProvider

    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": {"message": "Temporarily unavailable"}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Recovered answer"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12},
            },
        )

    async def _run():
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = GeminiLLMProvider(api_key="test-key", model="gemini-3.5-flash-lite", http_client=client)
            return await provider.generate(
                LLMGenerationRequest(system_prompt="Sys", user_prompt="Hello")
            )

    resp = asyncio.run(_run())
    assert attempts["count"] == 2
    assert resp.text == "Recovered answer"
