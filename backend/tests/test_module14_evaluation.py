"""Module 14 tests for retrieval Precision@K/Recall@K, faithfulness, relevancy, runner, and evaluation API."""

import asyncio
from pathlib import Path
from typing import AsyncIterator, Iterator

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import close_cached_engines, get_engine, get_session_factory
from app.evaluation.datasets import DEFAULT_RAG_EVAL_DATASET
from app.evaluation.faithfulness_eval import FaithfulnessEvaluator
from app.evaluation.relevancy_eval import AnswerRelevancyEvaluator
from app.evaluation.retrieval_eval import evaluate_retrieval_dataset
from app.evaluation.runner import JsonEvaluationRepository, RAGEvaluationRunner
from app.evaluation.schemas import EvaluationRunRequest
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse, LLMStreamChunk
from app.main import create_app
from app.schemas.retrieval import RetrievedChunk
from app.services.evaluation_service import precision_at_k, recall_at_k


class _ScriptedJudgeProvider(BaseLLMProvider):
    provider_name = "scripted-judge"

    def __init__(self, responses: list[str] | None = None, fail: bool = False) -> None:
        self._responses = list(responses or [])
        self._fail = fail

    @property
    def model_name(self) -> str:
        return "scripted-judge-v1"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        if self._fail:
            raise RuntimeError("Simulated judge provider outage")
        text = self._responses.pop(0) if self._responses else "{}"
        return LLMGenerationResponse(text=text, provider=self.provider_name, model=self.model_name)

    async def generate_stream(self, request: LLMGenerationRequest) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(text="", done=True)


def test_precision_and_recall_avoid_duplicate_counting_and_handle_empty_sets() -> None:
    # Duplicate relevant chunk IDs must not inflate Precision@K or Recall@K
    retrieved = ["c1", "c1", "c2", "c3"]
    relevant = {"c1", "c4"}
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert recall_at_k(["c1", "c2"], set(), k=5) == 0.0
    assert precision_at_k([], relevant, k=5) == 0.0


def test_multi_k_chunk_and_document_retrieval_evaluation() -> None:
    def _mock_retriever(query: str, top_k: int):
        if "nitrogen" in query.lower():
            return []
        return [
            RetrievedChunk(
                chunk_id="eval-c1",
                document_id="eval-doc-ml",
                chunk_index=0,
                content="Supervised learning",
                similarity_score=0.95,
                content_type="text",
                source_metadata={},
            ),
            RetrievedChunk(
                chunk_id="eval-c2",
                document_id="eval-doc-ml",
                chunk_index=1,
                content="Unsupervised learning",
                similarity_score=0.90,
                content_type="text",
                source_metadata={},
            ),
        ][:top_k]

    summary = evaluate_retrieval_dataset(
        DEFAULT_RAG_EVAL_DATASET,
        retriever=_mock_retriever,
        k_values=[3, 5, 10],
    )
    assert summary.k_values == [3, 5, 10]
    assert summary.total_queries == len(DEFAULT_RAG_EVAL_DATASET.queries)
    assert summary.cases[0].metrics_by_k[3].chunk_precision == 1.0
    assert summary.cases[0].metrics_by_k[3].chunk_recall == 1.0
    assert summary.cases[0].metrics_by_k[3].document_precision == 1.0
    assert summary.cases[-1].metrics_by_k[5].chunk_recall == 0.0


def test_faithfulness_and_relevancy_evaluators_handle_claims_malformed_and_errors() -> None:
    async def _run() -> None:
        # 1. Mixed supported, unsupported, and contradicted claims
        judge = _ScriptedJudgeProvider(
            responses=[
                '{"claims": ['
                '{"claim": "Supervised learning uses labeled data.", "verdict": "supported", "evidence": "Context 1"},'
                '{"claim": "It was invented in 2025.", "verdict": "unsupported", "evidence": ""},'
                '{"claim": "It never uses labels.", "verdict": "contradicted", "evidence": "Conflicts"}'
                "]}",
                '{"score": 0.9, "addresses_question": true, "irrelevant_statements": ["Extra fluff"], "reasoning": "Addresses query."}',
            ]
        )
        f_res = await FaithfulnessEvaluator(judge).evaluate(
            query_id="q1",
            question="What is supervised learning?",
            answer="Supervised learning uses labeled data. It was invented in 2025. It never uses labels.",
            contexts=["Supervised learning trains models using labeled data."],
        )
        assert f_res.judge_status == "ok"
        assert f_res.supported_count == 1
        assert f_res.unsupported_count == 1
        assert f_res.contradicted_count == 1
        assert f_res.score == pytest.approx(1 / 3)

        r_res = await AnswerRelevancyEvaluator(judge).evaluate(
            query_id="q1",
            question="What is supervised learning?",
            answer="Supervised learning uses labeled data.",
        )
        assert r_res.judge_status == "ok"
        assert r_res.score == pytest.approx(0.9)
        assert r_res.addresses_question is True
        assert r_res.irrelevant_statements == ["Extra fluff"]

        # 2. Malformed JSON handling
        bad_judge = _ScriptedJudgeProvider(responses=["not valid json", "not valid json"])
        f_bad = await FaithfulnessEvaluator(bad_judge).evaluate(
            query_id="q2", question="Q", answer="A", contexts=["C"]
        )
        r_bad = await AnswerRelevancyEvaluator(bad_judge).evaluate(
            query_id="q2", question="Q", answer="A"
        )
        assert f_bad.judge_status == "malformed_response"
        assert r_bad.judge_status == "malformed_response"

        # 3. Provider failure handling
        err_judge = _ScriptedJudgeProvider(fail=True)
        f_err = await FaithfulnessEvaluator(err_judge).evaluate(
            query_id="q3", question="Q", answer="A", contexts=["C"]
        )
        r_err = await AnswerRelevancyEvaluator(err_judge).evaluate(
            query_id="q3", question="Q", answer="A"
        )
        assert f_err.judge_status == "provider_error"
        assert r_err.judge_status == "provider_error"

    asyncio.run(_run())


def test_runner_and_evaluation_api_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "eval_api.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="eval-secret-" + ("x" * 64),
        auth_cookie_secure=False,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    try:
        with TestClient(app) as client:
            # Unauthenticated access blocked
            assert client.get("/api/evaluation/dataset").status_code == 401

            assert (
                client.post(
                    "/api/auth/register",
                    json={"name": "Eval User", "email": "eval@example.com", "password": "Password1"},
                ).status_code
                == 201
            )
            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": "eval@example.com", "password": "Password1"},
                ).status_code
                == 200
            )
            headers = {"X-CSRF-Token": client.cookies.get(test_settings.auth_csrf_cookie_name)}

            # CSRF required on POST /run
            assert client.post("/api/evaluation/run", json={}).status_code == 403

            ds_resp = client.get("/api/evaluation/dataset")
            assert ds_resp.status_code == 200
            assert ds_resp.json()["dataset_id"] == DEFAULT_RAG_EVAL_DATASET.dataset_id

            run_resp = client.post(
                "/api/evaluation/run",
                json={"k_values": [3, 5, 10], "use_mock_judge": True, "include_performance": True},
                headers=headers,
            )
            assert run_resp.status_code == 201
            report = run_resp.json()
            eval_id = report["evaluation_id"]
            assert report["execution_mode"] == "mocked"
            assert report["aggregate_faithfulness"] > 0.0
            assert report["aggregate_answer_relevancy"] > 0.0
            assert len(report["performance"]["metrics"]) >= 2

            hist_resp = client.get("/api/evaluation/history")
            assert hist_resp.status_code == 200
            assert [h["evaluation_id"] for h in hist_resp.json()] == [eval_id]

            get_resp = client.get(f"/api/evaluation/reports/{eval_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["evaluation_id"] == eval_id

            assert client.get("/api/evaluation/reports/missing-id").status_code == 404
    finally:
        app.dependency_overrides.clear()
        close_cached_engines()
