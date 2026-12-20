"""Authenticated API routes for Module 14 RAG evaluation & history."""

from typing import List

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.models import UserModel
from app.evaluation.datasets import DEFAULT_RAG_EVAL_DATASET
from app.evaluation.runner import JsonEvaluationRepository, RAGEvaluationRunner
from app.evaluation.schemas import (
    EvalDataset,
    EvaluationHistoryItem,
    EvaluationReport,
    EvaluationRunRequest,
)
from app.llm.factory import create_llm_provider

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


def get_evaluation_repository(
    settings: Settings = Depends(get_settings),
) -> JsonEvaluationRepository:
    """Dependency provider for JsonEvaluationRepository."""
    return JsonEvaluationRepository(settings.evaluations_dir)


@router.get(
    "/dataset",
    response_model=EvalDataset,
    summary="Get Reproducible RAG Evaluation Dataset",
)
async def get_eval_dataset(
    current_user: UserModel = Depends(get_current_user),
) -> EvalDataset:
    """Return the built-in reproducible RAG evaluation dataset."""
    return DEFAULT_RAG_EVAL_DATASET


@router.post(
    "/run",
    response_model=EvaluationReport,
    status_code=status.HTTP_201_CREATED,
    summary="Run RAG Evaluation Suite",
)
async def run_evaluation(
    payload: EvaluationRunRequest,
    settings: Settings = Depends(get_settings),
    current_user: UserModel = Depends(get_current_user),
    repository: JsonEvaluationRepository = Depends(get_evaluation_repository),
) -> EvaluationReport:
    """Execute retrieval, faithfulness, answer relevancy, and performance evaluation."""
    if payload.use_mock_judge:
        runner = RAGEvaluationRunner(repository=repository)
        return await runner.run(payload, execution_mode="mocked")

    provider = create_llm_provider(settings, payload.provider)
    runner = RAGEvaluationRunner(judge_provider=provider, repository=repository)
    return await runner.run(payload, execution_mode="live_llm")


@router.get(
    "/history",
    response_model=List[EvaluationHistoryItem],
    summary="List Evaluation History",
)
async def list_evaluation_history(
    current_user: UserModel = Depends(get_current_user),
    repository: JsonEvaluationRepository = Depends(get_evaluation_repository),
) -> List[EvaluationHistoryItem]:
    """Return persisted evaluation run summaries ordered newest first."""
    return repository.list_history()


@router.get(
    "/reports/{evaluation_id}",
    response_model=EvaluationReport,
    summary="Get Evaluation Report",
)
async def get_evaluation_report(
    evaluation_id: str,
    current_user: UserModel = Depends(get_current_user),
    repository: JsonEvaluationRepository = Depends(get_evaluation_repository),
) -> EvaluationReport:
    """Retrieve a specific persisted evaluation report."""
    report = repository.get(evaluation_id)
    if report is None:
        raise AppError(
            code="EVALUATION_NOT_FOUND",
            message=f"Evaluation report '{evaluation_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return report
