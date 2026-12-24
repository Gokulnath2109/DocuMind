"""Authenticated API routes for Module 14 RAG evaluation & history."""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status

from app.api.dependencies import get_current_user
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.models import UserModel
from app.evaluation.datasets import EVAL_DATASETS_BY_ID, get_eval_dataset
from app.evaluation.runner import JsonEvaluationRepository, RAGEvaluationRunner
from app.evaluation.schemas import (
    EvalDataset,
    EvaluationHistoryItem,
    EvaluationReport,
    EvaluationRunRequest,
)
from app.llm.factory import create_llm_provider
from app.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


def get_evaluation_repository(
    settings: Settings = Depends(get_settings),
) -> JsonEvaluationRepository:
    """Dependency provider for JsonEvaluationRepository."""
    return JsonEvaluationRepository(settings.evaluations_dir)


@router.get(
    "/datasets",
    summary="List Available Evaluation Datasets",
)
async def list_eval_datasets(
    current_user: UserModel = Depends(get_current_user),
) -> List[dict]:
    """List built-in versioned evaluation datasets."""
    return [
        {
            "dataset_id": ds.dataset_id,
            "version": ds.version,
            "name": ds.name,
            "total_queries": len(ds.queries),
        }
        for ds in EVAL_DATASETS_BY_ID.values()
    ]


@router.get(
    "/dataset",
    response_model=EvalDataset,
    summary="Get Reproducible RAG Evaluation Dataset",
)
async def get_eval_dataset_route(
    dataset_id: Optional[str] = Query(default=None),
    current_user: UserModel = Depends(get_current_user),
) -> EvalDataset:
    """Return a built-in reproducible RAG evaluation dataset."""
    return get_eval_dataset(dataset_id)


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
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> EvaluationReport:
    """Execute retrieval, faithfulness, answer relevancy, and performance evaluation."""
    active_retrieval = retrieval_service if payload.use_real_retrieval else None
    if payload.use_mock_judge:
        runner = RAGEvaluationRunner(
            repository=repository,
            retrieval_service=active_retrieval,
            owner_id=current_user.id,
        )
        return await runner.run(payload, execution_mode="mocked")

    provider = create_llm_provider(settings, payload.provider)
    runner = RAGEvaluationRunner(
        judge_provider=provider,
        repository=repository,
        retrieval_service=active_retrieval,
        owner_id=current_user.id,
    )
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
    return repository.list_history(owner_id=current_user.id)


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
    report = repository.get(evaluation_id, owner_id=current_user.id)
    if report is None:
        raise AppError(
            code="EVALUATION_NOT_FOUND",
            message=f"Evaluation report '{evaluation_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return report
