"""Modular CPU-compatible cross-encoder reranking service."""

import math
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.retrieval import RetrievedChunk

_RERANKER_CACHE: Dict[Tuple[str, str], Any] = {}
_RERANKER_LOCK = threading.Lock()


class BaseReranker(Protocol):
    """Interface allowing custom or alternative rerankers to be plugged in."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> List[RetrievedChunk]: ...


def get_cached_reranker_model(model_name: str, device: str) -> Any:
    """Thread-safe lazy loader and cache for SentenceTransformers CrossEncoder."""
    key = (model_name, device)
    model = _RERANKER_CACHE.get(key)
    if model is not None:
        return model

    with _RERANKER_LOCK:
        model = _RERANKER_CACHE.get(key)
        if model is not None:
            return model
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        except Exception as exc:
            raise AppError(
                code="RERANKER_LOAD_ERROR",
                message=f"Failed to load reranker model '{model_name}'.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        _RERANKER_CACHE[key] = model
        return model


class CrossEncoderReranker:
    """Reranks retrieved chunks using a local CrossEncoder model."""

    def __init__(
        self,
        settings: Settings,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._model_loader = model_loader or get_cached_reranker_model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Score (query, chunk.content) pairs and return chunks sorted by rerank_score."""
        if not chunks:
            return []

        max_candidates = self._settings.reranker_max_candidates
        to_score = list(chunks[:max_candidates])
        remainder = list(chunks[max_candidates:])

        model = self._model_loader(
            self._settings.reranker_model_name,
            self._settings.reranker_device,
        )
        pairs = [(query, chunk.content) for chunk in to_score]

        try:
            try:
                raw_scores = model.predict(pairs, show_progress_bar=False)
            except TypeError:
                raw_scores = model.predict(pairs)
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                code="RERANKER_ERROR",
                message="Failed while reranking retrieved candidates.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        if not isinstance(raw_scores, (list, tuple)) or len(raw_scores) != len(to_score):
            raise AppError(
                code="RERANKER_ERROR",
                message="Reranker output length does not match candidate count.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        reranked: List[RetrievedChunk] = []
        for chunk, raw_score in zip(to_score, raw_scores):
            score_val = float(raw_score)
            if not math.isfinite(score_val):
                raise AppError(
                    code="RERANKER_ERROR",
                    message="Reranker produced a non-finite score.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            reranked.append(
                chunk.model_copy(update={"rerank_score": round(score_val, 6)})
            )

        reranked.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -math.inf, reverse=True)
        combined = reranked + remainder
        return combined[:top_n] if top_n is not None else combined

    def rerank_with_queries(
        self,
        queries_and_chunks: Sequence[Tuple[str, RetrievedChunk]],
        top_n: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Score each (sub_query, chunk.content) pair and return chunks sorted by rerank_score."""
        if not queries_and_chunks:
            return []

        max_candidates = self._settings.reranker_max_candidates
        to_score = list(queries_and_chunks[:max_candidates])
        remainder = [ch for _, ch in queries_and_chunks[max_candidates:]]

        model = self._model_loader(
            self._settings.reranker_model_name,
            self._settings.reranker_device,
        )
        pairs = [(q, ch.content) for q, ch in to_score]

        try:
            try:
                raw_scores = model.predict(pairs, show_progress_bar=False)
            except TypeError:
                raw_scores = model.predict(pairs)
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                code="RERANKER_ERROR",
                message="Failed while reranking retrieved candidates.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        if not isinstance(raw_scores, (list, tuple)) or len(raw_scores) != len(to_score):
            raise AppError(
                code="RERANKER_ERROR",
                message="Reranker output length does not match candidate count.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        reranked: List[RetrievedChunk] = []
        for (_, chunk), raw_score in zip(to_score, raw_scores):
            score_val = float(raw_score)
            if not math.isfinite(score_val):
                raise AppError(
                    code="RERANKER_ERROR",
                    message="Reranker produced a non-finite score.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            reranked.append(
                chunk.model_copy(update={"rerank_score": round(score_val, 6)})
            )

        reranked.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -math.inf, reverse=True)
        combined = reranked + remainder
        return combined[:top_n] if top_n is not None else combined
