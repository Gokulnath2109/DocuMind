"""LLM-as-judge answer relevancy evaluator (independent of faithfulness)."""

from datetime import datetime, timezone
from typing import List
import uuid

from app.evaluation.faithfulness_eval import _extract_json_object
from app.evaluation.schemas import AnswerRelevancyEvalResult
from app.llm.base import BaseLLMProvider, LLMGenerationRequest

RELEVANCY_SYSTEM_PROMPT = """You are a strict RAG answer relevancy judge.
Evaluate ONLY whether the candidate answer directly addresses the user's original question and whether it contains irrelevant or unnecessary content.
Do NOT evaluate factual grounding in documents here (faithfulness is evaluated separately).
Respond ONLY with valid JSON matching:
{
  "score": 0.0,
  "addresses_question": true,
  "irrelevant_statements": [],
  "reasoning": "..."
}
where score is a float between 0.0 and 1.0."""


class AnswerRelevancyEvaluator:
    """Evaluates how directly and concisely an answer addresses the user's query."""

    def __init__(self, provider: BaseLLMProvider) -> None:
        self._provider = provider

    async def evaluate(
        self,
        *,
        query_id: str,
        question: str,
        answer: str,
    ) -> AnswerRelevancyEvalResult:
        """Score answer relevancy for a single question-answer pair."""
        eval_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        user_prompt = f"Question:\n{question}\n\nCandidate Answer:\n{answer}"

        try:
            resp = await self._provider.generate(
                LLMGenerationRequest(
                    system_prompt=RELEVANCY_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_output_tokens=512,
                    timeout_seconds=30.0,
                )
            )
        except Exception as exc:
            return AnswerRelevancyEvalResult(
                evaluation_id=eval_id,
                query_id=query_id,
                score=0.0,
                addresses_question=False,
                judge_status="provider_error",
                details={"error": str(exc)},
                timestamp=now,
            )

        try:
            payload = _extract_json_object(resp.text)
            raw_score = float(payload["score"])
            if raw_score < 0.0 or raw_score > 1.0:
                raise ValueError("Relevancy score must be between 0.0 and 1.0.")
            addresses = bool(payload["addresses_question"])
            irrelevant_raw = payload.get("irrelevant_statements", [])
            if not isinstance(irrelevant_raw, list):
                raise ValueError("'irrelevant_statements' must be a list.")
            irrelevant: List[str] = [str(item) for item in irrelevant_raw]
            reasoning = str(payload.get("reasoning", ""))
        except Exception as exc:
            return AnswerRelevancyEvalResult(
                evaluation_id=eval_id,
                query_id=query_id,
                score=0.0,
                addresses_question=False,
                judge_status="malformed_response",
                details={"error": str(exc), "raw_response": resp.text[:300]},
                timestamp=now,
            )

        return AnswerRelevancyEvalResult(
            evaluation_id=eval_id,
            query_id=query_id,
            score=round(raw_score, 6),
            addresses_question=addresses,
            irrelevant_statements=irrelevant,
            reasoning=reasoning,
            judge_status="ok",
            details={
                "provider": self._provider.provider_name,
                "model": self._provider.model_name,
            },
            timestamp=now,
        )
