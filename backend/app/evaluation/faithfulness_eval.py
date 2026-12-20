"""LLM-as-judge faithfulness evaluator with strict schema validation."""

from datetime import datetime, timezone
import json
import re
from typing import List, Sequence
import uuid

from app.evaluation.schemas import ClaimJudgment, FaithfulnessEvalResult
from app.llm.base import BaseLLMProvider, LLMGenerationRequest

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

FAITHFULNESS_SYSTEM_PROMPT = """You are a strict RAG faithfulness judge.
Evaluate whether EVERY factual claim in the candidate answer is directly supported by the retrieved context.
Do NOT reward fluency or general knowledge. If a claim is not explicitly in the retrieved context, mark it 'unsupported'.
If a claim directly conflicts with the retrieved context, mark it 'contradicted'.
Respond ONLY with valid JSON matching:
{
  "claims": [
    {"claim": "...", "verdict": "supported|unsupported|contradicted", "evidence": "..."}
  ]
}"""


def _extract_json_object(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Judge response JSON must be an object.")
    return parsed


class FaithfulnessEvaluator:
    """Evaluates answer grounding against retrieved contexts using a structured LLM judge."""

    def __init__(self, provider: BaseLLMProvider) -> None:
        self._provider = provider

    async def evaluate(
        self,
        *,
        query_id: str,
        question: str,
        answer: str,
        contexts: Sequence[str],
    ) -> FaithfulnessEvalResult:
        """Judge each claim in the answer against the retrieved context passages."""
        eval_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        context_block = "\n\n".join(
            f"[Context {idx}]\n{txt}" for idx, txt in enumerate(contexts, start=1)
        ) or "(no retrieved context)"
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved Context:\n{context_block}\n\n"
            f"Candidate Answer:\n{answer}"
        )

        try:
            resp = await self._provider.generate(
                LLMGenerationRequest(
                    system_prompt=FAITHFULNESS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_output_tokens=768,
                    timeout_seconds=30.0,
                )
            )
        except Exception as exc:
            return FaithfulnessEvalResult(
                evaluation_id=eval_id,
                query_id=query_id,
                score=0.0,
                supported_count=0,
                unsupported_count=0,
                contradicted_count=0,
                judge_status="provider_error",
                details={"error": str(exc)},
                timestamp=now,
            )

        try:
            payload = _extract_json_object(resp.text)
            raw_claims = payload.get("claims")
            if not isinstance(raw_claims, list) or len(raw_claims) == 0:
                raise ValueError("Judge response must contain a non-empty 'claims' list.")
            judgments: List[ClaimJudgment] = [
                ClaimJudgment.model_validate(item) for item in raw_claims
            ]
        except Exception as exc:
            return FaithfulnessEvalResult(
                evaluation_id=eval_id,
                query_id=query_id,
                score=0.0,
                supported_count=0,
                unsupported_count=0,
                contradicted_count=0,
                judge_status="malformed_response",
                details={"error": str(exc), "raw_response": resp.text[:300]},
                timestamp=now,
            )

        supported = sum(1 for c in judgments if c.verdict == "supported")
        unsupported = sum(1 for c in judgments if c.verdict == "unsupported")
        contradicted = sum(1 for c in judgments if c.verdict == "contradicted")
        total = len(judgments)
        score = round(supported / total, 6) if total > 0 else 0.0

        return FaithfulnessEvalResult(
            evaluation_id=eval_id,
            query_id=query_id,
            score=score,
            supported_count=supported,
            unsupported_count=unsupported,
            contradicted_count=contradicted,
            claims=judgments,
            judge_status="ok",
            details={
                "provider": self._provider.provider_name,
                "model": self._provider.model_name,
                "total_claims": total,
            },
            timestamp=now,
        )
