"""P2.1 regression tests for context grounding, truncation detection, document identity, and citation evaluation."""

import asyncio
from typing import Any, AsyncIterator, Dict, List, Optional

from app.core.config import Settings
from app.evaluation.citation_eval import evaluate_citations_and_refusal
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)
from app.prompts.rag_prompts import INSUFFICIENT_CONTEXT_ANSWER, build_rag_prompt
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalSearchResponse, RetrievedChunk
from app.services.generation_service import GenerationService


class _StubProvider(BaseLLMProvider):
    def __init__(self, text: str, finish_reason: Optional[str] = "STOP") -> None:
        self._text = text
        self._finish_reason = finish_reason

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-test"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text=self._text,
            provider=self.provider_name,
            model=self.model_name,
            finish_reason=self._finish_reason,
        )

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        mid = max(1, len(self._text) // 2)
        yield LLMStreamChunk(text=self._text[:mid], done=False)
        yield LLMStreamChunk(
            text=self._text[mid:],
            done=True,
            finish_reason=self._finish_reason,
        )


class _FakeRetrieval:
    def __init__(
        self,
        chunks: List[RetrievedChunk],
        doc_repo: Any = None,
        intel_repo: Any = None,
    ) -> None:
        self._chunks = chunks
        self._document_repository = doc_repo
        self._intelligence_repository = intel_repo

    def search(self, request: Any, owner_id: Optional[str] = None) -> RetrievalSearchResponse:
        return RetrievalSearchResponse(
            query=request.query,
            top_k=5,
            search_mode="hybrid",
            total_results=len(self._chunks),
            results=list(self._chunks),
        )


def _chunk(
    chunk_id: str = "c1",
    doc_id: str = "doc-1",
    idx: int = 0,
    content: str = "Gradient descent updates weights iteratively.",
    meta: Optional[Dict[str, Any]] = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        chunk_index=idx,
        content=content,
        similarity_score=0.85,
        source_metadata=meta if meta is not None else {"type": "pdf", "page_number": 12},
    )


def _service(chunks: List[RetrievedChunk], text: str, finish_reason: Optional[str] = "STOP", doc_repo: Any = None) -> GenerationService:
    return GenerationService(
        settings=Settings(gemini_api_key="test-key"),
        retrieval_service=_FakeRetrieval(chunks, doc_repo=doc_repo),  # type: ignore[arg-type]
        provider_factory=lambda _s, _p: _StubProvider(text, finish_reason=finish_reason),
    )


def test_a_valid_citations_sufficient_and_completed() -> None:
    svc = _service([_chunk()], "Gradient descent updates weights iteratively [Source 1].", "STOP")
    resp = asyncio.run(svc.generate_answer(GenerationRequest(question="How does gradient descent work?")))
    assert resp.status == "completed"
    assert resp.context_sufficiency == "sufficient"
    assert resp.insufficient_context is False
    assert resp.warnings == []


def test_b_zero_citations_not_classified_sufficient() -> None:
    answer = "Gradient descent updates weights iteratively."
    svc = _service([_chunk()], answer, "STOP")
    resp = asyncio.run(svc.generate_answer(GenerationRequest(question="How does gradient descent work?")))
    assert resp.answer == answer
    assert resp.status == "completed"
    assert resp.context_sufficiency == "partial"
    assert resp.insufficient_context is False
    assert any("did not include valid inline [Source N] citations" in w for w in resp.warnings)


def test_c_legitimate_refusal_without_citations() -> None:
    svc = _service([_chunk()], INSUFFICIENT_CONTEXT_ANSWER, "STOP")
    resp = asyncio.run(svc.generate_answer(GenerationRequest(question="Who won the 1998 World Cup?")))
    assert resp.status == "insufficient_context"
    assert resp.context_sufficiency == "insufficient"
    assert resp.insufficient_context is True
    assert resp.sources == []


def test_d_invalid_source_99_only_not_sufficient() -> None:
    answer = "Gradient descent updates weights iteratively [Source 99]."
    svc = _service([_chunk()], answer, "STOP")
    resp = asyncio.run(svc.generate_answer(GenerationRequest(question="How does gradient descent work?")))
    assert resp.answer == answer
    assert resp.context_sufficiency == "partial"
    assert any("non-existent source numbers: [99]" in w for w in resp.warnings)
    assert any("did not include valid inline [Source N] citations" in w for w in resp.warnings)


def test_e_mix_of_valid_and_invalid_citations() -> None:
    answer = "Weights update iteratively [Source 1] using momentum [Source 99]."
    svc = _service([_chunk()], answer, "STOP")
    resp = asyncio.run(svc.generate_answer(GenerationRequest(question="How do weights update?")))
    assert resp.answer == answer
    assert len(resp.sources) == 1
    assert any("non-existent source numbers: [99]" in w for w in resp.warnings)


def test_f_and_g_max_tokens_vs_stop_finish_reason() -> None:
    svc_trunc = _service([_chunk()], "Gradient descent updates [Source 1]", "MAX_TOKENS")
    resp_trunc = asyncio.run(svc_trunc.generate_answer(GenerationRequest(question="Explain gradient descent.")))
    assert resp_trunc.status == "incomplete"
    assert resp_trunc.generation_metadata.finish_reason == "MAX_TOKENS"
    assert any("truncated" in w.lower() for w in resp_trunc.warnings)

    svc_ok = _service([_chunk()], "Gradient descent updates weights [Source 1].", "STOP")
    resp_ok = asyncio.run(svc_ok.generate_answer(GenerationRequest(question="Explain gradient descent.")))
    assert resp_ok.status == "completed"


def test_h_streaming_and_non_streaming_consistency() -> None:
    chunks = [_chunk()]
    for text, reason in (
        ("Gradient descent updates weights.", "STOP"),
        ("Gradient descent updates [Source 1] [Source 99]", "MAX_TOKENS"),
    ):
        svc = _service(chunks, text, reason)
        non_stream = asyncio.run(svc.generate_answer(GenerationRequest(question="Explain gradient descent.")))

        async def _collect_stream() -> List[Dict[str, Any]]:
            return [item async for item in svc.generate_answer_stream(GenerationRequest(question="Explain gradient descent."))]

        events = asyncio.run(_collect_stream())
        meta_evt = next(e for e in events if e["type"] == "metadata")
        assert meta_evt["provisional"] is True
        complete_evt = next(e for e in events if e["type"] == "complete")["response"]
        assert complete_evt.status == non_stream.status
        assert complete_evt.context_sufficiency == non_stream.context_sufficiency
        assert complete_evt.insufficient_context == non_stream.insufficient_context
        assert complete_evt.warnings == non_stream.warnings
        assert complete_evt.generation_metadata.finish_reason == non_stream.generation_metadata.finish_reason


def test_i_and_j_document_identity_serialization_and_missing_metadata() -> None:
    c_missing = _chunk(chunk_id="c-miss", doc_id="doc-miss", meta={"type": "txt"})
    bundle_miss = build_rag_prompt("What is this?", [c_missing])
    assert 'filename="' not in bundle_miss.user_prompt
    assert 'title="' not in bundle_miss.user_prompt
    assert 'heading_path="' not in bundle_miss.user_prompt

    c_ml = _chunk(
        chunk_id="c-ml",
        doc_id="doc-ml",
        meta={
            "type": "pdf",
            "page_number": 273,
            "filename": "ml_book.pdf",
            "document_title": "Machine Learning",
            "heading_path": "10 Generative Models > 10.2 Cluster Analysis",
        },
    )
    c_py = _chunk(
        chunk_id="c-py",
        doc_id="doc-py",
        meta={
            "type": "pdf",
            "page_number": 36,
            "filename": "py_book.pdf",
            "heading_path": "2 Variables > 2.2 Variables",
        },
    )
    bundle_multi = build_rag_prompt("Compare both", [c_ml, c_py])
    assert 'filename="ml_book.pdf"' in bundle_multi.user_prompt
    assert 'title="Machine Learning"' in bundle_multi.user_prompt
    assert 'heading_path="10 Generative Models > 10.2 Cluster Analysis"' in bundle_multi.user_prompt
    assert 'filename="py_book.pdf"' in bundle_multi.user_prompt
    assert 'source="Source 1"' in bundle_multi.user_prompt
    assert 'source="Source 2"' in bundle_multi.user_prompt


def test_k_l_m_citation_evaluator_precision_and_partial_evidence() -> None:
    # K: Single generic token ("data" / "model" / "method") must NOT falsely validate unrelated claim
    res_generic = evaluate_citations_and_refusal(
        answer="This quantum compiler model optimizes photonic circuits [Source 1].",
        contexts=["The Gaussian mixture model clusters unlabelled training points."],
    )
    assert res_generic.citation_correctness == 0.0

    # Valid multi-token overlap succeeds
    res_valid = evaluate_citations_and_refusal(
        answer="The Gaussian mixture model clusters unlabelled training points [Source 1].",
        contexts=["The Gaussian mixture model clusters unlabelled training points."],
    )
    assert res_valid.citation_correctness == 1.0

    # L: Contradictory evidence with disjoint assertion tokens fails keyword support
    res_contra = evaluate_citations_and_refusal(
        answer="The algorithm always converges globally in linear time [Source 1].",
        contexts=["Gradient descent can stall at local optima."],
    )
    assert res_contra.citation_correctness == 0.0

    # M: Partial evidence in GenerationService
    svc_partial = _service(
        [_chunk()],
        "According to the provided documents, weights update iteratively [Source 1]. However, the documents do not specify the learning rate.",
        "STOP",
    )
    resp_partial = asyncio.run(svc_partial.generate_answer(GenerationRequest(question="Explain learning rate and weights.")))
    assert resp_partial.context_sufficiency == "partial"
    assert resp_partial.status == "completed"


def test_n_empty_retrieval_context() -> None:
    svc_empty = _service([], "Should not be called", "STOP")
    resp = asyncio.run(svc_empty.generate_answer(GenerationRequest(question="Anything?")))
    assert resp.status == "insufficient_context"
    assert resp.context_sufficiency == "insufficient"
    assert resp.insufficient_context is True
    assert resp.sources == []
