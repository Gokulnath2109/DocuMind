"""P1.2 regression tests for FollowupQueryResolver and equation suffix extraction."""

import asyncio
from datetime import datetime, timezone

from app.core.config import Settings
from app.core.metadata_retrieval import is_equation_definition
from app.core.query_understanding import (
    extract_compound_subqueries,
    extract_document_reference,
    extract_qualified_identifiers,
    parse_query_intent,
)
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse
from app.schemas.conversation import ChatMessage
from app.schemas.retrieval import RetrievedChunk
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.retrieval_service import RetrievalService


class _StubLLMProvider(BaseLLMProvider):
    def __init__(self, response: LLMGenerationResponse) -> None:
        self._response = response
        self.requests: list[LLMGenerationRequest] = []

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def model_name(self) -> str:
        return "stub-model"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        self.requests.append(request)
        return self._response


def _make_history() -> list[ChatMessage]:
    now = datetime.now(timezone.utc)
    return [
        ChatMessage(
            message_id="m1",
            conversation_id="c1",
            role="user",
            content="Explain Method 10.3.",
            created_at=now,
        ),
        ChatMessage(
            message_id="m2",
            conversation_id="c1",
            role="assistant",
            content="Method 10.3 is the EM algorithm for GMM.",
            created_at=now,
        ),
    ]


def _make_chunk(content: str, chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        chunk_index=0,
        content=content,
        similarity_score=0.9,
        source_metadata={"section_number": "10.2"},
    )


def test_cases_a_to_f_query_understanding_and_suffixes() -> None:
    # Case A
    q_a = "Explain Method 10.3."
    assert extract_qualified_identifiers(q_a) == [("method", "10.3")]

    # Case B
    q_b = "Explain Algorithm 10.3 in Section 10.2."
    assert extract_qualified_identifiers(q_b) == [("algorithm", "10.3"), ("section", "10.2")]
    assert parse_query_intent(q_b).explicit_section_number == "10.2"

    # Case C
    q_c = "Explain Equations (10.13), (10.14), and (10.16b)."
    assert extract_qualified_identifiers(q_c) == [
        ("equation", "10.13"),
        ("equation", "10.14"),
        ("equation", "10.16b"),
    ]
    assert extract_compound_subqueries(q_c) == [
        "Equation (10.13)",
        "Equation (10.14)",
        "Equation (10.16b)",
    ]

    # Case D
    q_d = "In ml_book.pdf, explain Method 10.3 in Section 10.2."
    assert extract_document_reference(q_d) == "ml_book.pdf"
    assert extract_qualified_identifiers(q_d) == [("method", "10.3"), ("section", "10.2")]
    assert parse_query_intent(q_d).explicit_section_number == "10.2"

    # Case E
    q_e = (
        "In ml_book.pdf, explain Equations (10.13), (10.14), (10.15), "
        "(10.16a), (10.16b), (10.16c), and Method 10.3 in Section 10.2. "
        "Explain the purpose of each equation and how they relate to the Gaussian Mixture Model (GMM)."
    )
    assert extract_document_reference(q_e) == "ml_book.pdf"
    assert extract_qualified_identifiers(q_e) == [
        ("equation", "10.13"),
        ("equation", "10.14"),
        ("equation", "10.15"),
        ("equation", "10.16a"),
        ("equation", "10.16b"),
        ("equation", "10.16c"),
        ("method", "10.3"),
        ("section", "10.2"),
    ]

    # Case F
    q_f = "Explain Equation (10.16b) from Section 10.2."
    assert extract_qualified_identifiers(q_f) == [("equation", "10.16b"), ("section", "10.2")]
    assert parse_query_intent(q_f).explicit_section_number == "10.2"


def test_equation_suffix_distinct_downstream_matching() -> None:
    chunk_a = _make_chunk("pi_m = 1/n sum w_i^(m)   (10.16a)\n", "c-a")
    chunk_b = _make_chunk("mu_m = sum w_i^(m) x_i   (10.16b)\n", "c-b")
    chunk_c = _make_chunk("Sigma_m = sum w_i^(m) ... (10.16c)\n", "c-c")

    assert is_equation_definition(chunk_b.content, "10.16b") is True
    assert is_equation_definition(chunk_a.content, "10.16b") is False
    assert is_equation_definition(chunk_c.content, "10.16b") is False
    # Un-suffixed 10.16 still matches any 10.16a/b/c
    assert is_equation_definition(chunk_b.content, "10.16") is True

    assert RetrievalService._chunk_matches_qualified_id(chunk_b, "equation", "10.16b") is True
    assert RetrievalService._chunk_matches_qualified_id(chunk_a, "equation", "10.16b") is False
    assert RetrievalService._chunk_matches_qualified_id(chunk_c, "equation", "10.16b") is False
    assert RetrievalService._chunk_matches_qualified_id(chunk_b, "equation", "10.16") is True


def test_needs_resolution_distinguishes_internal_pronouns_from_followups() -> None:
    resolver = FollowupQueryResolver(Settings())
    history = _make_history()

    # Case A: Self-contained multi-sentence query with sentence-internal "they"
    q_self_a = (
        "In ml_book.pdf, explain Equations (10.13) and (10.16b). "
        "Explain how they relate to the Gaussian Mixture Model."
    )
    assert resolver.needs_resolution(q_self_a, history) is False

    # Case E: Self-contained multi-sentence query with "they"
    q_self_e = (
        "In ml_book.pdf, explain Equations (10.13), (10.14), (10.15), "
        "(10.16a), (10.16b), (10.16c), and Method 10.3 in Section 10.2. "
        "Explain the purpose of each equation and how they relate to the Gaussian Mixture Model (GMM)."
    )
    assert resolver.needs_resolution(q_self_e, history) is False

    # Case B: Genuine cross-turn follow-up
    q_followup = "Explain its convergence in Section 10.2."
    assert resolver.needs_resolution(q_followup, history) is True


def test_truncated_rewrite_ending_with_partial_number_falls_back() -> None:
    stub = _StubLLMProvider(
        LLMGenerationResponse(
            text=(
                "In ml_book.pdf, explain Equations (10.13), (10.14), (10.15), "
                "(10.16a), (10.16b), (10.16c), and Method 10."
            ),
            provider="gemini",
            model="gemini-test",
            finish_reason="STOP",
        )
    )
    resolver = FollowupQueryResolver(Settings(), provider_factory=lambda _s, _p: stub)
    # Trigger resolution explicitly via a cross-turn pronoun in first sentence
    question = (
        "In ml_book.pdf, explain its Equations (10.13), (10.14), (10.15), "
        "(10.16a), (10.16b), (10.16c), and Method 10.3 in Section 10.2."
    )
    res = asyncio.run(resolver.resolve(question, _make_history(), enable_rewrite=True))
    assert res.original_question == question
    assert res.resolved_query == question
    assert res.was_rewritten is False
    assert stub.requests[0].max_output_tokens >= 256


def test_finish_reason_max_tokens_or_length_falls_back() -> None:
    for reason in ("MAX_TOKENS", "length"):
        stub = _StubLLMProvider(
            LLMGenerationResponse(
                text="Explain Method 10.3 convergence",
                provider="gemini",
                model="gemini-test",
                finish_reason=reason,
            )
        )
        resolver = FollowupQueryResolver(Settings(), provider_factory=lambda _s, _p: stub)
        question = "Explain its convergence in Section 10.2."
        res = asyncio.run(resolver.resolve(question, _make_history(), enable_rewrite=True))
        assert res.resolved_query == question
        assert res.was_rewritten is False


def test_genuine_followup_preserves_identifiers_and_prepositions() -> None:
    stub = _StubLLMProvider(
        LLMGenerationResponse(
            text="Explain Method 10.3 convergence",
            provider="gemini",
            model="gemini-test",
            finish_reason="STOP",
        )
    )
    resolver = FollowupQueryResolver(Settings(), provider_factory=lambda _s, _p: stub)
    question = "Explain its convergence in Section 10.2."
    res = asyncio.run(resolver.resolve(question, _make_history(), enable_rewrite=True))
    assert res.was_rewritten is True
    assert res.resolved_query == "Explain Method 10.3 convergence in Section 10.2"


def test_structural_identifiers_not_duplicated_and_connectors_preserved() -> None:
    stub = _StubLLMProvider(
        LLMGenerationResponse(
            text="Compare Algorithm 10.3 and Equation (10.16b) convergence",
            provider="gemini",
            model="gemini-test",
            finish_reason="STOP",
        )
    )
    resolver = FollowupQueryResolver(Settings(), provider_factory=lambda _s, _p: stub)
    question = (
        "Compare its Algorithm 10.3, Equation (10.16b), Figure 10.7, Table 10.2 "
        "from Subsection 10.2.1."
    )
    res = asyncio.run(resolver.resolve(question, _make_history(), enable_rewrite=True))
    assert res.was_rewritten is True
    assert res.resolved_query.count("Algorithm 10.3") == 1
    assert res.resolved_query.count("10.16b") == 1
    assert "Figure 10.7" in res.resolved_query
    assert "Table 10.2" in res.resolved_query
    assert "from Subsection 10.2.1" in res.resolved_query


def test_malformed_or_empty_rewrites_fall_back_safely() -> None:
    for bad_text in ("", "   ", "Explain Equations (10.13 and Method 10.3"):
        stub = _StubLLMProvider(
            LLMGenerationResponse(
                text=bad_text,
                provider="gemini",
                model="gemini-test",
                finish_reason="STOP",
            )
        )
        resolver = FollowupQueryResolver(Settings(), provider_factory=lambda _s, _p: stub)
        question = "Explain its Equations (10.13) and Method 10.3."
        res = asyncio.run(resolver.resolve(question, _make_history(), enable_rewrite=True))
        assert res.resolved_query == question
        assert res.was_rewritten is False
