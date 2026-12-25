"""Regression tests for P0.2 generation, context quality, and math glyph normalization."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.core.metadata_retrieval import (
    compute_metadata_alignment,
    is_equation_definition,
    is_method_block,
)
from app.core.query_understanding import parse_query_intent
from app.core.text_cleaner import clean_text, normalize_math_glyphs
from app.prompts.rag_prompts import build_rag_prompt
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.generation_service import GenerationService, _resolve_dominant_pdf_page, _to_source_citation
from app.services.retrieval_service import RetrievalService


def _chunk(
    chunk_id: str,
    idx: int,
    content: str,
    *,
    doc_id: str = "67bdee5f-a1b9-4a3b-a0ba-0737b85a4f2c",
    page_number: int = 272,
    rerank_score: float = 3.0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        chunk_index=idx,
        content=content,
        similarity_score=0.75,
        rerank_score=rerank_score,
        source_metadata={
            "chapter": "10 Generative Models",
            "chapter_number": "10",
            "section": "10.2 Cluster Analysis",
            "section_number": "10.2",
            "page_number": page_number,
            "page_numbers": [page_number],
        },
    )


def test_equation_definition_vs_prose_back_reference():
    def_chunk = "Q(theta) = E[ln p(X, y | theta)]\n\n(10.13)\n\nThe first expression..."
    ref_chunk = "When we plug this expression into (10.13), we get\n\nQ(theta) = ...\n\n(10.14)\n"
    assert is_equation_definition(def_chunk, "10.13") is True
    assert is_equation_definition(ref_chunk, "10.13") is False
    assert is_equation_definition(ref_chunk, "10.14") is True

    query = "Explain Equation (10.13)."
    intent = parse_query_intent(query)
    s_def, _ = compute_metadata_alignment(_chunk("c606", 606, def_chunk), query, intent)
    s_ref, _ = compute_metadata_alignment(_chunk("c607", 607, ref_chunk), query, intent)
    assert s_def > s_ref


def test_method_10_3_algorithm_block_prioritization():
    algo_chunk = _chunk(
        "c603",
        603,
        "Data: Unlabelled training data\nResult: Gaussian mixture model\n1 Initialise\nuntil convergence\nMethod 10.3: Unsupervised learning of the GMM",
        page_number=271,
    )
    disc_chunk = _chunk(
        "c610",
        610,
        "Putting this together, one iteration corresponds to Method 10.3. Poor initialisation can converge to local optima.",
        page_number=273,
    )
    assert is_method_block(algo_chunk.content, "10.3") is True
    assert is_method_block(disc_chunk.content, "10.3") is False

    query = "Explain Method 10.3."
    intent = parse_query_intent(query)
    s_algo, info_algo = compute_metadata_alignment(algo_chunk, query, intent)
    s_disc, _ = compute_metadata_alignment(disc_chunk, query, intent)
    assert s_algo > s_disc
    assert any("method:10.3:block" in s for s in (info_algo.get("signals") or []))


def test_cross_chunk_equation_completeness_and_budget_enforcement():
    doc_id = "67bdee5f-a1b9-4a3b-a0ba-0737b85a4f2c"
    c603 = _chunk("c603", 603, "Data: T\nResult: GMM\nuntil convergence\nMethod 10.3: Learn GMM", page_number=271)
    c606 = _chunk("c606", 606, "E-step:\nQ(theta) = sum ln p(X, y | theta)\n(10.13)\nln p(X,y|theta) = sum { ln N", page_number=272)
    c607 = _chunk("c607", 607, "x_i | mu, Sigma + ln pi }.\n(10.14)\nPlugging into (10.13) gives Q(theta) = sum w_i", page_number=272)
    c608 = _chunk("c608", 608, "x_i | mu + ln pi.\n(10.15)\nM-step:\npi_m = 1/n sum w_i(m)\n(10.16a)\nmu_m = 1/sum w_i", page_number=272)
    c609 = _chunk("c609", 609, "w_i(m) x_i,\n(10.16b)\nSigma_m = 1/sum w_i(m) sum w_i(m)(x_i - mu_m)(x_i - mu_m)^T.\n(10.16c)", page_number=273)
    c610 = _chunk("c610", 610, "Method 10.3 convergence discussion and local optima.", page_number=273)
    pool = [c603, c606, c607, c608, c609, c610]

    class _StubEmb:
        def embed_query(self, q):
            return SimpleNamespace(vector=[0.1] * 384)

    class _StubQdrant:
        def search_points(self, query_vector, top_k=5, min_score=None, filters=None, owner_id=None):
            return list(pool[:top_k])

        def scroll_keyword_candidates(self, query_terms, limit=20, filters=None, owner_id=None):
            return list(pool[:limit])

        def get_chunks_by_indices(self, document_id, indices, owner_id=None):
            return [c for c in pool if c.chunk_index in set(indices)]

    class _StubReranker:
        def rerank_with_queries(self, pairs, top_n=None):
            out = [c.model_copy(update={"rerank_score": 4.0 if c.chunk_index != 608 else -4.5}) for _, c in pairs]
            out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            return out[:top_n] if top_n is not None else out

    service = RetrievalService(
        settings=Settings(),
        embedding_service=_StubEmb(),
        qdrant_repository=_StubQdrant(),
        reranker=_StubReranker(),
    )
    query = (
        "Explain the EM algorithm. Explain Equations (10.13), (10.14), (10.15), "
        "and (10.16a), (10.16b), (10.16c), and Method 10.3."
    )
    resp = service.search(
        RetrievalSearchRequest(
            query=query,
            top_k=5,
            search_mode="hybrid",
            rerank=True,
            select_context=True,
            preserve_document_order=True,
            metadata_aware=True,
            filters=RetrievalFilters(document_id=doc_id),
        ),
        owner_id="owner-1",
    )
    indices = [c.chunk_index for c in resp.results]
    for required in (603, 606, 607, 608, 609):
        assert required in indices
    assert (resp.total_tokens or 0) <= 1500
    assert sum(len(c.content) for c in resp.results) <= 6000


def test_math_glyph_normalization_and_prose_preservation():
    raw_math = "b𝚺𝑚 = 1\nÍ𝑛\n𝑖=1 𝑤𝑖(𝑚)(x𝑖 − b𝝁𝑚)(x𝑖 − b𝝁𝑚)T, b𝜋𝑚, b𝜽, ∑︁"
    norm = normalize_math_glyphs(raw_math)
    assert "b𝚺" not in norm
    assert "b𝝁" not in norm
    assert "b𝜋" not in norm
    assert "b𝜽" not in norm
    assert "Í𝑛" not in norm
    assert "\ufe01" not in norm
    assert "𝚺\u0302𝑚" in norm
    assert "𝝁\u0302𝑚" in norm
    assert "∑𝑛" in norm

    prose = "The blue box and Índice and b = 5 and b is a variable."
    assert clean_text(prose) == prose


def test_multipart_generation_prompt_and_token_budget():
    c = _chunk("c609", 609, "b𝚺𝑚 = 1/Í𝑛 𝑤𝑖(𝑚)", page_number=273)
    multi_q = "Explain Equations (10.13), (10.14), (10.15), (10.16), and Method 10.3."
    simple_q = "What is supervised learning?"

    b_multi = build_rag_prompt(multi_q, [c])
    b_simple = build_rag_prompt(simple_q, [c])
    assert "complete, structured explanation" in b_multi.user_prompt
    assert "𝚺\u0302𝑚" in b_multi.user_prompt
    assert "answer concisely" in b_simple.user_prompt

    gen = GenerationService(settings=Settings(), retrieval_service=None)  # type: ignore[arg-type]
    assert gen._resolve_max_output_tokens(multi_q, None) >= 1536
    assert gen._resolve_max_output_tokens(simple_q, None) == 1024
    assert gen._resolve_max_output_tokens(multi_q, 800) == 800


def test_citation_integrity_preserved():
    ch = _chunk("c606", 606, "Equation (10.13)", page_number=272)
    cit = _to_source_citation(1, ch, query="Explain Equation (10.13).")
    assert cit.source_number == 1
    assert cit.chunk_id == "c606"
    assert cit.chunk_index == 606
    assert cit.source_metadata["page_number"] == 272
