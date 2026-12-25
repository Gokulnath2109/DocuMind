"""Regression tests for P0 advanced retrieval quality improvements."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.core.keyword_search import extract_query_terms, tokenize_keywords
from app.core.metadata_retrieval import apply_metadata_reranking, compute_metadata_alignment
from app.core.query_understanding import extract_compound_subqueries, parse_query_intent
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService


def _chunk(
    chunk_id: str,
    idx: int,
    content: str,
    *,
    doc_id: str = "ml-doc",
    chapter: str = "10 Generative Models",
    chapter_number: str = "10",
    section: str = "10.2 Cluster Analysis",
    section_number: str = "10.2",
    page_number: int = 272,
    rerank_score: float | None = None,
    similarity_score: float = 0.7,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        chunk_index=idx,
        content=content,
        similarity_score=similarity_score,
        rerank_score=rerank_score,
        source_metadata={
            "chapter": chapter,
            "chapter_number": chapter_number,
            "section": section,
            "section_number": section_number,
            "page_number": page_number,
            "page_numbers": [page_number],
        },
    )


def test_parse_query_intent_ignores_method_and_equation_numbers():
    for q in (
        "Explain Method 10.3 in detail.",
        "Explain Algorithm 10.3.",
        "Explain Equation (10.13).",
        "Explain Equations (10.13), (10.15), and (10.16) for Gaussian mixture models.",
        "Explain Eq. 10.15 and Eq. 10.16.",
        "See Figure 2.1 and Table 3.2.",
    ):
        intent = parse_query_intent(q)
        assert intent.explicit_section_number is None, f"False section match on {q!r}: {intent.explicit_section_number}"
        assert intent.explicit_subsection_number is None


def test_parse_query_intent_preserves_real_section_and_subsection_refs():
    assert parse_query_intent("Explain Section 10.2 in detail.").explicit_section_number == "10.2"
    assert parse_query_intent("Summarize 2.3 please.").explicit_section_number == "2.3"
    assert parse_query_intent("Explain Section 2.2.1.").explicit_subsection_number == "2.2.1"


def test_keyword_tokenization_preserves_dotted_identifiers():
    tokens = tokenize_keywords("Explain Equation (10.16) and Method 10.3.")
    assert "10.16" in tokens
    assert "10.3" in tokens
    terms = extract_query_terms("Explain Equations (10.13), (10.15), and (10.16).")
    assert "10.13" in terms
    assert "10.15" in terms
    assert "10.16" in terms


def test_extract_compound_subqueries_normalizes_clauses_cleanly():
    q_ml = "What is machine learning and what are its main types?"
    assert extract_compound_subqueries(q_ml) == [
        "machine learning",
        "main types of machine learning",
    ]

    q_em = "Explain the E-step and M-step of the EM algorithm for Gaussian mixture models."
    assert extract_compound_subqueries(q_em) == [
        "the E-step of the EM algorithm for Gaussian mixture models",
        "M-step of the EM algorithm for Gaussian mixture models",
    ]

    q_eqs = "Explain Equations (10.13), (10.15), and (10.16) for Gaussian mixture models."
    assert extract_compound_subqueries(q_eqs) == [
        "Equation (10.13)",
        "Equation (10.15)",
        "Equation (10.16)",
    ]


def test_metadata_alignment_boosts_exact_dotted_identifier_match():
    query = "Explain Equation (10.13) for Gaussian mixture models."
    intent = parse_query_intent(query)
    prose_chunk = _chunk(
        "c-prose",
        580,
        "Gaussian mixture models are weighted sums of Gaussian densities.",
        section="10.1 GMM",
        section_number="10.1",
        page_number=260,
        rerank_score=3.5,
    )
    eq_chunk = _chunk(
        "c-eq",
        606,
        "The complete-data log-likelihood is given by Equation (10.13).",
        rerank_score=2.8,
    )
    score_eq, info_eq = compute_metadata_alignment(eq_chunk, query, intent)
    assert score_eq > 0.3
    assert any(s.startswith("exact_identifier_match:equation:10.13") for s in info_eq.get("signals", []))

    reranked = apply_metadata_reranking([prose_chunk, eq_chunk], query, intent)
    assert reranked[0].chunk_id == "c-eq"


class _StubEmbeddingService:
    def embed_query(self, query: str):
        return SimpleNamespace(vector=[0.1] * 384)


class _StubQdrantRepo:
    def __init__(self, chunks: list[RetrievedChunk], search_pool: list[RetrievedChunk] | None = None) -> None:
        self._chunks = chunks
        self._search_pool = search_pool if search_pool is not None else chunks
        self.queries_seen: list[str] = []

    def search_points(self, query_vector, top_k=5, min_score=None, filters=None, owner_id=None):
        return list(self._search_pool[:top_k])

    def scroll_keyword_candidates(self, query_terms, limit=20, filters=None, owner_id=None):
        self.queries_seen.append(" ".join(query_terms))
        return list(self._search_pool[:limit])

    def get_chunks_by_indices(self, document_id, indices, owner_id=None):
        idx_set = set(indices)
        return [c for c in self._chunks if c.document_id == document_id and c.chunk_index in idx_set]


class _StubReranker:
    def rerank(self, query, chunks, top_n=None):
        out = [c.model_copy(update={"rerank_score": 2.0}) for c in chunks]
        return out[:top_n] if top_n is not None else out

    def rerank_with_queries(self, queries_and_chunks, top_n=None):
        out = [c.model_copy(update={"rerank_score": 2.0}) for _, c in queries_and_chunks]
        return out[:top_n] if top_n is not None else out


def test_compound_subqueries_run_with_document_id_and_continuation_neighbors_fill_top_k():
    doc_id = "67bdee5f-a1b9-4a3b-a0ba-0737b85a4f2c"
    c1 = _chunk("c1", 603, "EM algorithm overview", doc_id=doc_id, page_number=271)
    c2 = _chunk("c2", 604, "Complete-data log-likelihood", doc_id=doc_id, page_number=271)
    c3 = _chunk("c3", 605, "E-step and M-step formulation", doc_id=doc_id, page_number=272)
    c4 = _chunk("c4", 606, "Equation (10.13) derivation", doc_id=doc_id, page_number=272)

    # Put c3 and c4 in neighbor store only so continuation expansion is exercised
    qdrant_with_neighbors = _StubQdrantRepo([c1, c2, c3, c4], search_pool=[c1, c2])

    service = RetrievalService(
        settings=Settings(),
        embedding_service=_StubEmbeddingService(),
        qdrant_repository=qdrant_with_neighbors,
        reranker=_StubReranker(),
    )
    resp = service.search(
        RetrievalSearchRequest(
            query="Explain the E-step and M-step of the EM algorithm.",
            top_k=4,
            search_mode="hybrid",
            rerank=True,
            select_context=True,
            preserve_document_order=True,
            metadata_aware=True,
            filters=RetrievalFilters(document_id=doc_id),
        ),
        owner_id="owner-1",
    )
    assert len(qdrant_with_neighbors.queries_seen) == 2
    assert [c.chunk_index for c in resp.results] == [603, 604, 605, 606]


def test_multi_sentence_non_equation_query_does_not_split_across_sentences():
    q = "Explain the EM algorithm for Gaussian mixture models. Also summarize its limitations and convergence."
    assert extract_compound_subqueries(q) == []


def test_multi_equation_query_preserves_topic_and_emits_focused_subqueries():
    q = (
        "Explain the EM algorithm for learning a Gaussian Mixture Model from unlabelled data. "
        "Retrieve Equations (10.13), (10.14), (10.15), and every part of Equation (10.16), "
        "and explain their connection to Method 10.3."
    )
    subqs = extract_compound_subqueries(q)
    assert subqs == [
        "Explain the EM algorithm for learning a Gaussian Mixture Model from unlabelled data",
        "Equation (10.13)",
        "Equation (10.14)",
        "Equation (10.15)",
        "Equation (10.16)",
        "Method 10.3",
    ]


def test_method_10_3_does_not_match_bare_equation_10_3():
    query = "Explain Method 10.3 in detail."
    intent = parse_query_intent(query)
    eq_10_3_chunk = _chunk(
        "c-eq103",
        580,
        "The posterior probability is given by Equation (10.3).",
        section="10.1 GMM",
        section_number="10.1",
        page_number=260,
        rerank_score=3.0,
    )
    method_10_3_chunk = _chunk(
        "c-m103",
        603,
        "Method 10.3 summarizes the EM algorithm for Gaussian mixture models.",
        page_number=271,
        rerank_score=2.5,
    )
    score_eq, info_eq = compute_metadata_alignment(eq_10_3_chunk, query, intent)
    assert not any(
        s.startswith("exact_identifier_match:") for s in (info_eq.get("signals") or [])
    )
    score_m, info_m = compute_metadata_alignment(method_10_3_chunk, query, intent)
    assert score_m > score_eq
    assert any(
        "method:10.3" in s for s in (info_m.get("signals") or [])
    )


def test_math_heavy_chunk_with_negative_rerank_survives_when_protected():
    c_pos = _chunk("c-pos", 603, "Method 10.3 overview", rerank_score=5.0, similarity_score=0.8)
    c_math = _chunk("c-math", 608, "ln p(x) ... (10.15) ... (10.16a)", rerank_score=-5.3, similarity_score=0.5)
    c_noise = _chunk("c-noise", 10, "Unrelated preface", rerank_score=-4.0, similarity_score=0.4)

    kept = RetrievalService._filter_relevant_reranked(
        [c_pos, c_math, c_noise],
        has_structural_constraint=False,
        protected_chunk_ids={"c-math"},
    )
    assert [c.chunk_id for c in kept] == ["c-pos", "c-math"]


def test_end_to_end_multi_equation_and_method_10_3_coverage():
    doc_id = "67bdee5f-a1b9-4a3b-a0ba-0737b85a4f2c"
    query = (
        "Explain the EM algorithm for learning a Gaussian Mixture Model from unlabelled data. "
        "Retrieve Equations (10.13), (10.14), (10.15), and every part of Equation (10.16), "
        "and explain their connection to Method 10.3."
    )
    # Create 10 distracting Section 10.1 chunks that would otherwise crowd out fetch_k=20
    distractors = [
        _chunk(
            f"d-{i}",
            580 + i,
            f"Gaussian Mixture Model supervised learning discussion (10.3) part {i}.",
            doc_id=doc_id,
            section="10.1 GMM",
            section_number="10.1",
            page_number=260 + i,
        )
        for i in range(10)
    ]
    c_603 = _chunk("c-603", 603, "Method 10.3 outlines the EM algorithm for unlabelled data.", doc_id=doc_id, page_number=271)
    c_607 = _chunk("c-607", 607, "Complete-data log-likelihood (10.13) and lower bound (10.14).", doc_id=doc_id, page_number=272)
    c_608 = _chunk("c-608", 608, "Expected log-likelihood (10.15) and E-step update (10.16a).", doc_id=doc_id, page_number=272)
    c_609 = _chunk("c-609", 609, "M-step updates (10.16b) and covariance update (10.16c).", doc_id=doc_id, page_number=273)
    c_610 = _chunk("c-610", 610, "Putting this together, Method 10.3 alternates E-step and M-step.", doc_id=doc_id, page_number=273)

    all_chunks = distractors + [c_603, c_607, c_608, c_609, c_610]

    class _RealisticQdrant(_StubQdrantRepo):
        def search_points(self, query_vector, top_k=5, min_score=None, filters=None, owner_id=None):
            # Distractors dominate semantic search
            return list((distractors + [c_603, c_610, c_607, c_608, c_609])[:top_k])

        def scroll_keyword_candidates(self, query_terms, limit=20, filters=None, owner_id=None):
            self.queries_seen.append(" ".join(query_terms))
            terms_low = [t.lower() for t in query_terms]
            hits = [
                ch for ch in all_chunks
                if any(t in ch.content.lower() for t in terms_low)
            ]
            return hits[:limit]

    class _RealisticReranker(_StubReranker):
        def rerank_with_queries(self, queries_and_chunks, top_n=None):
            out = []
            for _, ch in queries_and_chunks:
                # Simulate negative CrossEncoder logit on math-dense c-608 and higher on distractors
                score = -5.3 if ch.chunk_id == "c-608" else (5.0 if ch.chunk_id.startswith("d-") else 3.0)
                out.append(ch.model_copy(update={"rerank_score": score}))
            out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            return out[:top_n] if top_n is not None else out

    service = RetrievalService(
        settings=Settings(),
        embedding_service=_StubEmbeddingService(),
        qdrant_repository=_RealisticQdrant(all_chunks),
        reranker=_RealisticReranker(),
    )
    resp = service.search(
        RetrievalSearchRequest(
            query=query,
            top_k=5,
            search_mode="hybrid",
            rerank=True,
            deduplicate=True,
            select_context=True,
            preserve_document_order=True,
            metadata_aware=True,
            filters=RetrievalFilters(document_id=doc_id),
        ),
        owner_id="owner-1",
    )
    joined_content = "\n".join(c.content for c in resp.results)
    for token in ("10.13", "10.14", "10.15", "10.16a", "10.16b", "10.16c", "Method 10.3"):
        assert token in joined_content, f"Missing {token} in final retrieved context"
