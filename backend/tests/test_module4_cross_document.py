"""Module 4 regression tests for cross-document compound-query retrieval."""

from unittest.mock import MagicMock

from app.core.config import Settings
from app.core.query_understanding import extract_compound_subqueries
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService


def test_extract_compound_subqueries_splits_only_compound_queries():
    assert extract_compound_subqueries("How do Python variables and k-NN classifiers work?") == [
        "How does Python variables work?",
        "How does k-NN classifiers work?",
    ]
    assert extract_compound_subqueries(
        "How do Python variables, decision trees, and k-NN classifiers work?"
    ) == [
        "How does Python variables work?",
        "How does decision trees work?",
        "How does k-NN classifiers work?",
    ]
    assert extract_compound_subqueries("Compare gradient descent vs decision trees") == [
        "gradient descent",
        "decision trees",
    ]
    assert extract_compound_subqueries("What does an assignment statement do in Python?") == []
    assert extract_compound_subqueries("Explain Section 2.3 in the Python book only.") == []


def test_cross_document_retrieval_balances_relevant_subqueries_and_preserves_single_doc():
    settings = Settings(default_top_k=5, reranker_max_candidates=20)
    emb = MagicMock()
    emb.embed_query.return_value = MagicMock(vector=[0.1] * settings.qdrant_vector_size)

    py_id = "00000000-0000-0000-0000-000000000001"
    ml_id = "00000000-0000-0000-0000-000000000002"

    py_c1 = RetrievedChunk(
        chunk_id="py-1",
        document_id=py_id,
        chunk_index=0,
        content="Variables in Python bind names to objects.",
        similarity_score=0.82,
        source_metadata={"page_number": 31, "chapter_number": "2", "section_number": "2.1"},
    )
    ml_c1 = RetrievedChunk(
        chunk_id="ml-1",
        document_id=ml_id,
        chunk_index=0,
        content="k-NN classifiers predict labels using nearest neighbors.",
        similarity_score=0.85,
        source_metadata={"page_number": 31, "chapter_number": "2", "section_number": "2.2"},
    )
    ml_c2 = RetrievedChunk(
        chunk_id="ml-2",
        document_id=ml_id,
        chunk_index=1,
        content="k-NN decision boundaries depend on k.",
        similarity_score=0.84,
        source_metadata={"page_number": 32, "chapter_number": "2", "section_number": "2.2"},
    )

    qdrant = MagicMock()

    def _search_points(query_vector, top_k, min_score=None, filters=None, owner_id=None):
        assert owner_id == "owner-1"
        if filters and filters.document_id == py_id:
            return [py_c1]
        return [ml_c1, ml_c2, py_c1]

    def _scroll_kw(query_terms, limit, filters=None, owner_id=None):
        assert owner_id == "owner-1"
        joined = " ".join(t.lower() for t in query_terms)
        if "python" in joined and "variables" in joined:
            return [py_c1]
        if "k-nn" in joined or "classifiers" in joined or "knn" in joined:
            return [ml_c1, ml_c2]
        return [ml_c1, ml_c2, py_c1]

    qdrant.search_points.side_effect = _search_points
    qdrant.scroll_keyword_candidates.side_effect = _scroll_kw

    class _FakeReranker:
        def rerank(self, query, chunks, top_n=None):
            return [c.model_copy(update={"rerank_score": 2.0}) for c in chunks]

        def rerank_with_queries(self, queries_and_chunks, top_n=None):
            out = []
            for q, c in queries_and_chunks:
                if "python" in q.lower() and c.document_id == py_id:
                    score = 3.5
                elif "k-nn" in q.lower() and c.document_id == ml_id:
                    score = 4.0 if c.chunk_id == "ml-1" else 3.8
                else:
                    score = -2.0
                out.append(c.model_copy(update={"rerank_score": score}))
            out.sort(key=lambda x: x.rerank_score, reverse=True)
            return out

    svc = RetrievalService(
        settings=settings,
        embedding_service=emb,
        qdrant_repository=qdrant,
        reranker=_FakeReranker(),
    )

    # 1. Compound cross-doc query returns both docs
    cross_res = svc.search(
        RetrievalSearchRequest(
            query="How do Python variables and k-NN classifiers work?",
            search_mode="hybrid",
            top_k=3,
            rerank=True,
            deduplicate=True,
            select_context=True,
            metadata_aware=True,
        ),
        owner_id="owner-1",
    )
    doc_ids = {r.document_id for r in cross_res.results}
    assert doc_ids == {py_id, ml_id}

    # 2. Document-scoped query preserves single-doc isolation
    scoped_res = svc.search(
        RetrievalSearchRequest(
            query="How do Python variables and k-NN classifiers work?",
            search_mode="hybrid",
            top_k=3,
            rerank=True,
            filters=RetrievalFilters(document_id=py_id),
        ),
        owner_id="owner-1",
    )
    assert all(r.document_id == py_id for r in scoped_res.results)


def test_cross_document_does_not_force_irrelevant_document():
    settings = Settings(default_top_k=5)
    emb = MagicMock()
    emb.embed_query.return_value = MagicMock(vector=[0.1] * settings.qdrant_vector_size)

    ml_c1 = RetrievedChunk(
        chunk_id="ml-1",
        document_id="doc-ml",
        chunk_index=0,
        content="k-NN classifiers use distance metrics.",
        similarity_score=0.85,
        source_metadata={"page_number": 31},
    )
    unrelated_c = RetrievedChunk(
        chunk_id="py-unrel",
        document_id="doc-py",
        chunk_index=0,
        content="Chapter 19 exercise list.",
        similarity_score=0.20,
        source_metadata={"page_number": 228},
    )
    qdrant = MagicMock()
    qdrant.search_points.return_value = [ml_c1, unrelated_c]
    qdrant.scroll_keyword_candidates.return_value = [ml_c1, unrelated_c]

    class _SelectiveReranker:
        def rerank(self, query, chunks, top_n=None):
            return [c.model_copy(update={"rerank_score": 2.0}) for c in chunks]

        def rerank_with_queries(self, queries_and_chunks, top_n=None):
            out = []
            for q, c in queries_and_chunks:
                score = 3.5 if c.document_id == "doc-ml" else -2.5
                out.append(c.model_copy(update={"rerank_score": score}))
            out.sort(key=lambda x: x.rerank_score, reverse=True)
            return out

    svc = RetrievalService(
        settings=settings,
        embedding_service=emb,
        qdrant_repository=qdrant,
        reranker=_SelectiveReranker(),
    )
    res = svc.search(
        RetrievalSearchRequest(
            query="How do quantum rockets and k-NN classifiers work?",
            search_mode="hybrid",
            top_k=5,
            rerank=True,
            metadata_aware=True,
        ),
        owner_id="owner-2",
    )
    assert [r.document_id for r in res.results] == ["doc-ml"]


def test_stage_timer_accumulates_repeated_stages_and_preserves_total():
    import time
    from app.core.timing import StageTimer, reset_current_timer, set_current_timer

    timer = StageTimer()
    timer.record("query_embedding_ms", 10.25)
    timer.record("query_embedding_ms", 15.5)
    timer.record("semantic_retrieval_ms", 22.0)
    timer.record("optional_stage_ms", None)

    with timer.measure("query_embedding_ms"):
        time.sleep(0.005)

    out = timer.to_dict()
    assert out["query_embedding_ms"] > 25.75
    assert out["semantic_retrieval_ms"] == 22.0
    assert out["optional_stage_ms"] is None
    assert out["total_backend_ms"] >= 0.0

    # Verify compound query accumulates repeated embedding & keyword retrieval stages
    settings = Settings(default_top_k=5)
    emb = MagicMock()

    def _slow_embed(q):
        time.sleep(0.01)
        return MagicMock(vector=[0.1] * settings.qdrant_vector_size)

    emb.embed_query.side_effect = _slow_embed
    c1 = RetrievedChunk(
        chunk_id="t-1",
        document_id="00000000-0000-0000-0000-000000000001",
        chunk_index=0,
        content="Python variables bind names.",
        similarity_score=0.8,
        source_metadata={"page_number": 31},
    )
    qdrant = MagicMock()
    qdrant.search_points.return_value = [c1]

    def _slow_kw(*args, **kwargs):
        time.sleep(0.01)
        return [c1]

    qdrant.scroll_keyword_candidates.side_effect = _slow_kw
    reranker = MagicMock()
    reranker.rerank_with_queries.return_value = [c1.model_copy(update={"rerank_score": 2.0})]

    svc = RetrievalService(
        settings=settings,
        embedding_service=emb,
        qdrant_repository=qdrant,
        reranker=reranker,
    )
    compound_timer = StageTimer()
    tok = set_current_timer(compound_timer)
    try:
        svc.search(
            RetrievalSearchRequest(
                query="How do Python variables and k-NN classifiers work?",
                search_mode="hybrid",
                top_k=5,
                rerank=True,
                metadata_aware=True,
            ),
            owner_id="owner-t",
        )
    finally:
        reset_current_timer(tok)

    timings = compound_timer.to_dict()
    assert emb.embed_query.call_count == 2
    assert qdrant.scroll_keyword_candidates.call_count == 2
    assert timings["query_embedding_ms"] >= 15.0
    assert timings["keyword_retrieval_ms"] >= 15.0
    stage_sum = sum(
        v for k, v in timings.items() if k != "total_backend_ms" and isinstance(v, (int, float))
    )
    assert timings["total_backend_ms"] >= stage_sum


def test_compound_query_with_trailing_instruction_sentence_decomposes_and_balances_docs():
    # A & B: Multi-sentence compound query decomposes sentence-locally without crossing boundaries
    q_multi = "How do Python variables and k-NN classifiers work? Explain both concepts separately."
    assert extract_compound_subqueries(q_multi) == [
        "How does Python variables work?",
        "How does k-NN classifiers work?",
    ]
    assert extract_compound_subqueries("How do Python variables and k-NN classifiers work?") == [
        "How does Python variables work?",
        "How does k-NN classifiers work?",
    ]
    # C: Independent sentences must NOT be combined across sentence boundaries
    assert extract_compound_subqueries("Explain the EM algorithm. Retrieve X and Y.") == []

    # E: Isolated RetrievalService returns both Python variables and k-NN results
    settings = Settings(default_top_k=5, reranker_max_candidates=20)
    emb = MagicMock()

    def _embed_query(text: str):
        tag = 1.0 if "python" in text.lower() else 2.0
        return MagicMock(vector=[tag] + [0.1] * (settings.qdrant_vector_size - 1))

    emb.embed_query.side_effect = _embed_query

    py_id = "00000000-0000-0000-0000-000000000001"
    ml_id = "00000000-0000-0000-0000-000000000002"
    py_chunk = RetrievedChunk(
        chunk_id="py-var",
        document_id=py_id,
        chunk_index=10,
        content="A variable is a name that refers to a value.",
        similarity_score=0.80,
        source_metadata={"page_number": 36},
    )
    ml_chunk = RetrievedChunk(
        chunk_id="ml-knn",
        document_id=ml_id,
        chunk_index=66,
        content="The k-nearest neighbours (k-NN) classifier predicts labels from nearest points.",
        similarity_score=0.88,
        source_metadata={"page_number": 29},
    )

    qdrant = MagicMock()

    def _search_points(query_vector, top_k, min_score=None, filters=None, owner_id=None):
        return [py_chunk, ml_chunk] if query_vector[0] == 1.0 else [ml_chunk, py_chunk]

    qdrant.search_points.side_effect = _search_points

    def _scroll_kw(query_terms, limit, filters=None, owner_id=None):
        joined = " ".join(t.lower() for t in query_terms)
        if "python" in joined and "variables" in joined:
            return [py_chunk]
        if "classifiers" in joined or "nn" in joined:
            return [ml_chunk]
        return [ml_chunk]

    qdrant.scroll_keyword_candidates.side_effect = _scroll_kw

    class _DualReranker:
        def rerank(self, query, chunks, top_n=None):
            return [c.model_copy(update={"rerank_score": 1.0}) for c in chunks]

        def rerank_with_queries(self, queries_and_chunks, top_n=None):
            out = []
            for sq, ch in queries_and_chunks:
                if "python" in sq.lower() and ch.document_id == py_id:
                    score = 3.6
                elif "k-nn" in sq.lower() and ch.document_id == ml_id:
                    score = 4.0
                else:
                    score = -2.0
                out.append(ch.model_copy(update={"rerank_score": score}))
            out.sort(key=lambda x: x.rerank_score, reverse=True)
            return out

    svc = RetrievalService(
        settings=settings,
        embedding_service=emb,
        qdrant_repository=qdrant,
        reranker=_DualReranker(),
    )
    res = svc.search(
        RetrievalSearchRequest(
            query=q_multi,
            search_mode="hybrid",
            top_k=5,
            rerank=True,
            deduplicate=True,
            select_context=True,
            metadata_aware=True,
        ),
        owner_id="owner-1",
    )
    doc_ids = {c.document_id for c in res.results}
    assert py_id in doc_ids
    assert ml_id in doc_ids
