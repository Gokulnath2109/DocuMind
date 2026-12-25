"""P1.2.3 regression tests for adjacent chunk reading-order restoration."""

from app.core.context_selector import order_adjacent_chunks, select_context_chunks
from app.prompts.rag_prompts import build_rag_prompt
from app.schemas.retrieval import RetrievedChunk
from app.services.generation_service import _to_source_citation


def _make_chunk(
    chunk_id: str,
    chunk_index: int,
    document_id: str = "ml-doc",
    content: str = "Sample equation text.",
    page_number: int = 273,
    rerank_score: float = 0.0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        similarity_score=0.7,
        rerank_score=rerank_score,
        source_metadata={
            "page_number": page_number,
            "page_numbers": [page_number],
            "section_number": "10.2",
        },
    )


def test_adjacent_chunks_609_608_reordered_to_608_609() -> None:
    c609 = _make_chunk("c-609", 609, content="w_i^(m) x_i,\n(10.16b)\nSigma_m = ... (10.16c)", rerank_score=-2.35)
    c608 = _make_chunk("c-608", 608, content="mu_m = 1 / sum w_i^(m) sum_{i=1}^n", page_number=272, rerank_score=-2.94)
    c614 = _make_chunk("c-614", 614, content="k-means objective (10.18)", page_number=275, rerank_score=-6.41)
    c597 = _make_chunk("c-597", 597, content="10.2 Cluster Analysis", page_number=269, rerank_score=-6.21)

    selected, _ = select_context_chunks(
        [c609, c608, c614, c597],
        max_chunks=5,
        max_tokens=1500,
        max_chars=6000,
        preserve_document_order=False,
    )
    assert [c.chunk_index for c in selected] == [608, 609, 614, 597]


def test_already_correct_order_unchanged() -> None:
    c608 = _make_chunk("c-608", 608)
    c609 = _make_chunk("c-609", 609)
    c614 = _make_chunk("c-614", 614)
    c597 = _make_chunk("c-597", 597)

    selected, _ = select_context_chunks(
        [c608, c609, c614, c597],
        max_chunks=5,
        max_tokens=1500,
        max_chars=6000,
        preserve_document_order=False,
    )
    assert [c.chunk_index for c in selected] == [608, 609, 614, 597]


def test_multiple_documents_maintain_independent_reading_order() -> None:
    # Different documents with adjacent-looking indices must NOT be grouped together
    a609 = _make_chunk("a-609", 609, document_id="doc-a")
    b608 = _make_chunk("b-608", 608, document_id="doc-b")
    assert [c.chunk_id for c in order_adjacent_chunks([a609, b608])] == ["a-609", "b-608"]

    # Each document independently restores its own adjacent chunks
    a608 = _make_chunk("a-608", 608, document_id="doc-a")
    b609 = _make_chunk("b-609", 609, document_id="doc-b")
    ordered = order_adjacent_chunks([a609, b609, a608, b608])
    assert [c.chunk_id for c in ordered] == ["a-608", "a-609", "b-608", "b-609"]


def test_non_adjacent_chunks_preserve_relevance_order_and_no_fabrication() -> None:
    c614 = _make_chunk("c-614", 614)
    c597 = _make_chunk("c-597", 597)
    selected, _ = select_context_chunks(
        [c614, c597],
        max_chunks=5,
        max_tokens=1500,
        max_chars=6000,
        preserve_document_order=False,
    )
    assert [c.chunk_index for c in selected] == [614, 597]
    assert len(selected) == 2


def test_compound_cross_document_query_context_selection() -> None:
    py10 = _make_chunk("py-10", 10, document_id="py-doc", content="Python variable assignment")
    ml609 = _make_chunk("ml-609", 609, document_id="ml-doc", content="w_i^(m) x_i (10.16b)")
    ml608 = _make_chunk("ml-608", 608, document_id="ml-doc", content="mu_m = 1 / sum w_i^(m)")
    py11 = _make_chunk("py-11", 11, document_id="py-doc", content="Python rebinding")

    selected, _ = select_context_chunks(
        [py10, ml609, ml608, py11],
        max_chunks=5,
        max_tokens=1500,
        max_chars=6000,
        preserve_document_order=False,
    )
    assert [c.chunk_id for c in selected] == ["py-10", "py-11", "ml-608", "ml-609"]


def test_context_token_limits_still_enforced() -> None:
    c609 = _make_chunk("c-609", 609, content="word " * 20)
    c608 = _make_chunk("c-608", 608, content="word " * 20)
    c614 = _make_chunk("c-614", 614, content="word " * 200)

    selected, total_tokens = select_context_chunks(
        [c609, c608, c614],
        max_chunks=5,
        max_tokens=60,
        max_chars=6000,
        preserve_document_order=False,
    )
    assert total_tokens <= 60
    assert [c.chunk_index for c in selected] == [608, 609]


def test_citation_ids_page_numbers_and_prompt_order_preserved() -> None:
    c609 = _make_chunk("c-609", 609, content="w_i^(m) x_i (10.16b)", page_number=273)
    c608 = _make_chunk("c-608", 608, content="mu_m = 1 / sum w_i^(m)", page_number=272)

    selected, _ = select_context_chunks([c609, c608], preserve_document_order=False)
    citations = [
        _to_source_citation(idx, ch, query="Explain Equation (10.16b)")
        for idx, ch in enumerate(selected, start=1)
    ]
    assert citations[0].chunk_id == "c-608"
    assert citations[0].source_metadata["page_number"] == 272
    assert citations[1].chunk_id == "c-609"
    assert citations[1].source_metadata["page_number"] == 273

    prompt = build_rag_prompt("Explain Equation (10.16b)", selected)
    assert prompt.user_prompt.index('chunk_id="c-608"') < prompt.user_prompt.index('chunk_id="c-609"')


def test_composite_document_chunk_id_survives_across_documents() -> None:
    a_next = _make_chunk("shared-id", 11, document_id="doc-a", content="doc-a 11")
    b_prev = _make_chunk("shared-id", 4, document_id="doc-b", content="doc-b 4")
    a_prev = _make_chunk("a-10", 10, document_id="doc-a", content="doc-a 10")
    b_next = _make_chunk("b-5", 5, document_id="doc-b", content="doc-b 5")

    ordered = order_adjacent_chunks([a_next, b_next, a_prev, b_prev])
    assert [(c.document_id, c.chunk_id, c.chunk_index) for c in ordered] == [
        ("doc-a", "a-10", 10),
        ("doc-a", "shared-id", 11),
        ("doc-b", "shared-id", 4),
        ("doc-b", "b-5", 5),
    ]
