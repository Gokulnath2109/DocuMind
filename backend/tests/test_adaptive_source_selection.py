"""Regression tests for Adaptive Retrieval Filtering & Dynamic Source Selection (Tests A-K)."""

import asyncio
import uuid
from pathlib import Path
from typing import Any, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import Settings
from app.llm.base import LLMGenerationRequest, LLMGenerationResponse, LLMStreamChunk
from app.prompts.rag_prompts import INSUFFICIENT_CONTEXT_ANSWER
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.reranker_service import BaseReranker
from app.services.retrieval_service import RetrievalService


def _vec(a: float, b: float = 0.0, c: float = 0.0) -> List[float]:
    return [a, b, c] + [0.0] * 381


class _FakeEmbeddingModel:
    def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "mars" in tl or "unrelated" in tl:
                out.append(_vec(0.0, 0.0, 1.0))
            elif "machine learning" in tl or "gradient" in tl:
                out.append(_vec(0.0, 1.0, 0.0))
            else:
                out.append(_vec(1.0, 0.0, 0.0))
        return out


class _ScoreMapReranker(BaseReranker):
    """Deterministic reranker using token overlap or explicit content->score mapping."""

    def __init__(self, score_fn=None) -> None:
        self._score_fn = score_fn

    def rerank(self, query: str, chunks: Any, top_n: Optional[int] = None) -> List[Any]:
        q_terms = {w.strip("?.,!").lower() for w in query.split() if len(w.strip("?.,!")) >= 2}
        scored = []
        for chunk in chunks:
            if self._score_fn is not None:
                val = float(self._score_fn(query, chunk))
            else:
                cl = chunk.content.lower()
                val = float(sum(1 for t in q_terms if t in cl))
            scored.append(chunk.model_copy(update={"rerank_score": val}))
        scored.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0, reverse=True)
        return scored[:top_n] if top_n is not None else scored


class _StubLLMProvider:
    provider_name = "stub"
    model_name = "stub-model"

    def __init__(self, reply_text: str) -> None:
        self._reply_text = reply_text

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text=self._reply_text,
            provider=self.provider_name,
            model=self.model_name,
            finish_reason="STOP",
        )

    async def generate_stream(self, request: LLMGenerationRequest):
        for part in [self._reply_text[:18], self._reply_text[18:]]:
            if part:
                yield LLMStreamChunk(text=part)
        yield LLMStreamChunk(text="", finish_reason="STOP")


def _setup(tmp_path: Path, score_fn=None):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        default_top_k=5,
        max_top_k=50,
        max_context_chunks=5,
        qdrant_collection_name="test_adaptive_chunks",
    )
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    q_repo = QdrantVectorRepository(client, settings.qdrant_collection_name)
    emb = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _FakeEmbeddingModel(),
    )
    ret = RetrievalService(
        settings=settings,
        embedding_service=emb,
        qdrant_repository=q_repo,
        reranker=_ScoreMapReranker(score_fn=score_fn),
    )
    return settings, client, ret


def _seed(client: QdrantClient, collection: str, items: List[dict]) -> None:
    pts = []
    for item in items:
        cid = item.get("chunk_id") or str(uuid.uuid4())
        pts.append(
            PointStruct(
                id=point_id_for_chunk(cid),
                vector=item["vector"],
                payload={
                    "chunk_id": cid,
                    "document_id": item["document_id"],
                    "owner_id": item.get("owner_id", "user-1"),
                    "chunk_index": item["chunk_index"],
                    "content": item["content"],
                    "content_type": "text",
                    "source_metadata": item.get("source_metadata", {"type": "pdf", "page_number": 1}),
                },
            )
        )
    client.upsert(collection_name=collection, points=pts, wait=True)


def test_a_title_page_rejection(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Think Python 2nd Edition Version 2.4.1 Copyright All rights reserved.",
                "source_metadata": {"type": "pdf", "page_number": 1},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.85, 0.0),
                "content": "A variable is a name that refers to a value in Python.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(query="What is a variable?", search_mode="hybrid", top_k=5, rerank=True),
        owner_id="user-1",
    )
    assert len(resp.results) == 1
    assert resp.results[0].source_metadata["page_number"] == 31


def test_b_preface_rejection(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Preface\nHow this book came to be. Thank you to all contributors for helpful suggestions on Python.",
                "source_metadata": {"type": "pdf", "page_number": 7},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.9, 0.0),
                "content": "An assignment statement creates a new variable and gives it a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(query="What is an assignment statement in Python?", search_mode="hybrid", top_k=5, rerank=True),
        owner_id="user-1",
    )
    assert len(resp.results) == 1
    assert resp.results[0].source_metadata["page_number"] == 31


def test_c_explicit_preface_query_retained(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Preface\nThe author wrote this book to teach clear problem solving.",
                "source_metadata": {"type": "pdf", "page_number": 7},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.9, 0.0),
                "content": "Variables store references to objects.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(query="What does the author say in the preface?", search_mode="hybrid", top_k=5, rerank=True),
        owner_id="user-1",
    )
    assert any(c.source_metadata["page_number"] == 7 for c in resp.results)


def test_d_single_source_answer_no_forced_padding(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        return 4.5 if "variable is a name" in chunk.content.lower() else -5.2

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "A variable is a name that refers to a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.95, 0.0),
                "content": "Recursion allows a function to call itself repeatedly.",
                "source_metadata": {"type": "pdf", "page_number": 75},
            },
            {
                "document_id": doc_id,
                "chunk_index": 3,
                "vector": _vec(0.9, 0.0),
                "content": "Dictionaries map keys to values in hash tables.",
                "source_metadata": {"type": "pdf", "page_number": 110},
            },
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("A variable is a name that refers to a value [Source 1]."),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="What is a variable?", search_mode="hybrid", rerank=True, select_context=True),
            owner_id="user-1",
        )
    )
    assert resp.status == "completed"
    assert len(resp.sources) == 1
    assert resp.sources[0].source_metadata["page_number"] == 31


def test_e_two_source_answer(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        if "recursion" in chunk.content.lower():
            return -4.8
        return 3.2

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "A variable is a name that refers to a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.95, 0.0),
                "content": "An assignment statement creates a variable and binds a value.",
                "source_metadata": {"type": "pdf", "page_number": 32},
            },
            {
                "document_id": doc_id,
                "chunk_index": 3,
                "vector": _vec(0.9, 0.0),
                "content": "Recursion depth limits prevent infinite loops.",
                "source_metadata": {"type": "pdf", "page_number": 75},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(query="What is a variable and assignment?", search_mode="hybrid", top_k=5, rerank=True, select_context=True),
        owner_id="user-1",
    )
    assert len(resp.results) == 2


def test_f_no_relevant_candidates_refuses_safely(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        return -6.5

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": i,
                "vector": _vec(0.2, 0.0, 0.9),
                "content": f"Unrelated paragraph {i} about sorting algorithms.",
                "source_metadata": {"type": "pdf", "page_number": i},
            }
            for i in range(1, 4)
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("Should not be called"),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="What is the capital of Mars?", search_mode="hybrid", rerank=True, select_context=True),
            owner_id="user-1",
        )
    )
    assert resp.insufficient_context is True
    assert resp.status == "insufficient_context"
    assert resp.sources == []
    assert resp.answer == INSUFFICIENT_CONTEXT_ANSWER


def test_g_more_than_three_sources_allowed(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        return 3.0

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": i,
                "vector": _vec(1.0, 0.0),
                "content": f"Distinct Python concept {i}: explains topic {i} in detail.",
                "source_metadata": {"type": "pdf", "page_number": 30 + i},
            }
            for i in range(1, 5)
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(query="Python concepts", search_mode="hybrid", top_k=5, rerank=True, select_context=True),
        owner_id="user-1",
    )
    assert len(resp.results) == 4


def test_h_adjacent_chunk_preservation(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "An expression is a combination of values, variables, and operators.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.1, 0.0, 0.9),
                "content": "Continuing from the previous page, n + 25 evaluates to 42.",
                "source_metadata": {"type": "pdf", "page_number": 32},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="What is an expression?",
            search_mode="semantic",
            top_k=5,
            select_context=True,
            preserve_document_order=True,
        ),
        owner_id="user-1",
    )
    assert [c.source_metadata["page_number"] for c in resp.results] == [31, 32]


def test_i_document_scope_enforced(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    py_doc = str(uuid.uuid4())
    ml_doc = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": py_doc,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Python variables store references to values.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": ml_doc,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Machine learning gradient descent updates weights.",
                "source_metadata": {"type": "pdf", "page_number": 45},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="Python variables",
            search_mode="hybrid",
            top_k=5,
            rerank=True,
            filters=RetrievalFilters(document_id=py_doc),
        ),
        owner_id="user-1",
    )
    assert len(resp.results) == 1
    assert all(c.document_id == py_doc for c in resp.results)


def test_j_citation_integrity_excludes_rejected(tmp_path: Path) -> None:
    settings, client, ret = _setup(tmp_path)
    doc_id = str(uuid.uuid4())
    accepted_cid = str(uuid.uuid4())
    rejected_cid = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "chunk_id": rejected_cid,
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Think Python 2nd Edition Copyright All rights reserved.",
                "source_metadata": {"type": "pdf", "page_number": 1},
            },
            {
                "chunk_id": accepted_cid,
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.9, 0.0),
                "content": "A variable is a name that refers to a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("A variable refers to a value [Source 1]."),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="What is a variable?", search_mode="hybrid", rerank=True),
            owner_id="user-1",
        )
    )
    assert [s.chunk_id for s in resp.sources] == [accepted_cid]
    assert resp.sources[0].source_number == 1
    assert resp.sources[0].source_metadata["page_number"] == 31


def test_k_streaming_and_sync_consistency(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        return 4.0 if "variable" in chunk.content.lower() else -6.0

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "A variable is a name that refers to a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.9, 0.0),
                "content": "Unrelated appendix text.",
                "source_metadata": {"type": "pdf", "page_number": 200},
            },
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("A variable refers to a value [Source 1]."),
    )
    req = GenerationRequest(question="What is a variable?", search_mode="hybrid", rerank=True, select_context=True)
    sync_resp = asyncio.run(gen.generate_answer(req, owner_id="user-1"))

    async def _collect():
        evs = []
        async for ev in gen.generate_answer_stream(req, owner_id="user-1"):
            evs.append(ev)
        return evs

    stream_evs = asyncio.run(_collect())
    stream_resp = [e["response"] for e in stream_evs if e["type"] == "complete"][0]
    assert len(sync_resp.sources) == len(stream_resp.sources) == 1
    assert sync_resp.context_sufficiency == stream_resp.context_sufficiency
    assert sync_resp.insufficient_context == stream_resp.insufficient_context


def test_l_repeated_queries_consistent_and_technical_intro_preserved(tmp_path: Path) -> None:
    def _score_fn(query, chunk):
        cl = chunk.content.lower()
        if "variable is a name" in cl or "chapter 2" in cl:
            return 2.5
        if "object-oriented" in cl or "recursion" in cl:
            return -3.2
        return 0.5

    settings, client, ret = _setup(tmp_path, score_fn=_score_fn)
    doc_id = str(uuid.uuid4())
    _seed(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Think Python 2nd Edition Version 2.4.1 Copyright © 2015 Allen Downey. Permission is granted to copy.",
                "source_metadata": {"type": "pdf", "page_number": 1},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.95, 0.0),
                "content": "Chapter 2 Variables, expressions and statements. A variable is a name that refers to a value.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 3,
                "vector": _vec(0.85, 0.0),
                "content": "Object-oriented programming uses classes and methods.",
                "source_metadata": {"type": "pdf", "page_number": 150},
            },
            {
                "document_id": doc_id,
                "chunk_index": 4,
                "vector": _vec(0.85, 0.0),
                "content": "Recursion calls a function from within itself.",
                "source_metadata": {"type": "pdf", "page_number": 72},
            },
        ],
    )
    req = RetrievalSearchRequest(
        query="What is a variable in Python?",
        search_mode="hybrid",
        top_k=5,
        rerank=True,
        select_context=True,
    )
    r1 = ret.search(req, owner_id="user-1")
    r2 = ret.search(req, owner_id="user-1")
    assert [c.chunk_id for c in r1.results] == [c.chunk_id for c in r2.results]
    assert len(r1.results) == 1
    assert r1.results[0].source_metadata["page_number"] == 31
