"""Comprehensive regression tests for DocuMind RAG retrieval audit fixes (Tests 1-10)."""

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
from app.repositories.conversation_repository import JsonConversationRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.message_repository import JsonMessageRepository
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.conversation import ConversationMessageRequest
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.generation_service import GenerationService
from app.services.reranker_service import BaseReranker
from app.services.retrieval_service import RetrievalService


def _vec(a: float, b: float = 0.0, c: float = 0.0) -> List[float]:
    return [a, b, c] + [0.0] * 381


class _KeywordAwareFakeEmbeddingModel:
    def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "overfitting" in tl or "machine learning" in tl:
                out.append(_vec(0.0, 1.0, 0.0))
            elif "python" in tl or "assignment" in tl or "statement" in tl or "expression" in tl or "17" in tl:
                out.append(_vec(1.0, 0.0, 0.0))
            else:
                out.append(_vec(0.0, 0.0, 1.0))
        return out


class _DeterministicReranker(BaseReranker):
    """Scores chunks by query-token overlap so reranker behavior is deterministic in tests."""

    def rerank(self, query: str, chunks: Any, top_n: Optional[int] = None) -> List[Any]:
        q_terms = {w.strip("?.,!").lower() for w in query.split() if len(w.strip("?.,!")) >= 2}
        scored = []
        for chunk in chunks:
            cl = chunk.content.lower()
            hits = sum(1 for t in q_terms if t in cl)
            scored.append(chunk.model_copy(update={"rerank_score": float(hits)}))
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_n] if top_n is not None else scored


class _StubLLMProvider:
    provider_name = "stub"
    model_name = "stub-model"

    def __init__(self, reply_text: str) -> None:
        self._reply_text = reply_text
        self.calls: List[LLMGenerationRequest] = []

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        self.calls.append(request)
        return LLMGenerationResponse(
            text=self._reply_text,
            provider=self.provider_name,
            model=self.model_name,
            finish_reason="STOP",
        )

    async def generate_stream(self, request: LLMGenerationRequest):
        self.calls.append(request)
        for part in [self._reply_text[:20], self._reply_text[20:]]:
            if part:
                yield LLMStreamChunk(text=part)
        yield LLMStreamChunk(text="", finish_reason="STOP")


def _build_env(tmp_path: Path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        default_top_k=5,
        max_top_k=50,
        qdrant_collection_name="test_audit_chunks",
    )
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    q_repo = QdrantVectorRepository(client, settings.qdrant_collection_name)
    emb_service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _KeywordAwareFakeEmbeddingModel(),
    )
    ret_service = RetrievalService(
        settings=settings,
        embedding_service=emb_service,
        qdrant_repository=q_repo,
        reranker=_DeterministicReranker(),
    )
    return settings, client, q_repo, ret_service


def _seed_points(client: QdrantClient, collection: str, items: List[dict]) -> None:
    points = []
    for item in items:
        cid = item.get("chunk_id") or str(uuid.uuid4())
        points.append(
            PointStruct(
                id=point_id_for_chunk(cid),
                vector=item["vector"],
                payload={
                    "chunk_id": cid,
                    "document_id": item["document_id"],
                    "owner_id": item.get("owner_id", "user-1"),
                    "chunk_index": item["chunk_index"],
                    "content": item["content"],
                    "content_type": item.get("content_type", "text"),
                    "source_metadata": item.get("source_metadata", {"type": "pdf", "page_number": 1}),
                },
            )
        )
    client.upsert(collection_name=collection, points=points, wait=True)


def test_1_document_isolation(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_a,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Python variables and assignment statements bind names to values.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_b,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Machine learning Python assignment statements in neural pipelines.",
                "source_metadata": {"type": "pdf", "page_number": 10},
            },
        ],
    )
    for mode in ("semantic", "keyword", "hybrid"):
        resp = ret.search(
            RetrievalSearchRequest(
                query="Python assignment statements",
                search_mode=mode,
                top_k=5,
                filters=RetrievalFilters(document_id=doc_a),
                rerank=True,
            ),
            owner_id="user-1",
        )
        assert resp.results, f"Expected results for mode={mode}"
        assert all(c.document_id == doc_a for c in resp.results)


def test_2_irrelevant_boilerplate_rejection(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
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
                "vector": _vec(1.0, 0.0),
                "content": "2.2 Assignment statements . . . . . . . . . 11\n2.3 Expressions and statements . . . . . . . 13",
                "source_metadata": {"type": "pdf", "page_number": 13},
            },
            {
                "document_id": doc_id,
                "chunk_index": 3,
                "vector": _vec(0.95, 0.0),
                "content": "An assignment statement creates a new variable and gives it a value, such as message = 'Hello'.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="What is an assignment statement?",
            search_mode="hybrid",
            top_k=3,
            rerank=True,
        ),
        owner_id="user-1",
    )
    assert resp.results[0].source_metadata["page_number"] == 31


def test_3_paraphrased_query_consistency_beyond_100_scroll_limit(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    # Seed 140 distractor chunks containing 'n' and 'value' so a 100-item unranked scroll would truncate.
    distractors = [
        {
            "chunk_id": f"00000000-0000-0000-0000-{i:012d}",
            "document_id": doc_id,
            "chunk_index": i + 1,
            "vector": _vec(0.0, 0.0, 1.0),
            "content": f"Distractor paragraph {i} discussing value of variable n in general math.",
            "source_metadata": {"type": "pdf", "page_number": i + 1},
        }
        for i in range(140)
    ]
    target = {
        "chunk_id": "ffffffff-ffff-ffff-ffff-ffffffffffff",
        "document_id": doc_id,
        "chunk_index": 141,
        "vector": _vec(0.8, 0.0, 0.0),
        "content": "In this example, n has the value 17 and n + 25 has the value 42.",
        "source_metadata": {"type": "pdf", "page_number": 32},
    }
    _seed_points(client, settings.qdrant_collection_name, distractors + [target])

    for q in (
        "What is the value of n + 25 when n is 17?",
        "If n has the value 17, what is n + 25?",
        "Give an example where n is 17 and evaluate n + 25",
    ):
        resp = ret.search(
            RetrievalSearchRequest(query=q, search_mode="hybrid", top_k=5, rerank=True),
            owner_id="user-1",
        )
        assert any("value 42" in c.content for c in resp.results), f"Missed page 32 for query: {q}"


def test_4_adjacent_page_retrieval(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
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
                "content": "For example, n + 25 evaluates to 42 when n is 17.",
                "source_metadata": {"type": "pdf", "page_number": 32},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="What is an expression?",
            search_mode="semantic",
            top_k=3,
            select_context=True,
            preserve_document_order=True,
        ),
        owner_id="user-1",
    )
    pages = [c.source_metadata.get("page_number") for c in resp.results]
    assert 31 in pages and 32 in pages


def test_5_statement_versus_expression(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "2.3 Expressions and statements . . . . . . . . 13",
                "source_metadata": {"type": "pdf", "page_number": 13},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.95, 0.0),
                "content": "A statement is a unit of code that has an effect, whereas an expression has a value. Example: print(n) vs n + 25.",
                "source_metadata": {"type": "pdf", "page_number": 32},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="What is the difference between statements and expressions?",
            search_mode="hybrid",
            top_k=2,
            rerank=True,
        ),
        owner_id="user-1",
    )
    assert resp.results[0].source_metadata["page_number"] == 32


def test_6_citation_verification(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "chunk_index": 5,
                "vector": _vec(1.0, 0.0),
                "content": "In Python, n = 17 assigns 17 to n [example].",
                "source_metadata": {"type": "pdf", "page_number": 32},
            }
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("The value is assigned with n = 17 [Source 1]."),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="How is 17 assigned to n?", search_mode="hybrid"),
            owner_id="user-1",
        )
    )
    assert resp.status == "completed"
    assert len(resp.sources) == 1
    assert resp.sources[0].chunk_id == chunk_id
    assert resp.sources[0].document_id == doc_id
    assert resp.sources[0].source_metadata["page_number"] == 32


def test_7_insufficient_context_on_missing_topic(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Python variables and expressions.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            }
        ],
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider("Should not be called"),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(
                question="What is the capital of Mars?",
                search_mode="semantic",
                confidence_threshold=0.8,
            ),
            owner_id="user-1",
        )
    )
    assert resp.insufficient_context is True
    assert resp.status == "insufficient_context"
    assert resp.answer == INSUFFICIENT_CONTEXT_ANSWER


def test_8_sufficiency_consistency_sync_and_stream(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Python variables store values.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            }
        ],
    )
    contradictory = (
        "The provided documents do not contain sufficient information to answer this question. "
        "However, quantum entanglement is a physical phenomenon."
    )
    gen = GenerationService(
        settings=settings,
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubLLMProvider(contradictory),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="Explain quantum entanglement", search_mode="semantic"),
            owner_id="user-1",
        )
    )
    assert resp.insufficient_context is True
    assert resp.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert resp.sources == []

    async def _collect_stream():
        events = []
        async for ev in gen.generate_answer_stream(
            GenerationRequest(question="Explain quantum entanglement", search_mode="semantic"),
            owner_id="user-1",
        ):
            events.append(ev)
        return events

    events = asyncio.run(_collect_stream())
    complete = [e["response"] for e in events if e["type"] == "complete"][0]
    assert complete.insufficient_context is True
    assert complete.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert complete.sources == []


def test_9_conversational_isolation(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_py = str(uuid.uuid4())
    doc_ml = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_ml,
                "chunk_index": 1,
                "vector": _vec(0.0, 1.0),
                "content": "Overfitting happens when a machine learning model memorizes training noise.",
                "source_metadata": {"type": "pdf", "page_number": 45},
            },
            {
                "document_id": doc_py,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Python variables store values via assignment statements.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
        ],
    )
    llm = _StubLLMProvider("Grounded answer [Source 1].")
    gen = GenerationService(settings=settings, retrieval_service=ret, provider_factory=lambda s, p: llm)
    convo_svc = ConversationService(
        settings=settings,
        conversation_repository=JsonConversationRepository(settings.conversations_dir / "conversations.json"),
        message_repository=JsonMessageRepository(settings.conversations_dir),
        generation_service=gen,
        followup_resolver=FollowupQueryResolver(settings=settings, provider_factory=lambda s, p: llm),
    )
    convo = convo_svc.create_conversation()
    asyncio.run(
        convo_svc.send_message(
            convo.conversation_id,
            ConversationMessageRequest(question="What is overfitting in machine learning?", search_mode="hybrid"),
            owner_id="user-1",
        )
    )
    turn2 = asyncio.run(
        convo_svc.send_message(
            convo.conversation_id,
            ConversationMessageRequest(
                question="Define Python variables",
                search_mode="hybrid",
                filters=RetrievalFilters(document_id=doc_py),
            ),
            owner_id="user-1",
        )
    )
    # Short standalone 3-word question must not trigger rewrite contamination from Turn 1
    assert turn2.query_was_rewritten is False
    assert all(src.document_id == doc_py for src in turn2.assistant_message.sources)


def test_10_broad_retrieval_coverage(tmp_path: Path) -> None:
    settings, client, _, ret = _build_env(tmp_path)
    doc_id = str(uuid.uuid4())
    _seed_points(
        client,
        settings.qdrant_collection_name,
        [
            {
                "document_id": doc_id,
                "chunk_index": 1,
                "vector": _vec(1.0, 0.0),
                "content": "Variables in Python hold references to values.",
                "source_metadata": {"type": "pdf", "page_number": 31},
            },
            {
                "document_id": doc_id,
                "chunk_index": 2,
                "vector": _vec(0.95, 0.0),
                "content": "Functions in Python group reusable statements under def.",
                "source_metadata": {"type": "pdf", "page_number": 42},
            },
            {
                "document_id": doc_id,
                "chunk_index": 3,
                "vector": _vec(0.9, 0.0),
                "content": "Recursion in Python occurs when a function calls itself.",
                "source_metadata": {"type": "pdf", "page_number": 75},
            },
        ],
    )
    resp = ret.search(
        RetrievalSearchRequest(
            query="Explain Python variables, functions, and recursion",
            search_mode="hybrid",
            top_k=5,
            deduplicate=True,
            rerank=True,
        ),
        owner_id="user-1",
    )
    pages = {c.source_metadata.get("page_number") for c in resp.results}
    assert {31, 42, 75}.issubset(pages)
