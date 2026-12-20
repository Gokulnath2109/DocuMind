"""Automated unit and integration tests for Module 10: Conversational RAG."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi.testclient import TestClient

from app.api.routes.conversations import get_conversation_service
from app.core.config import Settings
from app.core.exceptions import AppError
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db
from app.prompts.rag_prompts import INSUFFICIENT_CONTEXT_ANSWER
from app.repositories.conversation_repository import JsonConversationRepository
from app.repositories.message_repository import JsonMessageRepository
from app.schemas.conversation import (
    ChatMessage,
    ConversationCreateRequest,
    ConversationMessageRequest,
    ConversationRenameRequest,
)
from app.schemas.retrieval import RetrievalSearchResponse, RetrievedChunk
from app.services.conversation_context_manager import ConversationContextManager
from app.services.conversation_service import ConversationService
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.generation_service import GenerationService


class _RecordingRetrievalService:
    def __init__(self, chunks_by_query=None) -> None:
        self.queries: List[str] = []
        self._chunks_by_query = chunks_by_query or {}

    def search(self, request, owner_id: Optional[str] = None) -> RetrievalSearchResponse:
        self.queries.append(request.query)
        chunks = self._chunks_by_query.get(
            request.query,
            [
                RetrievedChunk(
                    chunk_id="11111111-1111-4111-8111-111111111101",
                    document_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                    chunk_index=1,
                    content=f"Document evidence for: {request.query}",
                    similarity_score=0.88,
                    content_type="text",
                    source_metadata={"type": "docx", "paragraph_indices": [1]},
                )
            ],
        )
        if request.min_score is not None and request.min_score > 0.95:
            chunks = []
        return RetrievalSearchResponse(
            query=request.query,
            search_mode=request.search_mode or "hybrid",
            top_k=request.top_k or 5,
            min_score=request.min_score,
            filters=request.filters,
            total_results=len(chunks),
            results=chunks,
            status="completed",
            deduplicated=bool(request.deduplicate),
            reranked=bool(request.rerank),
            context_selected=bool(request.select_context),
            duplicates_removed=0,
            total_tokens=20 if request.select_context else None,
        )


class _FakeLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-3.5-flash-lite",
        rewrite_text: str = "food delivery system database architecture",
        answer_text: str = "Grounded answer [Source 1].",
        fail: bool = False,
    ) -> None:
        self._provider = provider
        self._model = model
        self._rewrite_text = rewrite_text
        self._answer_text = answer_text
        self._fail = fail
        self.requests: List[LLMGenerationRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        self.requests.append(request)
        if self._fail:
            raise AppError(
                code="LLM_PROVIDER_ERROR",
                message="Simulated provider failure.",
                status_code=502,
            )
        is_rewrite = "search-query rewriter" in request.system_prompt
        return LLMGenerationResponse(
            text=self._rewrite_text if is_rewrite else self._answer_text,
            provider=self._provider,
            model=self._model,
            finish_reason="STOP",
        )


def _build_service(
    tmp_path: Path,
    retrieval_svc=None,
    provider_factory=None,
) -> ConversationService:
    settings = Settings(gemini_api_key="test-key")
    conv_dir = tmp_path / "conversations"
    conv_repo = JsonConversationRepository(conv_dir / "conversations_metadata.json")
    msg_repo = JsonMessageRepository(conv_dir)
    retrieval = retrieval_svc or _RecordingRetrievalService()
    factory = provider_factory or (lambda s, p: _FakeLLMProvider(provider=p or "gemini"))
    gen_svc = GenerationService(
        settings=settings,
        retrieval_service=retrieval,  # type: ignore[arg-type]
        provider_factory=factory,
    )
    resolver = FollowupQueryResolver(settings=settings, provider_factory=factory)
    return ConversationService(
        settings=settings,
        conversation_repository=conv_repo,
        message_repository=msg_repo,
        generation_service=gen_svc,
        followup_resolver=resolver,
        context_manager=ConversationContextManager(),
    )


def test_chat_history_persistence_across_restart(tmp_path: Path) -> None:
    async def _run() -> None:
        svc1 = _build_service(tmp_path)
        convo = svc1.create_conversation(ConversationCreateRequest(title="Architecture Chat"))
        turn = await svc1.send_message(
            convo.conversation_id,
            ConversationMessageRequest(question="What is the architecture?"),
        )
        assert turn.conversation.message_count == 2

        # Simulate restart with fresh repository/service instances on same tmp_path
        svc2 = _build_service(tmp_path)
        detail = svc2.get_conversation_detail(convo.conversation_id)
        assert detail.conversation.title == "Architecture Chat"
        assert len(detail.messages) == 2
        assert detail.messages[0].role == "user"
        assert detail.messages[1].role == "assistant"
        assert detail.messages[1].created_at > detail.messages[0].created_at
        assert len(detail.messages[1].sources) == 1

    asyncio.run(_run())


def test_conversation_context_window_and_budget_separation() -> None:
    mgr = ConversationContextManager()
    now = datetime.now(timezone.utc)
    msgs = [
        ChatMessage(
            message_id=f"m{i}",
            conversation_id="c1",
            role="user" if i % 2 == 0 else "assistant",
            content=f"Turn {i} message content about architecture and database.",
            created_at=now,
        )
        for i in range(10)
    ]
    selected = mgr.select_history(msgs, max_messages=4, max_tokens=500, max_chars=2000)
    assert [m.message_id for m in selected] == ["m6", "m7", "m8", "m9"]

    tight = mgr.select_history(msgs, max_messages=10, max_tokens=20, max_chars=120)
    assert len(tight) < 4
    formatted = mgr.format_history_for_prompt(selected)
    assert "User: Turn 6" in formatted
    assert "Assistant: Turn 7" in formatted


def test_followup_question_rewriting_and_standalone_preservation() -> None:
    async def _run() -> None:
        fake_provider = _FakeLLMProvider(rewrite_text="food delivery dataset limitations")
        resolver = FollowupQueryResolver(
            settings=Settings(gemini_api_key="k"),
            provider_factory=lambda s, p: fake_provider,
        )
        now = datetime.now(timezone.utc)
        history = [
            ChatMessage(
                message_id="m1",
                conversation_id="c1",
                role="user",
                content="Explain the food delivery dataset.",
                created_at=now,
            ),
            ChatMessage(
                message_id="m2",
                conversation_id="c1",
                role="assistant",
                content="It is stored as a CSV file.",
                created_at=now,
            ),
        ]

        # Context-dependent follow-up -> rewritten
        res_followup = await resolver.resolve("What about its limitations?", history)
        assert res_followup.was_rewritten is True
        assert res_followup.resolved_query == "food delivery dataset limitations"

        # Self-contained question -> NOT rewritten unnecessarily
        calls_before = len(fake_provider.requests)
        res_standalone = await resolver.resolve(
            "What accuracy did the voter authentication system achieve in experiments?",
            history,
        )
        assert res_standalone.was_rewritten is False
        assert len(fake_provider.requests) == calls_before

    asyncio.run(_run())


def test_five_turn_conversation_provider_switching_and_failure_safety(tmp_path: Path) -> None:
    async def _run() -> None:
        retrieval = _RecordingRetrievalService()
        providers_used: List[str] = []

        def factory(settings: Settings, name: Optional[str]) -> BaseLLMProvider:
            chosen = name or settings.default_llm_provider
            providers_used.append(chosen)
            return _FakeLLMProvider(
                provider=chosen,
                model="qwen2.5:3b" if chosen == "ollama" else "gemini-3.5-flash-lite",
                rewrite_text="food delivery database design",
            )

        svc = _build_service(tmp_path, retrieval_svc=retrieval, provider_factory=factory)
        convo = svc.create_conversation()

        questions = [
            ("What is the architecture of the food delivery system?", "gemini"),
            ("What database does it use?", "ollama"),
            ("Why was that database chosen?", "gemini"),
            ("What are its limitations?", "ollama"),
            ("Summarize everything we discussed.", "gemini"),
        ]
        for idx, (q, prov) in enumerate(questions, start=1):
            turn = await svc.send_message(
                convo.conversation_id,
                ConversationMessageRequest(question=q, provider=prov),
            )
            assert turn.assistant_message.provider == prov
            assert len(turn.assistant_message.sources) == 1
            assert turn.conversation.message_count == idx * 2

        assert len(retrieval.queries) == 5
        assert retrieval.queries[1] == "food delivery database design"

        # Insufficient context turn
        insuff = await svc.send_message(
            convo.conversation_id,
            ConversationMessageRequest(question="Unrelated question?", min_score=0.99),
        )
        assert insuff.assistant_message.insufficient_context is True
        assert insuff.assistant_message.content == INSUFFICIENT_CONTEXT_ANSWER

        # Failure during generation must NOT corrupt existing 12 messages
        failing_svc = _build_service(
            tmp_path,
            retrieval_svc=retrieval,
            provider_factory=lambda s, p: _FakeLLMProvider(fail=True),
        )
        try:
            await failing_svc.send_message(
                convo.conversation_id,
                ConversationMessageRequest(question="Will this fail safely?"),
            )
            assert False, "Expected AppError"
        except AppError as exc:
            assert exc.code == "LLM_PROVIDER_ERROR"

        detail = svc.get_conversation_detail(convo.conversation_id)
        assert len(detail.messages) == 12

    asyncio.run(_run())


def test_conversation_management_api_endpoints(tmp_path: Path) -> None:
    app = create_app()
    apply_legacy_auth_and_db(app, tmp_path)
    svc = _build_service(tmp_path)
    app.dependency_overrides[get_conversation_service] = lambda: svc

    with TestClient(app) as client:
        # Create
        r_create = client.post("/api/conversations", json={"title": "Initial Title"})
        assert r_create.status_code == 201
        cid = r_create.json()["conversation_id"]

        # List
        r_list = client.get("/api/conversations")
        assert r_list.status_code == 200
        assert r_list.json()["total"] == 1

        # Send message
        r_msg = client.post(
            f"/api/conversations/{cid}/messages",
            json={"question": "How is the dataset stored?"},
        )
        assert r_msg.status_code == 200
        assert r_msg.json()["assistant_message"]["role"] == "assistant"

        # Rename
        r_ren = client.patch(
            f"/api/conversations/{cid}",
            json={"title": "Renamed Conversation"},
        )
        assert r_ren.status_code == 200
        assert r_ren.json()["title"] == "Renamed Conversation"

        # Get detail
        r_det = client.get(f"/api/conversations/{cid}")
        assert r_det.status_code == 200
        assert len(r_det.json()["messages"]) == 2

        # Clear messages
        r_clr = client.delete(f"/api/conversations/{cid}/messages")
        assert r_clr.status_code == 200
        assert r_clr.json()["message_count"] == 0

        # Delete conversation
        r_del = client.delete(f"/api/conversations/{cid}")
        assert r_del.status_code == 204
        assert client.get(f"/api/conversations/{cid}").status_code == 404

        # Invalid UUID
        assert client.get("/api/conversations/not-a-uuid").status_code == 400
