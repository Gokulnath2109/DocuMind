"""Tests for genuine provider-level LLM streaming and SSE conversation endpoint."""

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator, Iterator, List, Optional

from fastapi import Depends
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.conversations import get_conversation_service
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse, LLMStreamChunk
from app.llm.gemini_provider import GeminiLLMProvider
from app.llm.ollama_provider import OllamaLLMProvider
from app.main import create_app
from app.repositories.conversation_repository import SqlAlchemyConversationRepository
from app.repositories.message_repository import SqlAlchemyMessageRepository
from app.schemas.conversation import ConversationMessageRequest
from app.schemas.retrieval import RetrievalSearchResponse, RetrievedChunk
from app.services.conversation_context_manager import ConversationContextManager
from app.services.conversation_service import ConversationService
from app.services.followup_query_resolver import FollowupQueryResolver
from app.services.generation_service import GenerationService


class _FakeRetrieval:
    def __init__(self, chunks: List[RetrievedChunk]) -> None:
        self._chunks = chunks

    def search(self, request, owner_id: Optional[str] = None) -> RetrievalSearchResponse:
        return RetrievalSearchResponse(
            query=request.query,
            search_mode=request.search_mode or "hybrid",
            top_k=request.top_k or 5,
            min_score=request.min_score,
            filters=request.filters,
            total_results=len(self._chunks),
            results=self._chunks,
            status="completed",
            deduplicated=False,
            reranked=False,
            context_selected=False,
            duplicates_removed=0,
        )


class _StreamingFakeProvider(BaseLLMProvider):
    def __init__(self, deltas: List[str], fail_after: Optional[int] = None) -> None:
        self._deltas = deltas
        self._fail_after = fail_after

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-3.5-flash-lite"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text="".join(self._deltas),
            provider=self.provider_name,
            model=self.model_name,
        )

    async def generate_stream(self, request: LLMGenerationRequest) -> AsyncIterator[LLMStreamChunk]:
        for idx, d in enumerate(self._deltas):
            if self._fail_after is not None and idx >= self._fail_after:
                raise AppError(
                    code="LLM_PROVIDER_ERROR",
                    message="Simulated stream interruption.",
                    status_code=502,
                )
            yield LLMStreamChunk(text=d, done=False)
        yield LLMStreamChunk(
            text="",
            done=True,
            finish_reason="STOP",
            usage={"totalTokenCount": 25},
        )


def test_gemini_and_ollama_provider_streaming_and_errors() -> None:
    async def _run() -> None:
        sse_body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"world!"}]},"finishReason":"STOP"}],'
            '"usageMetadata":{"totalTokenCount":12}}\n\n'
        ).encode("utf-8")
        g_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=sse_body))
        )
        g_prov = GeminiLLMProvider(api_key="test-key", http_client=g_client)
        g_chunks = [
            c
            async for c in g_prov.generate_stream(
                LLMGenerationRequest(system_prompt="sys", user_prompt="hi")
            )
        ]
        assert [c.text for c in g_chunks if c.text] == ["Hello ", "world!"]
        assert g_chunks[-1].done is True
        assert g_chunks[-1].usage == {"totalTokenCount": 12}

        # Gemini 429 rate limit
        g_429 = GeminiLLMProvider(
            api_key="test-key",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(429, json={}))
            ),
        )
        with pytest.raises(AppError) as exc_429:
            async for _ in g_429.generate_stream(
                LLMGenerationRequest(system_prompt="sys", user_prompt="hi")
            ):
                pass
        assert exc_429.value.code == "LLM_RATE_LIMIT"

        # Ollama NDJSON stream
        ndjson_body = (
            b'{"message":{"content":"Part 1 "},"done":false}\n'
            b'{"message":{"content":"Part 2"},"done":true,"eval_count":8}\n'
        )
        o_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=ndjson_body))
        )
        o_prov = OllamaLLMProvider(http_client=o_client)
        o_chunks = [
            c
            async for c in o_prov.generate_stream(
                LLMGenerationRequest(system_prompt="sys", user_prompt="hi")
            )
        ]
        assert [c.text for c in o_chunks if c.text] == ["Part 1 ", "Part 2"]
        assert o_chunks[-1].done is True
        assert o_chunks[-1].usage == {"eval_count": 8}

    asyncio.run(_run())


def _parse_sse_text(raw: str) -> list[tuple[str, dict]]:
    events = []
    for frame in raw.strip().split("\n\n"):
        if not frame.strip():
            continue
        ev = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev, json.loads("\n".join(data_lines))))
    return events


def test_sse_stream_endpoint_persistence_error_and_cancellation(tmp_path: Path) -> None:
    db_file = tmp_path / "stream.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="s" * 64,
        auth_cookie_secure=False,
    )
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-1",
            chunk_index=1,
            content="str() converts an argument to a string.",
            similarity_score=0.85,
            content_type="text",
            source_metadata={"type": "pdf", "page_number": 40},
        )
    ]
    provider_holder = {
        "prov": _StreamingFakeProvider(
            [
                "According to the provided documents, ",
                "str() converts an argument to a string [Source 1].\n\n",
                "However, the documents do not establish usage rankings.",
            ]
        )
    }

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings

    def _override_db():
        sess = factory()
        try:
            yield sess
        finally:
            sess.close()

    def _convo_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
    ) -> ConversationService:
        gen = GenerationService(
            settings=settings,
            retrieval_service=_FakeRetrieval(chunks),  # type: ignore[arg-type]
            provider_factory=lambda s, p: provider_holder["prov"],
        )
        return ConversationService(
            settings=settings,
            conversation_repository=SqlAlchemyConversationRepository(db, owner_id=user.id),
            message_repository=SqlAlchemyMessageRepository(db, owner_id=user.id),
            generation_service=gen,
            followup_resolver=FollowupQueryResolver(
                settings=settings, provider_factory=lambda s, p: provider_holder["prov"]
            ),
            context_manager=ConversationContextManager(),
        )

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_conversation_service] = _convo_svc

    try:
        with TestClient(app) as tc:
            # Register & login User A
            tc.post(
                "/api/auth/register",
                json={"name": "Stream A", "email": "stream_a@example.com", "password": "StrongPassword1"},
            )
            tc.post(
                "/api/auth/login",
                json={"email": "stream_a@example.com", "password": "StrongPassword1"},
            )
            csrf_a = tc.cookies.get(settings.auth_csrf_cookie_name)
            convo = tc.post("/api/conversations", headers={"X-CSRF-Token": csrf_a}, json={"title": "Stream"})
            cid = convo.json()["conversation_id"]

            # 1. Successful SSE stream with partial context + citation + single persistence
            resp = tc.post(
                f"/api/conversations/{cid}/messages/stream",
                headers={"X-CSRF-Token": csrf_a},
                json={"question": "What are the most used built-in functions in Python?"},
            )
            assert resp.status_code == 200
            events = _parse_sse_text(resp.text)
            assert events[0][0] == "status"
            assert events[0][1]["stage"] == "retrieving"
            assert events[1][0] == "start"
            assert events[1][1]["provisional"] is True
            assert events[1][1]["sources"][0]["document_id"] == "doc-1"
            chunk_events = [e for e in events if e[0] == "chunk"]
            assert len(chunk_events) == 3
            assert events[-1][0] == "complete"
            complete_payload = events[-1][1]
            assert complete_payload["assistant_message"]["context_sufficiency"] == "partial"
            assert complete_payload["conversation"]["message_count"] == 2

            # Verify DB persisted exactly 2 messages (no duplicates)
            detail = tc.get(f"/api/conversations/{cid}").json()
            assert len(detail["messages"]) == 2

            # 2. Provider error mid-stream -> emits error event and does NOT persist partial message
            provider_holder["prov"] = _StreamingFakeProvider(["Partial...", "More"], fail_after=1)
            err_resp = tc.post(
                f"/api/conversations/{cid}/messages/stream",
                headers={"X-CSRF-Token": csrf_a},
                json={"question": "Another question?"},
            )
            err_events = _parse_sse_text(err_resp.text)
            assert any(ev == "error" and pl["code"] == "LLM_PROVIDER_ERROR" for ev, pl in err_events)
            assert len(tc.get(f"/api/conversations/{cid}").json()["messages"]) == 2

            # 3. Client disconnect cancellation -> does NOT persist incomplete message
            async def _check_disconnect():
                with factory() as s:
                    svc = ConversationService(
                        settings=settings,
                        conversation_repository=SqlAlchemyConversationRepository(
                            s, owner_id=detail["messages"][0]["conversation_id"]
                        ),
                        message_repository=SqlAlchemyMessageRepository(
                            s, owner_id=detail["messages"][0]["conversation_id"]
                        ),
                        generation_service=GenerationService(
                            settings=settings,
                            retrieval_service=_FakeRetrieval(chunks),  # type: ignore[arg-type]
                            provider_factory=lambda st, p: _StreamingFakeProvider(["A", "B"]),
                        ),
                        followup_resolver=FollowupQueryResolver(
                            settings=settings,
                            provider_factory=lambda st, p: _StreamingFakeProvider(["Cancelled?"]),
                        ),
                        context_manager=ConversationContextManager(),
                    )
                    # Call stream_message with disconnected=True
                    from sqlalchemy import select as sa_select

                    uid = s.execute(sa_select(UserModel)).scalar_one().id
                    svc._conversations = SqlAlchemyConversationRepository(s, owner_id=uid)
                    svc._messages = SqlAlchemyMessageRepository(s, owner_id=uid)
                    async def _disc():
                        return True
                    out = [
                        x
                        async for x in svc.stream_message(
                            cid,
                            ConversationMessageRequest(question="Cancelled?"),
                            owner_id=uid,
                            is_disconnected=_disc,
                        )
                    ]
                    assert out == []

            asyncio.run(_check_disconnect())
            assert len(tc.get(f"/api/conversations/{cid}").json()["messages"]) == 2

            # 4. Cross-user isolation -> User B gets error/404 on User A's conversation stream
            tc.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_a})
            tc.post(
                "/api/auth/register",
                json={"name": "Stream B", "email": "stream_b@example.com", "password": "StrongPassword1"},
            )
            tc.post(
                "/api/auth/login",
                json={"email": "stream_b@example.com", "password": "StrongPassword1"},
            )
            csrf_b = tc.cookies.get(settings.auth_csrf_cookie_name)
            cross = tc.post(
                f"/api/conversations/{cid}/messages/stream",
                headers={"X-CSRF-Token": csrf_b},
                json={"question": "Steal"},
            )
            assert cross.status_code == 404
    finally:
        close_cached_engines()
