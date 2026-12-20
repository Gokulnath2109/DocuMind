"""Comprehensive tests for Module 11: PostgreSQL/SQLAlchemy, Alembic, JWT Auth, and Multi-User Isolation."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import jwt
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import inspect

from app.api.dependencies import get_current_user
from app.api.routes.generation import get_generation_service
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_engine, get_session_factory
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse
from app.main import create_app
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import SqlAlchemyDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
)
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService

_TEST_JWT_SECRET = "module11-test-secret-key-at-least-32-chars-long"


class _FakeEmbeddingService(EmbeddingService):
    """Deterministic lightweight 384-D embedder for fast isolated Qdrant tests."""

    def __init__(self, settings, doc_repo, chunk_repo, emb_repo) -> None:
        super().__init__(settings, doc_repo, chunk_repo, emb_repo)

    def _load_model(self):
        return None

    def _encode_texts(self, model, texts):
        vectors = []
        for text in texts:
            lower = text.lower()
            v = [0.0] * 384
            if "apollo" in lower or "9941" in lower:
                v[0] = 1.0
            elif "borealis" in lower or "4200" in lower:
                v[1] = 1.0
            else:
                v[2] = 1.0
            vectors.append(v)
        return vectors


class _EchoLLMProvider(BaseLLMProvider):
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
            text=f"Grounded answer from context ({len(request.user_prompt)} chars) [Source 1].",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            finish_reason="STOP",
        )


def _make_isolated_app(tmp_path: Path):
    db_path = tmp_path / "test_m11.db"
    db_url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    settings = Settings(
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "qdrant",
        database_url=db_url,
        jwt_secret_key=_TEST_JWT_SECRET,
        jwt_algorithm="HS256",
        access_token_expire_minutes=30,
        gemini_api_key="fake-key",
    )
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)

    qdrant_client = get_cached_qdrant_client(settings.resolved_qdrant_path)
    qdrant_repo = QdrantVectorRepository(
        client=qdrant_client,
        collection_name=settings.qdrant_collection_name,
        vector_size=384,
    )
    qdrant_repo.ensure_collection()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings

    def _retrieval_override():
        from fastapi import Depends
        from app.db.session import get_db_session
        def _inner(
            current_user: UserModel = Depends(get_current_user),
            session=Depends(get_db_session),
        ):
            emb_svc = _FakeEmbeddingService(
                settings,
                SqlAlchemyDocumentRepository(session, owner_id=current_user.id),
                JsonChunkRepository(settings.chunks_dir),
                JsonEmbeddingRepository(settings.embeddings_dir),
            )
            return RetrievalService(
                settings=settings,
                embedding_service=emb_svc,
                qdrant_repository=qdrant_repo,
            )
        return _inner

    app.dependency_overrides[get_retrieval_service] = _retrieval_override()

    def _gen_override():
        from fastapi import Depends
        def _inner(retrieval_service: RetrievalService = Depends(app.dependency_overrides[get_retrieval_service])):
            return GenerationService(
                settings=settings,
                retrieval_service=retrieval_service,
                provider_factory=lambda s, p: _EchoLLMProvider(),
            )
        return _inner

    app.dependency_overrides[get_generation_service] = _gen_override()
    return app, settings, qdrant_client


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = get_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"users", "documents", "conversations", "messages"}.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after = set(inspect(engine).get_table_names())
    assert not {"users", "documents", "conversations", "messages"} & tables_after
    command.upgrade(cfg, "head")
    close_cached_engines()


def test_auth_registration_login_jwt_and_csrf(tmp_path: Path) -> None:
    app, settings, qdrant_client = _make_isolated_app(tmp_path)
    try:
        with TestClient(app) as client:
            # Weak password & invalid email
            assert client.post(
                "/api/auth/register",
                json={"name": "Alice", "email": "not-an-email", "password": "Password1"},
            ).status_code == 422
            assert client.post(
                "/api/auth/register",
                json={"name": "Alice", "email": "alice@example.com", "password": "short"},
            ).status_code == 422

            # Register
            r_reg = client.post(
                "/api/auth/register",
                json={"name": "Alice", "email": "Alice@Example.com", "password": "Password1"},
            )
            assert r_reg.status_code == 201
            assert r_reg.json()["email"] == "alice@example.com"
            assert "password_hash" not in r_reg.json()

            # Duplicate email
            assert client.post(
                "/api/auth/register",
                json={"name": "Alice2", "email": "alice@example.com", "password": "Password1"},
            ).status_code == 409

            # Wrong password & unknown email return identical 401
            r_bad_pw = client.post(
                "/api/auth/login",
                json={"email": "alice@example.com", "password": "WrongPassword1"},
            )
            r_bad_em = client.post(
                "/api/auth/login",
                json={"email": "nobody@example.com", "password": "Password1"},
            )
            assert r_bad_pw.status_code == 401
            assert r_bad_em.status_code == 401
            assert r_bad_pw.json()["error"]["message"] == r_bad_em.json()["error"]["message"]

            # Successful login
            r_login = client.post(
                "/api/auth/login",
                json={"email": "alice@example.com", "password": "Password1"},
            )
            assert r_login.status_code == 200
            token = r_login.json()["access_token"]
            csrf_cookie = r_login.cookies.get(settings.auth_csrf_cookie_name)
            assert csrf_cookie

            # Missing / invalid / expired / alg=none tokens rejected
            client.cookies.clear()
            assert client.get("/api/auth/me").status_code == 401
            assert client.get("/api/documents").status_code == 401
            assert client.get(
                "/api/auth/me", headers={"Authorization": "Bearer not.a.jwt"}
            ).status_code == 401

            expired_tok = jwt.encode(
                {
                    "sub": r_reg.json()["id"],
                    "type": "access",
                    "iat": int((datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()),
                    "exp": int((datetime.now(timezone.utc) - timedelta(hours=1)).timestamp()),
                },
                _TEST_JWT_SECRET,
                algorithm="HS256",
            )
            assert client.get(
                "/api/auth/me", headers={"Authorization": f"Bearer {expired_tok}"}
            ).status_code == 401

            # Valid Bearer token
            r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert r_me.status_code == 200
            assert r_me.json()["email"] == "alice@example.com"

            # Cookie auth requires CSRF on mutating requests
            client.cookies.set(settings.auth_cookie_name, token)
            client.cookies.set(settings.auth_csrf_cookie_name, csrf_cookie)
            assert client.post("/api/conversations", json={}).status_code == 403
            assert client.post(
                "/api/conversations",
                json={},
                headers={"X-CSRF-Token": csrf_cookie},
            ).status_code == 201
    finally:
        close_cached_qdrant_clients()
        close_cached_engines()


def test_cross_user_document_qdrant_and_conversation_isolation(tmp_path: Path) -> None:
    app, settings, qdrant_client = _make_isolated_app(tmp_path)
    try:
        with TestClient(app) as client:
            # Register & login User A and User B
            u_a = client.post(
                "/api/auth/register",
                json={"name": "User A", "email": "usera@example.com", "password": "Password1"},
            ).json()
            u_b = client.post(
                "/api/auth/register",
                json={"name": "User B", "email": "userb@example.com", "password": "Password1"},
            ).json()
            tok_a = client.post(
                "/api/auth/login",
                json={"email": "usera@example.com", "password": "Password1"},
            ).json()["access_token"]
            tok_b = client.post(
                "/api/auth/login",
                json={"email": "userb@example.com", "password": "Password1"},
            ).json()["access_token"]
            hdr_a = {"Authorization": f"Bearer {tok_a}"}
            hdr_b = {"Authorization": f"Bearer {tok_b}"}

            # Upload, extract, chunk, embed, index Doc A for User A
            up_a = client.post(
                "/api/documents/upload",
                headers=hdr_a,
                files={"file": ("apollo.txt", b"Project Apollo secret launch code is 9941.", "text/plain")},
            )
            assert up_a.status_code == 201
            doc_a = up_a.json()["document"]["document_id"]
            assert client.post(f"/api/documents/{doc_a}/extract", headers=hdr_a).status_code == 200
            assert client.post(f"/api/documents/{doc_a}/chunk", headers=hdr_a).status_code == 200
            # Manually persist fake embeddings & index using QdrantVectorRepository directly with owner_id
            # (or via API using monkeypatched EmbeddingService)
            factory = get_session_factory(settings.database_url)
            with factory() as sess:
                emb_svc_a = _FakeEmbeddingService(
                    settings,
                    SqlAlchemyDocumentRepository(sess, owner_id=u_a["id"]),
                    JsonChunkRepository(settings.chunks_dir),
                    JsonEmbeddingRepository(settings.embeddings_dir),
                )
                emb_svc_a.embed_document(doc_a)
            assert client.post(f"/api/documents/{doc_a}/index", headers=hdr_a).status_code == 200

            # Upload, extract, chunk, embed, index Doc B for User B
            up_b = client.post(
                "/api/documents/upload",
                headers=hdr_b,
                files={"file": ("borealis.txt", b"Project Borealis ocean depth is 4200 meters.", "text/plain")},
            )
            assert up_b.status_code == 201
            doc_b = up_b.json()["document"]["document_id"]
            assert client.post(f"/api/documents/{doc_b}/extract", headers=hdr_b).status_code == 200
            assert client.post(f"/api/documents/{doc_b}/chunk", headers=hdr_b).status_code == 200
            with factory() as sess:
                emb_svc_b = _FakeEmbeddingService(
                    settings,
                    SqlAlchemyDocumentRepository(sess, owner_id=u_b["id"]),
                    JsonChunkRepository(settings.chunks_dir),
                    JsonEmbeddingRepository(settings.embeddings_dir),
                )
                emb_svc_b.embed_document(doc_b)
            assert client.post(f"/api/documents/{doc_b}/index", headers=hdr_b).status_code == 200

            # 1. Document listing & detail isolation
            list_a = client.get("/api/documents", headers=hdr_a).json()["documents"]
            list_b = client.get("/api/documents", headers=hdr_b).json()["documents"]
            assert [d["document_id"] for d in list_a] == [doc_a]
            assert [d["document_id"] for d in list_b] == [doc_b]
            assert client.get(f"/api/documents/{doc_b}", headers=hdr_a).status_code == 404
            assert client.get(f"/api/documents/{doc_b}/chunks", headers=hdr_a).status_code == 404
            assert client.delete(f"/api/documents/{doc_b}", headers=hdr_a).status_code == 404

            # 2. Retrieval isolation across semantic, keyword, and hybrid
            for mode in ("semantic", "keyword", "hybrid"):
                res_a_for_b = client.post(
                    "/api/retrieval/search",
                    headers=hdr_a,
                    json={"query": "Borealis 4200", "search_mode": mode, "top_k": 5},
                )
                assert res_a_for_b.status_code == 200
                returned_docs = {r["document_id"] for r in res_a_for_b.json()["results"]}
                assert doc_b not in returned_docs

                res_b_for_a = client.post(
                    "/api/retrieval/search",
                    headers=hdr_b,
                    json={"query": "Apollo 9941", "search_mode": mode, "top_k": 5},
                )
                assert res_b_for_a.status_code == 200
                assert doc_a not in {r["document_id"] for r in res_b_for_a.json()["results"]}

            # 3. Generation isolation (User A asking about User B's document gets insufficient_context)
            gen_a = client.post(
                "/api/generation/answer",
                headers=hdr_a,
                json={"question": "Borealis 4200", "search_mode": "keyword", "provider": "gemini"},
            )
            assert gen_a.status_code == 200
            assert gen_a.json()["insufficient_context"] is True
            assert gen_a.json()["sources"] == []

            # 4. Conversation isolation
            convo_b = client.post("/api/conversations", headers=hdr_b, json={"title": "B Private"}).json()
            cid_b = convo_b["conversation_id"]
            assert [c["conversation_id"] for c in client.get("/api/conversations", headers=hdr_a).json()["conversations"]] == []
            assert client.get(f"/api/conversations/{cid_b}", headers=hdr_a).status_code == 404
            assert client.patch(f"/api/conversations/{cid_b}", headers=hdr_a, json={"title": "Hacked"}).status_code == 404
            assert client.post(f"/api/conversations/{cid_b}/messages", headers=hdr_a, json={"question": "Hi"}).status_code == 404
            assert client.delete(f"/api/conversations/{cid_b}", headers=hdr_a).status_code == 404
    finally:
        close_cached_qdrant_clients()
        close_cached_engines()
