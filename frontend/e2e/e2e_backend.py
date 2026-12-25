"""Isolated FastAPI backend launcher for Playwright browser E2E tests.

Uses a fresh temporary directory for SQLite, file storage, and Qdrant,
and deterministic local embeddings/reranking/LLM responses so no real
PostgreSQL, Qdrant production storage, or Gemini API calls are touched.
"""

import asyncio
import atexit
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional, Sequence, Tuple

TMP_ROOT = Path(tempfile.mkdtemp(prefix="documind_e2e_"))
atexit.register(lambda: shutil.rmtree(TMP_ROOT, ignore_errors=True))

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

os.environ["ENVIRONMENT"] = "test"
os.environ["DEBUG"] = "true"
os.environ["HOST"] = "127.0.0.1"
os.environ["PORT"] = "8001"
os.environ["DATABASE_URL"] = f"sqlite:///{(TMP_ROOT / 'e2e.db').as_posix()}"
os.environ["STORAGE_DIR"] = str(TMP_ROOT / "storage")
os.environ["QDRANT_PATH"] = str(TMP_ROOT / "qdrant")
os.environ["QDRANT_COLLECTION_NAME"] = "documind_e2e_chunks"
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_API_KEY"] = ""
os.environ["JWT_SECRET_KEY"] = "e2e-isolated-jwt-secret-key-at-least-32-chars"
os.environ["AUTH_COOKIE_SECURE"] = "false"
os.environ["CORS_ORIGINS"] = '["http://127.0.0.1:5174","http://localhost:5174"]'
os.environ["DEFAULT_LLM_PROVIDER"] = "gemini"
os.environ["GEMINI_API_KEY"] = "e2e-deterministic-fake-key"
os.environ["PYTEST_CURRENT_TEST"] = "1"  # Skip background HuggingFace model download

import uvicorn
from app.core.config import Settings, get_settings
from app.db.models import Base
from app.db.session import get_engine
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)
import app.llm.factory as llm_factory
import app.services.embedding_service as embedding_svc
import app.services.reranker_service as reranker_svc
import app.services.generation_service as generation_svc
import app.services.followup_query_resolver as followup_svc
from app.main import create_app


class _DeterministicEmbedder:
    def encode(
        self,
        texts: Sequence[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        out: List[List[float]] = []
        for text in items:
            vec = [0.0] * 384
            for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % 384
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class _DeterministicReranker:
    def predict(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        scores: List[float] = []
        for q, doc in pairs:
            q_toks = set(re.findall(r"[a-z0-9]+", (q or "").lower()))
            d_toks = set(re.findall(r"[a-z0-9]+", (doc or "").lower()))
            overlap = len(q_toks & d_toks)
            scores.append(1.0 + overlap * 0.5 if overlap else -1.0)
        return scores


class _DeterministicE2ELLMProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-e2e-stub"

    def validate_config(self) -> None:
        return None

    def _pick_response(self, request: LLMGenerationRequest) -> tuple[str, str]:
        m = re.search(r"<user_question>\s*(.*?)\s*</user_question>", request.user_prompt, re.DOTALL)
        q = (m.group(1) if m else request.user_prompt).lower()

        if "mars" in q or "world cup" in q or "out-of-scope" in q:
            return (
                "The provided documents do not contain sufficient information to answer this question.",
                "STOP",
            )
        if "truncate" in q:
            return (
                "In Python, a variable is a name that refers to a value [Source 1]",
                "MAX_TOKENS",
            )
        if "partial" in q or "benchmark" in q:
            return (
                "According to the provided documents, a variable binds a name to a value [Source 1]. "
                "However, the documents do not establish runtime benchmarks.",
                "STOP",
            )
        return (
            "In Python, a variable is a name that refers to a value [Source 1].",
            "STOP",
        )

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        text, reason = self._pick_response(request)
        return LLMGenerationResponse(
            text=text,
            provider=self.provider_name,
            model=self.model_name,
            finish_reason=reason,
        )

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        text, reason = self._pick_response(request)
        words = text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            is_last = idx == len(words) - 1
            await asyncio.sleep(0.01)
            yield LLMStreamChunk(
                text=f"{word}{suffix}",
                done=is_last,
                finish_reason=reason if is_last else None,
            )


def _fake_provider_factory(
    settings: Settings, provider_name: Optional[str] = None
) -> BaseLLMProvider:
    return _DeterministicE2ELLMProvider()


embedding_svc.get_cached_embedding_model = lambda *a, **kw: _DeterministicEmbedder()
reranker_svc.get_cached_reranker_model = lambda *a, **kw: _DeterministicReranker()
llm_factory.create_llm_provider = _fake_provider_factory
generation_svc.create_llm_provider = _fake_provider_factory
followup_svc.create_llm_provider = _fake_provider_factory

settings = get_settings()
Base.metadata.create_all(bind=get_engine(settings.database_url))
app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")
