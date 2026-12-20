"""Provider-independent LLM interface and standardized request/response models."""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, Optional

from pydantic import BaseModel, Field


class LLMGenerationRequest(BaseModel):
    """Standardized input passed to any LLM provider implementation."""

    system_prompt: str = Field(..., min_length=1)
    user_prompt: str = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=1, le=8192)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)


class LLMGenerationResponse(BaseModel):
    """Standardized output returned by any LLM provider implementation."""

    text: str
    provider: str
    model: str
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None


class LLMStreamChunk(BaseModel):
    """Incremental chunk yielded during provider-level LLM streaming."""

    text: str = ""
    done: bool = False
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None


class BaseLLMProvider(ABC):
    """Abstract base class isolating provider-specific LLM integrations."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g., 'gemini', 'ollama')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier for this provider."""

    @abstractmethod
    def validate_config(self) -> None:
        """Validate provider configuration before sending requests."""

    @abstractmethod
    async def generate(
        self, request: LLMGenerationRequest
    ) -> LLMGenerationResponse:
        """Generate a completion for the given standardized request."""

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream incremental chunks; subclasses should override with native streaming."""
        resp = await self.generate(request)
        yield LLMStreamChunk(
            text=resp.text,
            done=True,
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )
