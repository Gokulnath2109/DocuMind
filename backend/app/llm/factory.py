"""Centralized LLM provider factory with strict validation and no silent fallback."""

from typing import Optional

import httpx
from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.llm.base import BaseLLMProvider
from app.llm.gemini_provider import GeminiLLMProvider
from app.llm.ollama_provider import OllamaLLMProvider

SUPPORTED_LLM_PROVIDERS = ("gemini", "ollama")


def create_llm_provider(
    settings: Settings,
    provider_name: Optional[str] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> BaseLLMProvider:
    """Instantiate and validate the requested (or default) LLM provider."""
    selected = (provider_name or settings.default_llm_provider).strip().lower()
    if selected not in SUPPORTED_LLM_PROVIDERS:
        raise AppError(
            code="UNSUPPORTED_LLM_PROVIDER",
            message=(
                f"Unsupported LLM provider '{selected}'. "
                f"Supported providers: {', '.join(SUPPORTED_LLM_PROVIDERS)}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if selected == "gemini":
        provider: BaseLLMProvider = GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            base_url=settings.gemini_api_base_url,
            http_client=http_client,
        )
    else:
        provider = OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            http_client=http_client,
        )

    provider.validate_config()
    return provider
