"""Google Gemini Flash API provider implementation using async HTTP."""

import asyncio
import json
from typing import Any, AsyncIterator, Dict, Optional

import httpx
from fastapi import status

from app.core.exceptions import AppError
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)


class GeminiLLMProvider(BaseLLMProvider):
    """Async provider for Google Gemini Flash via the Generative Language API."""

    def __init__(
        self,
        api_key: Optional[str],
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def validate_config(self) -> None:
        """Ensure Gemini API key and model name are configured."""
        if not self._api_key:
            raise AppError(
                code="LLM_CONFIG_ERROR",
                message="Gemini API key is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        if not self._model:
            raise AppError(
                code="LLM_CONFIG_ERROR",
                message="Gemini model name is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

    async def generate(
        self, request: LLMGenerationRequest
    ) -> LLMGenerationResponse:
        """Call Gemini generateContent endpoint asynchronously."""
        self.validate_config()
        url = f"{self._base_url}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: Dict[str, Any] = {
            "system_instruction": {
                "parts": [{"text": request.system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": request.user_prompt}],
                }
            ],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            },
        }

        response = await self._send_request(
            url=url,
            headers=headers,
            payload=payload,
            timeout_seconds=request.timeout_seconds,
        )
        return self._parse_response(response)

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream incremental text chunks from Gemini streamGenerateContent?alt=sse."""
        self.validate_config()
        url = f"{self._base_url}/models/{self._model}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: Dict[str, Any] = {
            "system_instruction": {
                "parts": [{"text": request.system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": request.user_prompt}],
                }
            ],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            },
        }

        async def _iter_response(response: httpx.Response) -> AsyncIterator[LLMStreamChunk]:
            if response.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
                raise AppError(
                    code="LLM_RATE_LIMIT",
                    message="Gemini API rate limit exceeded. Please retry later.",
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                )
            if response.status_code in {
                status.HTTP_401_UNAUTHORIZED,
                status.HTTP_403_FORBIDDEN,
            }:
                raise AppError(
                    code="LLM_AUTH_ERROR",
                    message="Gemini API authentication or permission failed.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )
            if response.status_code >= 400:
                raise AppError(
                    code="LLM_PROVIDER_ERROR",
                    message=f"Gemini API returned error status {response.status_code}.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )

            emitted_any = False
            last_finish_reason: Optional[str] = None
            last_usage: Optional[Dict[str, Any]] = None

            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped or not stripped.startswith("data:"):
                    continue
                raw_json = stripped[5:].strip()
                if not raw_json or raw_json == "[DONE]":
                    continue
                try:
                    data = json.loads(raw_json)
                except ValueError as exc:
                    raise AppError(
                        code="LLM_RESPONSE_ERROR",
                        message="Gemini stream returned invalid JSON.",
                        status_code=status.HTTP_502_BAD_GATEWAY,
                    ) from exc

                if isinstance(data.get("usageMetadata"), dict):
                    last_usage = data["usageMetadata"]

                candidates = data.get("candidates")
                if not isinstance(candidates, list) or not candidates:
                    continue
                first = candidates[0] if isinstance(candidates[0], dict) else {}
                if first.get("finishReason"):
                    last_finish_reason = str(first["finishReason"])
                content = first.get("content")
                parts = content.get("parts", []) if isinstance(content, dict) else []
                chunk_text = "".join(
                    p.get("text", "")
                    for p in parts
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                )
                if chunk_text:
                    emitted_any = True
                    yield LLMStreamChunk(
                        text=chunk_text,
                        done=False,
                        finish_reason=last_finish_reason,
                        usage=last_usage,
                    )

            if not emitted_any:
                raise AppError(
                    code="LLM_RESPONSE_ERROR",
                    message="Gemini stream returned an empty text response.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )
            yield LLMStreamChunk(
                text="",
                done=True,
                finish_reason=last_finish_reason,
                usage=last_usage,
            )

        try:
            if self._http_client is not None:
                async with self._http_client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                    timeout=request.timeout_seconds,
                ) as response:
                    async for item in _iter_response(response):
                        yield item
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    async with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        json=payload,
                    ) as response:
                        async for item in _iter_response(response):
                            yield item
        except AppError:
            raise
        except httpx.TimeoutException as exc:
            raise AppError(
                code="LLM_TIMEOUT",
                message="Gemini API stream timed out.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ) from exc
        except httpx.HTTPError as exc:
            raise AppError(
                code="LLM_CONNECTION_ERROR",
                message="Failed to connect to the Gemini API stream.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

    async def _send_request(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout_seconds: float,
    ) -> httpx.Response:
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                if self._http_client is not None:
                    response = await self._http_client.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                        response = await client.post(url, headers=headers, json=payload)
                if response.status_code in {429, 503} and attempt < max_attempts - 1:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                return response
            except httpx.TimeoutException as exc:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise AppError(
                    code="LLM_TIMEOUT",
                    message="Gemini API request timed out.",
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                ) from exc
            except httpx.HTTPError as exc:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise AppError(
                    code="LLM_CONNECTION_ERROR",
                    message="Failed to connect to the Gemini API.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

    def _parse_response(self, response: httpx.Response) -> LLMGenerationResponse:
        if response.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
            raise AppError(
                code="LLM_RATE_LIMIT",
                message="Gemini API rate limit exceeded. Please retry later.",
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            )
        if response.status_code in {
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_403_FORBIDDEN,
        }:
            raise AppError(
                code="LLM_AUTH_ERROR",
                message="Gemini API authentication or permission failed.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )
        if response.status_code >= 400:
            raise AppError(
                code="LLM_PROVIDER_ERROR",
                message=f"Gemini API returned error status {response.status_code}.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise AppError(
                code="LLM_RESPONSE_ERROR",
                message="Gemini API returned invalid JSON.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise AppError(
                code="LLM_RESPONSE_ERROR",
                message="Gemini API returned no generation candidates.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        first = candidates[0] if isinstance(candidates[0], dict) else {}
        content = first.get("content")
        parts = content.get("parts", []) if isinstance(content, dict) else []
        text_fragments = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        ]
        text = "".join(text_fragments).strip()
        if not text:
            raise AppError(
                code="LLM_RESPONSE_ERROR",
                message="Gemini API returned an empty text response.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        usage_raw = data.get("usageMetadata")
        usage = usage_raw if isinstance(usage_raw, dict) else None
        finish_reason = first.get("finishReason")
        return LLMGenerationResponse(
            text=text,
            provider=self.provider_name,
            model=self._model,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            usage=usage,
        )
