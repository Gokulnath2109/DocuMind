"""Ollama + Qwen local LLM provider implementation using async HTTP."""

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


class OllamaLLMProvider(BaseLLMProvider):
    """Async provider for local Ollama chat completions (e.g. Qwen 2.5)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._model = model.strip()
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def validate_config(self) -> None:
        """Ensure Ollama base URL and model name are configured."""
        if not self._base_url:
            raise AppError(
                code="LLM_CONFIG_ERROR",
                message="Ollama base URL is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        if not self._model:
            raise AppError(
                code="LLM_CONFIG_ERROR",
                message="Ollama model name is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

    async def generate(
        self, request: LLMGenerationRequest
    ) -> LLMGenerationResponse:
        """Call Ollama /api/chat endpoint asynchronously."""
        self.validate_config()
        url = f"{self._base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "keep_alive": "10m",
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
            },
        }

        response = await self._send_request(
            url=url,
            payload=payload,
            timeout_seconds=request.timeout_seconds,
        )
        return self._parse_response(response)

    async def generate_stream(
        self, request: LLMGenerationRequest
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream incremental chat chunks from Ollama /api/chat (stream=True)."""
        self.validate_config()
        url = f"{self._base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "keep_alive": "10m",
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
            },
        }

        async def _iter_response(response: httpx.Response) -> AsyncIterator[LLMStreamChunk]:
            if response.status_code == status.HTTP_404_NOT_FOUND:
                raise AppError(
                    code="OLLAMA_MODEL_UNAVAILABLE",
                    message=f"Ollama model '{self._model}' is not available.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                )
            if response.status_code >= 400:
                raise AppError(
                    code="LLM_PROVIDER_ERROR",
                    message=f"Ollama returned error status {response.status_code}.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )

            emitted_any = False
            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    data = json.loads(stripped)
                except ValueError as exc:
                    raise AppError(
                        code="LLM_RESPONSE_ERROR",
                        message="Ollama stream returned invalid JSON.",
                        status_code=status.HTTP_502_BAD_GATEWAY,
                    ) from exc

                if isinstance(data, dict) and data.get("error"):
                    err_msg = str(data["error"])
                    if "not found" in err_msg.lower():
                        raise AppError(
                            code="OLLAMA_MODEL_UNAVAILABLE",
                            message=f"Ollama model '{self._model}' is not available.",
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        )
                    raise AppError(
                        code="LLM_PROVIDER_ERROR",
                        message="Ollama stream returned an error response.",
                        status_code=status.HTTP_502_BAD_GATEWAY,
                    )

                msg = data.get("message") if isinstance(data, dict) else None
                delta = (
                    msg.get("content", "")
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str)
                    else ""
                )
                is_done = bool(data.get("done")) if isinstance(data, dict) else False
                if delta:
                    emitted_any = True
                usage: Dict[str, Any] = {}
                if is_done and isinstance(data, dict):
                    for key in ("prompt_eval_count", "eval_count", "total_duration"):
                        if key in data:
                            usage[key] = data[key]
                if delta or is_done:
                    yield LLMStreamChunk(
                        text=delta,
                        done=is_done,
                        finish_reason="stop" if is_done else None,
                        usage=usage or None,
                    )

            if not emitted_any:
                raise AppError(
                    code="LLM_RESPONSE_ERROR",
                    message="Ollama stream returned an empty text response.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )

        try:
            if self._http_client is not None:
                async with self._http_client.stream(
                    "POST",
                    url,
                    json=payload,
                    timeout=request.timeout_seconds,
                ) as response:
                    async for item in _iter_response(response):
                        yield item
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    async with client.stream("POST", url, json=payload) as response:
                        async for item in _iter_response(response):
                            yield item
        except AppError:
            raise
        except httpx.TimeoutException as exc:
            raise AppError(
                code="LLM_TIMEOUT",
                message="Ollama stream timed out.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ) from exc
        except httpx.HTTPError as exc:
            raise AppError(
                code="OLLAMA_CONNECTION_ERROR",
                message="Failed to connect to Ollama service. Ensure Ollama is running.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

    async def _send_request(
        self,
        url: str,
        payload: Dict[str, Any],
        timeout_seconds: float,
    ) -> httpx.Response:
        try:
            if self._http_client is not None:
                return await self._http_client.post(
                    url,
                    json=payload,
                    timeout=timeout_seconds,
                )
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                return await client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise AppError(
                code="LLM_TIMEOUT",
                message="Ollama request timed out.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ) from exc
        except httpx.HTTPError as exc:
            raise AppError(
                code="OLLAMA_CONNECTION_ERROR",
                message="Failed to connect to Ollama service. Ensure Ollama is running.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

    def _parse_response(self, response: httpx.Response) -> LLMGenerationResponse:
        if response.status_code == status.HTTP_404_NOT_FOUND:
            raise AppError(
                code="OLLAMA_MODEL_UNAVAILABLE",
                message=f"Ollama model '{self._model}' is not available.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        if response.status_code >= 400:
            raise AppError(
                code="LLM_PROVIDER_ERROR",
                message=f"Ollama returned error status {response.status_code}.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise AppError(
                code="LLM_RESPONSE_ERROR",
                message="Ollama returned invalid JSON.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc

        if isinstance(data, dict) and data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise AppError(
                    code="OLLAMA_MODEL_UNAVAILABLE",
                    message=f"Ollama model '{self._model}' is not available.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                )
            raise AppError(
                code="LLM_PROVIDER_ERROR",
                message="Ollama returned an error response.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        message = data.get("message") if isinstance(data, dict) else None
        text = (
            message.get("content", "").strip()
            if isinstance(message, dict) and isinstance(message.get("content"), str)
            else ""
        )
        if not text:
            raise AppError(
                code="LLM_RESPONSE_ERROR",
                message="Ollama returned an empty text response.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

        usage: Dict[str, Any] = {}
        for key in ("prompt_eval_count", "eval_count", "total_duration"):
            if key in data:
                usage[key] = data[key]

        done_reason = data.get("done_reason") or ("stop" if data.get("done") else None)
        return LLMGenerationResponse(
            text=text,
            provider=self.provider_name,
            model=str(data.get("model") or self._model),
            finish_reason=str(done_reason) if done_reason is not None else None,
            usage=usage or None,
        )
