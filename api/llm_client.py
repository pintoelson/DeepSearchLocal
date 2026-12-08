"""Standalone dual-engine LLM client wrapper supporting Ollama and vLLM via OpenAI-compatible API.

Note: Live research execution in ``api/routes/research.py`` uses ``agent.llm.AgentLLM``
(supporting Ollama, OpenAI, OpenRouter, Anthropic, Custom, streaming contextvars, and
OpenInference spans), while ``LocalLLMClient`` provides a reusable async Ollama/vLLM
OpenAI-normalizing helper.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class LocalLLMClient:
    """Unified client for interacting with locally hosted Ollama or vLLM instances."""

    def __init__(
        self,
        provider: str = "ollama",
        base_url: str | None = None,
        model: str = "deepsearch-3b:latest",
        timeout: float = 60.0,
        api_key: str | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.timeout = timeout
        self.api_key = api_key or ""

        if base_url:
            self.base_url = base_url.rstrip("/")
        elif self.provider == "ollama":
            self.base_url = "http://localhost:11434"
        else:
            self.base_url = "http://localhost:8000/v1"

    def _get_openai_url(self) -> str:
        """Construct normalized OpenAI-compatible completions endpoint."""
        url = self.base_url
        if url.endswith("/chat/completions"):
            return url
        if url.endswith("/v1"):
            return f"{url}/chat/completions"
        return f"{url}/v1/chat/completions"

    def _get_headers(self) -> dict[str, str]:
        """Construct HTTP request headers."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Send chat completion request to local LLM backend (Ollama or vLLM/OpenAI)."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.provider == "ollama":
                url = f"{self.base_url}/api/chat"
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    },
                }
                if tools:
                    payload["tools"] = tools

                response = await client.post(url, json=payload, headers=self._get_headers())
                response.raise_for_status()
                data = response.json()

                # Normalize Ollama response into OpenAI-compatible dictionary
                prompt_eval = data.get("prompt_eval_count", 0)
                eval_count = data.get("eval_count", 0)
                return {
                    "id": f"ollama-{data.get('created_at', '')}",
                    "model": data.get("model", self.model),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": data.get("message", {}).get("role", "assistant"),
                                "content": data.get("message", {}).get("content", ""),
                            },
                            "finish_reason": "stop" if data.get("done") else None,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_eval,
                        "completion_tokens": eval_count,
                        "total_tokens": prompt_eval + eval_count,
                    },
                    "raw": data,
                }

            # vLLM / OpenAI-compatible endpoint
            url = self._get_openai_url()
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            }
            if tools:
                payload["tools"] = tools

            response = await client.post(url, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()

    async def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncIterator[str]:
        """Stream token responses via asynchronous generator."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.provider == "ollama":
                url = f"{self.base_url}/api/chat"
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    },
                }

                async with client.stream(
                    "POST", url, json=payload, headers=self._get_headers()
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning("Failed to decode JSON chunk from Ollama stream: %s", line)
                            continue

                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done", False):
                            break
                return

            # vLLM / OpenAI-compatible endpoint
            url = self._get_openai_url()
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            }

            async with client.stream(
                "POST", url, json=payload, headers=self._get_headers()
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.warning("Failed to decode JSON chunk from OpenAI stream: %s", data_str)
                            continue

                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            token = delta.get("content", "")
                            if token:
                                yield token
