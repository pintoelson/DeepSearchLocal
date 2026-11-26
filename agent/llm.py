"""Unified LLM client abstraction supporting Ollama, OpenAI-compatible APIs, and Mock testing."""

from __future__ import annotations

import contextvars
import inspect
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamContext:
    """Identifies the active graph node, section, and revision pass for tagged token streaming."""

    node: str = "agent"
    section: str | None = None
    iteration: int = 0
    is_revision: bool = False


_stream_context_var: contextvars.ContextVar[StreamContext | None] = contextvars.ContextVar(
    "deepsearch_stream_context", default=None
)
_progress_callback_var: contextvars.ContextVar[Callable[[dict[str, Any]], Any] | None] = (
    contextvars.ContextVar("deepsearch_progress_callback", default=None)
)


def get_stream_context() -> StreamContext:
    """Return the active StreamContext for the current async task."""
    return _stream_context_var.get() or StreamContext()


@contextmanager
def stream_context(
    node: str,
    section: str | None = None,
    *,
    iteration: int = 0,
    is_revision: bool = False,
) -> Iterator[None]:
    """Scope token emission metadata to a specific agent node, section, and revision pass."""
    token = _stream_context_var.set(
        StreamContext(
            node=node,
            section=section,
            iteration=iteration,
            is_revision=is_revision,
        )
    )
    try:
        yield
    finally:
        _stream_context_var.reset(token)


@contextmanager
def progress_callback_context(callback: Callable[[dict[str, Any]], Any] | None) -> Iterator[None]:
    """Scope an optional progress callback for node/section status events."""
    token = _progress_callback_var.set(callback)
    try:
        yield
    finally:
        _progress_callback_var.reset(token)


async def emit_progress(payload: dict[str, Any]) -> None:
    """Emit structured node/section progress if a callback is active."""
    cb = _progress_callback_var.get()
    if cb is not None:
        if inspect.iscoroutinefunction(cb):
            await cb(payload)
        else:
            res = cb(payload)
            if inspect.isawaitable(res):
                await res


def _resolve_openai_chat_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL into a /chat/completions endpoint."""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if re.search(r"/v\d+(beta)?(/|$)", url):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _resolve_anthropic_messages_url(base_url: str) -> str:
    """Normalize an Anthropic API base URL into a /v1/messages endpoint."""
    url = base_url.rstrip("/")
    if url.endswith("/messages"):
        return url
    if url.endswith("/v1"):
        return f"{url}/messages"
    return f"{url}/v1/messages"


async def _invoke_token_callback(cb: Callable[[str], Any], token: str) -> None:
    """Safely invoke synchronous or asynchronous token callbacks."""
    if inspect.iscoroutinefunction(cb):
        await cb(token)
    else:
        res = cb(token)
        if inspect.isawaitable(res):
            await res


class StructuredOutputParser:
    """Robust extractor and sanitizer for JSON payloads embedded in LLM text completions."""

    @staticmethod
    def extract_json(raw_text: str) -> dict[str, Any] | list[Any]:
        """Extract and parse a JSON dictionary or list from raw model text.

        Handles:
        - Markdown fenced code blocks: ```json ... ``` or ``` ... ```
        - Leading/trailing conversational conversational filler
        - Trailing commas before closing braces
        """
        text = raw_text.strip()

        # 1. Direct parse attempt
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 2. Markdown fence extraction (```json ... ``` or ``` ... ```)
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                text = candidate

        # 3. Bracket extraction: find first '{' or '[' to matching last '}' or ']'
        dict_start = text.find("{")
        list_start = text.find("[")

        if dict_start != -1 and (list_start == -1 or dict_start < list_start):
            dict_end = text.rfind("}")
            if dict_end > dict_start:
                candidate = text[dict_start : dict_end + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # Sanitize trailing commas: ", \n }" or ", }"
                    cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
                    try:
                        return json.loads(cleaned)
                    except json.JSONDecodeError:
                        pass
        elif list_start != -1:
            list_end = text.rfind("]")
            if list_end > list_start:
                candidate = text[list_start : list_end + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
                    try:
                        return json.loads(cleaned)
                    except json.JSONDecodeError:
                        pass

        raise ValueError(f"Could not parse valid JSON from text: {raw_text[:200]}...")


class BaseAgentLLM(ABC):
    """Abstract interface for agent LLM execution."""

    @abstractmethod
    async def agenerate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Asynchronously generate a completion response from ChatML messages."""

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Synchronously generate a completion response."""
        import asyncio

        return asyncio.run(
            self.agenerate(messages, temperature=temperature, max_tokens=max_tokens)
        )


class AgentLLM(BaseAgentLLM):
    """Unified LLM client communicating with Ollama REST API or OpenAI-compatible endpoints."""

    def __init__(
        self,
        model: str = "deepsearch-3b:latest",
        provider: str = "ollama",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        token_callback: Callable[[str], Any] | None = None,
    ) -> None:
        self.model = model
        self.provider = provider.lower()
        self.api_key = api_key or ""
        if timeout is not None:
            self.timeout = timeout
        elif self.provider == "ollama":
            try:
                self.timeout = float(os.getenv("OLLAMA_TIMEOUT", "120.0"))
            except ValueError:
                self.timeout = 120.0
        else:
            self.timeout = 60.0
        self.token_callback = token_callback

        if base_url:
            self.base_url = base_url.rstrip("/")
        elif self.provider == "ollama":
            self.base_url = "http://localhost:11434"
        elif self.provider == "anthropic":
            self.base_url = "https://api.anthropic.com"
        else:
            self.base_url = "https://api.openai.com/v1"

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Query LLM endpoint asynchronously."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.provider == "ollama":
                url = f"{self.base_url}/api/chat"
                stream = self.token_callback is not None
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "stream": stream,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    },
                }
                if (
                    self.model.lower().startswith("qwen3.5")
                    and os.getenv("OLLAMA_DISABLE_THINKING", "true").lower() in ("true", "1", "yes")
                ):
                    payload["think"] = False
                headers = {"Content-Type": "application/json"}

                if not stream:
                    response = await client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    return data.get("message", {}).get("content", "")

                # Streaming mode
                accumulated: list[str] = []
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            accumulated.append(token)
                            if self.token_callback:
                                await _invoke_token_callback(self.token_callback, token)
                        if chunk.get("done", False):
                            break
                return "".join(accumulated)

            if self.provider == "anthropic":
                url = _resolve_anthropic_messages_url(self.base_url)
                stream = self.token_callback is not None
                system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
                chat_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in messages
                    if m.get("role") != "system"
                ]
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": chat_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": stream,
                }
                if system_parts:
                    payload["system"] = "\n\n".join(system_parts)

                headers = {
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                }
                if self.api_key:
                    headers["x-api-key"] = self.api_key

                if not stream:
                    response = await client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    return "".join(
                        block.get("text", "")
                        for block in data.get("content", [])
                        if block.get("type") == "text"
                    )

                accumulated = []
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("type") == "content_block_delta":
                            delta = chunk.get("delta", {})
                            if delta.get("type") == "text_delta":
                                token = delta.get("text", "")
                                if token:
                                    accumulated.append(token)
                                    if self.token_callback:
                                        await _invoke_token_callback(self.token_callback, token)
                return "".join(accumulated)

            # OpenAI-compatible (/v1/chat/completions)
            url = _resolve_openai_chat_url(self.base_url)

            stream = self.token_callback is not None
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            }
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            if not stream:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]

            # Streaming mode
            accumulated: list[str] = []
            async with client.stream("POST", url, json=payload, headers=headers) as response:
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
                            continue
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            token = delta.get("content", "")
                            if token:
                                accumulated.append(token)
                                if self.token_callback:
                                    await _invoke_token_callback(self.token_callback, token)
            return "".join(accumulated)


class MockAgentLLM(BaseAgentLLM):
    """Deterministic Mock LLM for offline testing and continuous integration."""

    def __init__(
        self,
        default_response: str = "Mock response",
        custom_handler: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.default_response = default_response
        self.custom_handler = custom_handler
        self.call_history: list[list[dict[str, str]]] = []

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        self.call_history.append(messages)
        if self.custom_handler:
            return self.custom_handler(messages)
        return self.default_response


class StreamingMockAgentLLM(MockAgentLLM):
    """Deterministic Mock LLM that emits tokens via callback for testing streaming."""

    def __init__(
        self,
        default_response: str = "Mock response",
        custom_handler: Callable[[list[dict[str, str]]], str] | None = None,
        token_callback: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(default_response=default_response, custom_handler=custom_handler)
        self.token_callback = token_callback

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        content = await super().agenerate(messages, temperature=temperature, max_tokens=max_tokens)
        if self.token_callback:
            # Emit words as token chunks
            words = content.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                await _invoke_token_callback(self.token_callback, chunk)
        return content
